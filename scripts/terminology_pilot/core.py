"""Pure, standalone candidate generation and application for terminology pilots."""

from __future__ import annotations

import copy
import hashlib
import json
import unicodedata
from collections import defaultdict
from typing import Any


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _word_char(char: str) -> bool:
    return char == "_" or unicodedata.category(char)[0] in {"L", "N", "M"}


def _hyphen(char: str) -> bool:
    return char in "-‐‑‒–—﹘﹣－"


def _normalize_with_offsets(source: str) -> tuple[str, list[tuple[int, int]]]:
    """Normalize text while mapping each output character to original half-open offsets."""
    chunks: list[tuple[str, int, int]] = []
    i = 0
    while i < len(source):
        start = i
        i += 1
        while i < len(source) and unicodedata.combining(source[i]):
            i += 1
        normalized = unicodedata.normalize("NFC", source[start:i]).casefold()
        normalized = unicodedata.normalize("NFC", normalized)
        chunks.extend((char, start, i) for char in normalized)

    out: list[str] = []
    offsets: list[tuple[int, int]] = []
    pending_space: tuple[int, int] | None = None
    for char, start, end in chunks:
        if char.isspace():
            if out:
                pending_space = (offsets[-1][1] if pending_space is None else pending_space[0], end)
            continue
        if pending_space is not None:
            out.append(" ")
            offsets.append(pending_space)
            pending_space = None
        out.append(char)
        offsets.append((start, end))
    return "".join(out), offsets


def _validate_glossary(glossary: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(glossary, dict) or glossary.get("schema_version") != 1:
        raise ValueError("glossary schema_version must be 1")
    if not isinstance(glossary.get("revision"), int) or isinstance(glossary.get("revision"), bool):
        raise ValueError("glossary revision must be an integer")
    _nonempty(glossary.get("topic"), "glossary topic")
    entries = glossary.get("entries")
    if not isinstance(entries, list):
        raise ValueError("glossary entries must be a list")
    term_ids: set[str] = set()
    choices: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each glossary entry must be an object")
        term_id = _nonempty(entry.get("id"), "term id")
        if term_id in term_ids:
            raise ValueError(f"duplicate term id: {term_id}")
        term_ids.add(term_id)
        _nonempty(entry.get("canonical"), "canonical")
        forms = entry.get("forms")
        if not isinstance(forms, list) or not forms:
            raise ValueError(f"term {term_id} must have approved forms")
        form_ids: set[str] = set()
        form_texts: set[str] = set()
        for form in forms:
            if not isinstance(form, dict):
                raise ValueError("each form must be an object")
            form_id = _nonempty(form.get("id"), "form id")
            text = _nonempty(form.get("text"), "form text")
            choice_id = f"{term_id}/{form_id}"
            if form_id in form_ids or choice_id in choices:
                raise ValueError(f"duplicate form id: {choice_id}")
            form_ids.add(form_id)
            choices.add(choice_id)
            form_texts.add(_normalize(text))
        if _normalize(entry["canonical"]) not in form_texts:
            raise ValueError(f"canonical for {term_id} must be an approved form")
        for field in ("aliases", "observed_errors"):
            mappings = entry.get(field, [])
            if not isinstance(mappings, list):
                raise ValueError(f"{field} must be a list")
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    raise ValueError(f"{field} entries must be objects")
                _nonempty(mapping.get("text"), f"{field} text")
                target = _nonempty(mapping.get("target_form_id"), f"{field} target_form_id")
                if target not in form_ids:
                    raise ValueError(f"{field} target {target} is not an approved form of {term_id}")
                if field == "aliases" and mapping.get("mode") not in {"direct", "context"}:
                    raise ValueError("alias mode must be direct or context")
                if field == "observed_errors" and mapping.get("mode") not in {"direct", "context"}:
                    raise ValueError("observed error mode must be direct or context")
    return entries


def _segments(recording: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(recording, dict):
        raise ValueError("recording must be an object")
    _nonempty(recording.get("recording_id"), "recording_id")
    if recording.get("split") not in {"development", "holdout"}:
        raise ValueError("recording split must be development or holdout")
    if not isinstance(recording.get("transcript_revision"), int):
        raise ValueError("transcript_revision must be an integer")
    segments = recording.get("segments")
    if not isinstance(segments, list):
        raise ValueError("recording segments must be a list")
    seen: set[str] = set()
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("each segment must be an object")
        sid = _nonempty(segment.get("segment_id", segment.get("id")), "segment id")
        if sid in seen:
            raise ValueError(f"duplicate segment id: {sid}")
        seen.add(sid)
        _nonempty(segment.get("text"), "segment text")
    return segments


def _boundary_ok(text: str, start: int, end: int) -> bool:
    left = text[start - 1] if start else ""
    right = text[end] if end < len(text) else ""
    first, last = text[start], text[end - 1]
    if _word_char(first) and left and _word_char(left):
        return False
    if _word_char(last) and right and _word_char(right):
        return False
    # A hyphen joining word characters is part of that token, not a safe boundary.
    if left and _hyphen(left) and start >= 2 and _word_char(text[start - 2]) and _word_char(first):
        return False
    if right and _hyphen(right) and end + 1 < len(text) and _word_char(last) and _word_char(text[end + 1]):
        return False
    return True


def generate_candidates(recording: dict[str, Any], glossary: dict[str, Any], *, context_window: int = 2) -> list[dict[str, Any]]:
    """Find approved aliases/errors in one recording, preserving original offsets."""
    entries = _validate_glossary(glossary)
    segments = _segments(recording)
    if not isinstance(context_window, int) or context_window < 0:
        raise ValueError("context_window must be a non-negative integer")
    topic = recording.get("topic") or glossary["topic"]
    _nonempty(topic, "topic")
    segment_ids = [s.get("segment_id", s.get("id")) for s in segments]
    found: dict[tuple[int, int, int], dict[str, Any]] = {}
    for index, segment in enumerate(segments):
        original = segment["text"]
        normalized, offset_map = _normalize_with_offsets(original)
        for entry in entries:
            forms = {f["id"]: f for f in entry["forms"]}
            sources = [("aliases", "alias", m, False) for m in entry.get("aliases", [])]
            sources += [("observed_errors", "asr_error", m, False) for m in entry.get("observed_errors", [])]
            sources += [("forms", "alias", {"text": f["text"], "target_form_id": f["id"], "mode": "direct"}, True)
                        for f in entry["forms"]]
            for field, kind, mapping, is_form in sources:
                    needle = _normalize(mapping["text"])
                    cursor = 0
                    while needle and (at := normalized.find(needle, cursor)) >= 0:
                        stop = at + len(needle)
                        cursor = at + 1
                        if not _boundary_ok(normalized, at, stop) or not offset_map:
                            continue
                        start, end = offset_map[at][0], offset_map[stop - 1][1]
                        surface = original[start:end]
                        # Exact approved forms are retained; case or spacing variants are
                        # offered as canonicalization candidates with original offsets.
                        if is_form and surface == mapping["text"]:
                            continue
                        # An alias/error for this term that is already an exact approved form
                        # is not an edit either.
                        if not is_form and surface in {f["text"] for f in entry["forms"]}:
                            continue
                        key = (index, start, end)
                        choice = {"id": f"{entry['id']}/{mapping['target_form_id']}",
                                  "term_id": entry["id"], "form_id": mapping["target_form_id"],
                                  "text": forms[mapping["target_form_id"]]["text"],
                                  "description": entry.get("description", "")}
                        item = found.setdefault(key, {"index": index, "segment_id": segment_ids[index],
                            "start": start, "end": end, "source": original[start:end], "kind": "alias",
                            "mode": "direct", "choices": {}, "evidence": [], "canonicalization": True})
                        if kind == "asr_error":
                            item["kind"] = "asr_error"
                            item["canonicalization"] = False
                        elif not is_form:
                            item["canonicalization"] = False
                        if mapping["mode"] == "context":
                            item["mode"] = "context"
                        item["choices"][choice["id"]] = choice
                        item["evidence"].append((field, mapping["mode"]))

    out: list[dict[str, Any]] = []
    for item in found.values():
        i = item.pop("index")
        lo, hi = max(0, i - context_window), min(len(segments), i + context_window + 1)
        context = [{"segment_id": segment_ids[j], "text": segments[j]["text"]} for j in range(lo, hi)]
        choices = [item["choices"][k] for k in sorted(item["choices"])]
        if len(choices) > 1:
            item["mode"] = "context"
        identity = [recording["recording_id"], item["segment_id"], item["start"], item["end"], item["source"], [c["id"] for c in choices]]
        cid = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
        out.append({"id": cid, "recording_id": recording["recording_id"], "segment_id": item["segment_id"],
                    "start": item["start"], "end": item["end"], "source": item["source"],
                    "kind": item["kind"], "mode": item["mode"], "choices": choices, "context": context,
                    "topic": topic, "canonicalization": item["canonicalization"]})
    return sorted(out, key=lambda c: (c["segment_id"], c["start"], c["end"], c["id"]))


def apply_decisions(recording: dict[str, Any], candidates: list[dict[str, Any]], decisions: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Apply valid candidate selections on a deep copy; all spans use original text coordinates."""
    segments = _segments(recording)
    original_segments = copy.deepcopy(segments)
    edited_segments = copy.deepcopy(segments)
    by_id = {s.get("segment_id", s.get("id")): i for i, s in enumerate(original_segments)}
    decision_map: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()
    for d in decisions or []:
        cid = d.get("candidate_id") if isinstance(d, dict) else None
        if not isinstance(cid, str):
            continue
        if cid in decision_map:
            duplicate_ids.add(cid)
        else:
            decision_map[cid] = d
    refusals: list[dict[str, str]] = []
    proposed: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    candidate_ids: set[str] = set()
    for candidate in candidates:
        cid = candidate.get("id", "")
        candidate_ids.add(cid)
        reason = None
        if cid in duplicate_ids:
            reason = "duplicate_decision"
        elif candidate.get("recording_id") != recording.get("recording_id"):
            reason = "recording_mismatch"
        elif candidate.get("segment_id") not in by_id:
            reason = "segment_out_of_range"
        else:
            idx = by_id[candidate["segment_id"]]
            text = original_segments[idx]["text"]
            start, end = candidate.get("start"), candidate.get("end")
            if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start or end > len(text):
                reason = "span_out_of_range"
            elif text[start:end] != candidate.get("source"):
                reason = "source_mismatch"
        if reason:
            refusals.append({"candidate_id": cid, "reason_code": reason})
            continue
        choices = candidate.get("choices", [])
        decision = decision_map.get(cid)
        if decision is not None and decision.get("reason_code") is None:
            refusals.append({"candidate_id": cid, "reason_code": "invalid_decision"})
            continue
        target_id = decision.get("target_id") if decision is not None else (choices[0].get("id") if candidate.get("mode") == "direct" and len(choices) == 1 else None)
        if target_id is None:
            refusals.append({"candidate_id": cid, "reason_code": decision.get("reason_code", "abstained") if decision else "decision_required"})
            continue
        choice = next((c for c in choices if c.get("id") == target_id), None)
        if choice is None:
            refusals.append({"candidate_id": cid, "reason_code": "invalid_target"})
            continue
        if not isinstance(choice.get("text"), str) or not choice["text"]:
            refusals.append({"candidate_id": cid, "reason_code": "invalid_choice"})
            continue
        if _normalize(candidate["source"]) == _normalize(choice["text"]):
            refusals.append({"candidate_id": cid, "reason_code": "canonical_noop"})
            continue
        proposed.append((candidate, choice, by_id[candidate["segment_id"]]))
    proposed.sort(key=lambda x: (x[2], x[0]["start"], x[0]["end"]))
    rejected: set[str] = set()
    for pos, (cand, _, idx) in enumerate(proposed):
        for other, _, oidx in proposed[pos + 1:]:
            if idx != oidx:
                if oidx > idx:
                    break
                continue
            if other["start"] < cand["end"]:
                rejected.update((cand["id"], other["id"]))
    edits: list[dict[str, Any]] = []
    for candidate, choice, idx in proposed:
        if candidate["id"] in rejected:
            refusals.append({"candidate_id": candidate["id"], "reason_code": "overlap"})
            continue
        decision = decision_map.get(candidate["id"])
        edits.append({"candidate_id": candidate["id"], "segment_id": candidate["segment_id"],
                      "start": candidate["start"], "end": candidate["end"], "source": candidate["source"],
                      "replacement": choice["text"], "target_id": choice["id"], "kind": candidate["kind"],
                      "canonicalization": bool(candidate.get("canonicalization", False)),
                      "reason_code": decision.get("reason_code", "auto_direct") if decision else "auto_direct"})
    for edit in sorted(edits, key=lambda e: (by_id[e["segment_id"]], -e["start"])):
        seg = edited_segments[by_id[edit["segment_id"]]]
        seg["text"] = seg["text"][:edit["start"]] + edit["replacement"] + seg["text"][edit["end"]:]
    return {"recording_id": recording["recording_id"], "original_segments": original_segments,
            "segments": edited_segments, "edits": edits, "refusals": refusals,
            "candidates": copy.deepcopy(candidates)}
