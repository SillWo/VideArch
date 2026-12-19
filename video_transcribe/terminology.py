"""Archive-scoped, reviewable transcript terminology corrections.

Glossary entries are approved data. Candidate detection is deterministic; only the
context review packet asks for a judgment, and that judgment can select an approved
form id or abstain. Original transcript segments are retained with each run.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

from .archive import RecordingArchive, _atomic, _lock, _read

_MAX_CANDIDATES = 20
_MAX_PACKET_CHARS = 24_000


def _norm(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _valid_revision(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _empty_glossary() -> dict[str, Any]:
    return {"schema_version": 1, "revision": 0, "entries": []}


def _validate_glossary(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("glossary schema_version must be 1")
    _valid_revision(value.get("revision"), "glossary revision")
    topic = value.get("topic")
    if topic is not None:
        _nonempty(topic, "glossary topic")
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise ValueError("glossary entries must be a list")
    term_ids: set[str] = set()
    all_form_ids: set[str] = set()
    requires_topic = False
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each glossary entry must be an object")
        tid = _nonempty(entry.get("id"), "term id")
        if tid in term_ids:
            raise ValueError(f"duplicate term id: {tid}")
        term_ids.add(tid)
        canonical = _nonempty(entry.get("canonical"), "canonical")
        forms = entry.get("forms")
        if not isinstance(forms, list) or not forms:
            raise ValueError(f"term {tid} must have approved forms")
        forms_by_id: dict[str, str] = {}
        for form in forms:
            if not isinstance(form, dict):
                raise ValueError("each form must be an object")
            fid, text = _nonempty(form.get("id"), "form id"), _nonempty(form.get("text"), "form text")
            if fid in forms_by_id or f"{tid}/{fid}" in all_form_ids:
                raise ValueError(f"duplicate form id: {tid}/{fid}")
            forms_by_id[fid] = text
            all_form_ids.add(f"{tid}/{fid}")
        if _norm(canonical) not in {_norm(x) for x in forms_by_id.values()}:
            raise ValueError(f"canonical for {tid} must be an approved form")
        for field in ("aliases", "observed_errors"):
            mappings = entry.get(field, [])
            if not isinstance(mappings, list):
                raise ValueError(f"{field} must be a list")
            for mapping in mappings:
                if not isinstance(mapping, dict):
                    raise ValueError(f"{field} entries must be objects")
                _nonempty(mapping.get("text"), f"{field} text")
                target = _nonempty(mapping.get("target_form_id"), f"{field} target_form_id")
                if target not in forms_by_id:
                    raise ValueError(f"{field} target {target} is not an approved form of {tid}")
                mode = mapping.get("mode")
                allowed = {"context"} if field == "observed_errors" else {"direct", "context"}
                if mode not in allowed:
                    raise ValueError(f"{field} mode must be " + " or ".join(sorted(allowed)))
                if mode == "context":
                    requires_topic = True
    if requires_topic and topic is None:
        raise ValueError("a non-empty approved topic is required for context terminology mappings")
    return copy.deepcopy(value)


def _word_char(ch: str) -> bool:
    return ch == "_" or unicodedata.category(ch)[0] in {"L", "N", "M"}


def _hyphen(ch: str) -> bool:
    return ch in "-‐‑‒–—﹘﹣－"


def _normal_with_offsets(source: str) -> tuple[str, list[tuple[int, int]]]:
    chars: list[tuple[str, int, int]] = []
    i = 0
    while i < len(source):
        start = i
        i += 1
        while i < len(source) and unicodedata.combining(source[i]):
            i += 1
        for char in unicodedata.normalize("NFC", source[start:i]).casefold():
            chars.append((char, start, i))
    out: list[str] = []
    offsets: list[tuple[int, int]] = []
    pending: tuple[int, int] | None = None
    for char, start, end in chars:
        if char.isspace():
            if out:
                pending = (offsets[-1][1] if pending is None else pending[0], end)
            continue
        if pending is not None:
            out.append(" ")
            offsets.append(pending)
            pending = None
        out.append(char)
        offsets.append((start, end))
    return "".join(out), offsets


def _safe_boundary(text: str, start: int, end: int) -> bool:
    left = text[start - 1] if start else ""
    right = text[end] if end < len(text) else ""
    first, last = text[start], text[end - 1]
    if _word_char(first) and left and _word_char(left):
        return False
    if _word_char(last) and right and _word_char(right):
        return False
    if left and _hyphen(left) and start >= 2 and _word_char(text[start - 2]) and _word_char(first):
        return False
    if right and _hyphen(right) and end + 1 < len(text) and _word_char(last) and _word_char(text[end + 1]):
        return False
    return True


def _candidate_id(rid: str, sid: str, start: int, end: int, source: str, choices: list[dict]) -> str:
    payload = [rid, sid, start, end, source, [c["id"] for c in choices]]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _snapshot_bytes(source: Path, destination: Path) -> None:
    if destination.exists() or not source.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        with source.open("rb") as src, temp.open("wb") as dst:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()


def _generate_candidates(rid: str, segments: list[dict], glossary: dict, context_window: int = 2) -> list[dict]:
    topics = glossary.get("topic")
    if topics is None:
        topics = ""
    found: dict[tuple[int, int, int], dict] = {}
    ids = [str(s.get("segment_id", s.get("id", ""))) for s in segments]
    for si, segment in enumerate(segments):
        original = segment.get("text")
        if not isinstance(original, str):
            raise ValueError("transcript segment text must be a string")
        normalized, offsets = _normal_with_offsets(original)
        for entry in glossary["entries"]:
            form_by_id = {f["id"]: f for f in entry["forms"]}
            mappings = [("alias", mapping) for mapping in entry.get("aliases", [])]
            mappings += [("asr_error", {**mapping, "mode": "context"}) for mapping in entry.get("observed_errors", [])]
            # Approved forms detect case and spacing variants, but exact approved text is stable.
            mappings += [("form", {"text": f["text"], "target_form_id": f["id"], "mode": "direct"}) for f in entry["forms"]]
            for kind, mapping in mappings:
                needle = _norm(mapping["text"])
                cursor = 0
                while needle and (at := normalized.find(needle, cursor)) >= 0:
                    stop = at + len(needle)
                    cursor = at + 1
                    if not offsets or not _safe_boundary(normalized, at, stop):
                        continue
                    start, end = offsets[at][0], offsets[stop - 1][1]
                    source = original[start:end]
                    if kind == "form" and source == mapping["text"]:
                        continue
                    if kind != "form" and source in {f["text"] for f in entry["forms"]}:
                        continue
                    key = (si, start, end)
                    choice = {"id": f"{entry['id']}/{mapping['target_form_id']}",
                              "term_id": entry["id"], "form_id": mapping["target_form_id"],
                              "text": form_by_id[mapping["target_form_id"]]["text"]}
                    item = found.setdefault(key, {"index": si, "segment_id": ids[si], "start": start, "end": end,
                        "source": source, "kind": "alias", "mode": "direct", "choices": {}, "canonicalization": True})
                    item["choices"][choice["id"]] = choice
                    if kind == "asr_error":
                        item["kind"] = "asr_error"
                        item["mode"] = "context"
                        item["canonicalization"] = False
                    elif kind == "alias":
                        item["canonicalization"] = False
                        if mapping["mode"] == "context":
                            item["mode"] = "context"

    result = []
    for item in found.values():
        i = item.pop("index")
        choices = [item["choices"][k] for k in sorted(item["choices"])]
        if len(choices) != 1:
            item["mode"] = "context"
        item["choices"] = choices
        lo, hi = max(0, i - context_window), min(len(segments), i + context_window + 1)
        item["context"] = [{"segment_id": ids[j], "text": segments[j].get("text", "")} for j in range(lo, hi)]
        item["topic"] = topics
        item["id"] = _candidate_id(rid, item["segment_id"], item["start"], item["end"], item["source"], choices)
        item["recording_id"] = rid
        result.append(item)
    result.sort(key=lambda x: (x["segment_id"], x["start"], x["end"], x["id"]))
    for pos, candidate in enumerate(result):
        for other in result[pos + 1:]:
            if other["segment_id"] != candidate["segment_id"]:
                break
            if other["start"] < candidate["end"]:
                candidate["mode"] = other["mode"] = "context"
    return result


def expand_query(root: str | Path, query: str) -> list[str]:
    """Expand a query with approved terminology text; never rewrites transcript text."""
    query = _nonempty(query, "query")
    term = Terminology(root)
    glossary = term.get_glossary()
    qn = _norm(query)
    result = [query]
    seen = {qn}
    for entry in glossary["entries"]:
        forms = entry["forms"]
        sources = [(f["text"], f["id"]) for f in forms]
        sources += [(m["text"], m["target_form_id"]) for m in entry.get("aliases", [])]
        sources += [(m["text"], m["target_form_id"]) for m in entry.get("observed_errors", [])]
        relevant_targets: set[str] = set()
        for text, form_id in sources:
            normalized = _norm(text)
            if _whole_phrase(qn, normalized) or _whole_phrase(normalized, qn):
                relevant_targets.add(form_id)
        if relevant_targets:
            for text, form_id in sources:
                if form_id in relevant_targets and _norm(text) not in seen:
                    seen.add(_norm(text))
                    result.append(text)
                    if len(result) >= 50:
                        return result
    return result


def _whole_phrase(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    haystack, needle = _norm(haystack), _norm(needle)
    for match in re.finditer(re.escape(needle), haystack):
        if _safe_boundary(haystack, match.start(), match.end()):
            return True
    return False


class Terminology:
    """Glossary and correction workflow for a single recording archive root."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().absolute()
        self.archive = RecordingArchive(self.root)
        self.glossary_path = self.root / "terminology" / "glossary.json"
        self._workflow_lock_root = self.root / ".terminology-workflow-locks"

    @staticmethod
    def _read_glossary(path: Path) -> dict[str, Any]:
        current = _read(path, None)
        return _empty_glossary() if current is None else _validate_glossary(current)

    def get_glossary(self) -> dict[str, Any]:
        with _lock(self.glossary_path.parent / ".locks"):
            return self._read_glossary(self.glossary_path)

    def save_glossary(self, document: dict, expected_revision: int, confirmed: bool = False) -> dict:
        if not confirmed:
            raise ValueError("Glossary changes require explicit user confirmation")
        _valid_revision(expected_revision, "expected_revision")
        candidate = _validate_glossary(document)
        with _lock(self.glossary_path.parent / ".locks"):
            current = self._read_glossary(self.glossary_path)
            if current["revision"] != expected_revision:
                raise ValueError("glossary revision is stale")
            candidate["revision"] = expected_revision + 1
            _atomic(self.glossary_path, candidate)
            return copy.deepcopy(candidate)

    def _recording(self, recording_id: str) -> tuple[dict, dict, Path]:
        manifest = self.archive.get(recording_id)
        folder = self.archive.directory(recording_id)
        data = _read(folder / "transcript.json")
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise ValueError("recording has no retained transcript")
        if manifest.get("schema_version") == 2:
            raise ValueError("composite terminology review must target individual part recordings")
        return manifest, data, folder

    def prepare(self, recording_id: str, *, glossary_root: str | Path | None = None) -> dict[str, Any]:
        source_root = Path(glossary_root).expanduser().absolute() if glossary_root is not None else self.root
        glossary_path = source_root / "terminology" / "glossary.json"
        with _lock(self._workflow_lock_root):
            manifest, data, folder = self._recording(recording_id)
            with _lock(glossary_path.parent / ".locks"):
                glossary = self._read_glossary(glossary_path)
            tr = _valid_revision(manifest.get("transcript_revision"), "transcript_revision")
            gr = glossary["revision"]
            rid = manifest["recording_id"]
            base = folder / "terminology"
            stage = manifest.get("stages", {}).get("terminology", {})
            if (stage.get("status") == "ready" and stage.get("transcript_revision") == tr
                    and stage.get("glossary_revision") == gr):
                ready_dir = base / str(stage.get("run_id", ""))
                saved_ready = _read(ready_dir / "run.json", None)
                result_ready = _read(ready_dir / "result.json", None)
                if (not saved_ready or not result_ready or result_ready.get("glossary_revision") != gr
                        or result_ready.get("segments") != data.get("segments")
                        or saved_ready.get("glossary_path") != str(glossary_path)):
                    raise ValueError("completed terminology run is missing or inconsistent with retained transcript")
                return self._status(rid)
            base.mkdir(parents=True, exist_ok=True)
            # Recover a completed write-ahead result if the process stopped after the CAS write.
            for run in sorted(base.glob("run-*/result.json")):
                result = _read(run, {})
                expected = result.get("expected_transcript_revision")
                try:
                    result_glossary = self._read_glossary(Path(result.get("glossary_path", "")))
                except (TypeError, ValueError, OSError):
                    result_glossary = {}
                no_text_change = result.get("segments") == result.get("original_segments")
                revision_matches = (isinstance(expected, int) and not isinstance(expected, bool)
                                    and (expected + 1 == tr or (no_text_change and expected == tr)))
                if (revision_matches and result.get("glossary_revision") == gr
                        and result.get("glossary_path") == str(glossary_path)
                        and result_glossary.get("revision") == gr and data.get("segments") == result.get("segments")):
                    self._mark_stage(rid, "ready", tr, result.get("glossary_revision", gr), run.parent.name)
                    return self._status(rid)
            run_id = f"t{tr}-g{gr}"
            run_dir = base / f"run-{run_id}"
            run_dir.mkdir(parents=True, exist_ok=True)
            _snapshot_bytes(folder / "transcript.json", run_dir / "original-transcript.json")
            _snapshot_bytes(folder / "transcript.md", run_dir / "original-transcript.md")
            self._mark_stage(rid, "awaiting_terminology", tr, gr, run_dir.name)
            saved = _read(run_dir / "run.json", None)
            if saved is not None:
                if saved.get("transcript_revision") != tr or saved.get("glossary_revision") != gr or saved.get("glossary_path") != str(glossary_path):
                    raise ValueError("terminology run snapshot no longer matches current revisions")
                if saved.get("original_segments") != data.get("segments"):
                    raise ValueError("terminology source transcript was changed after run preparation")
                pending_ids = {c["id"] for c in saved.get("pending", [])}
                decided_ids = {d.get("candidate_id") for d in saved.get("decisions", [])}
                if saved.get("status") == "ready" or pending_ids.issubset(decided_ids):
                    applied = self._apply(saved["original_segments"], saved["candidates"],
                                          saved.get("direct_decisions", []) + saved.get("decisions", []))
                    return self._commit(run_dir, saved, applied, tr, gr)
                self._mark_stage(rid, "awaiting_terminology" if saved.get("pending") else "ready", tr, gr, run_dir.name)
                return self._status(rid)
            candidates = _generate_candidates(rid, data["segments"], glossary)
            direct = [c for c in candidates if c["mode"] == "direct" and len(c["choices"]) == 1]
            pending = [c for c in candidates if c not in direct]
            direct_decisions = [{"candidate_id": c["id"], "target_id": c["choices"][0]["id"], "reason_code": "approved_alias_rule"} for c in direct]
            applied = self._apply(data["segments"], candidates, direct_decisions)
            snapshot = {"recording_id": rid, "transcript_revision": tr, "glossary_revision": gr,
                        "glossary_path": str(glossary_path),
                        "original_segments": copy.deepcopy(data["segments"]), "candidates": candidates,
                        "direct_decisions": direct_decisions, "pending": pending, "decisions": [],
                        "status": "awaiting_terminology" if pending else "ready"}
            if pending:
                try:
                    self._create_batches(run_dir, pending, data["segments"], glossary)
                except ValueError as exc:
                    snapshot["exceptions"] = [{"code": "candidate_too_large", "message": str(exc)}]
                    _atomic(run_dir / "run.json", snapshot)
                    self._mark_stage(rid, "awaiting_terminology", tr, gr, run_dir.name)
                    return self._status(rid)
            _atomic(run_dir / "run.json", snapshot)
            if pending:
                self._mark_stage(rid, "awaiting_terminology", tr, gr, run_dir.name)
                return self._status(rid)
            return self._commit(run_dir, snapshot, applied, tr, gr)

    def status(self, recording_id: str) -> dict[str, Any]:
        return self._status(recording_id)

    def _status(self, recording_id: str) -> dict[str, Any]:
        manifest = self.archive.get(recording_id)
        stage = manifest.get("stages", {}).get("terminology", {})
        rid = manifest["recording_id"]
        run_dir = self.archive.directory(rid) / "terminology" / str(stage.get("run_id", ""))
        run = _read(run_dir / "run.json", {}) if stage.get("run_id") else {}
        corrupt = bool(stage.get("run_id") and not run)
        batches = _read(run_dir / "batches.json", []) if stage.get("run_id") else []
        result = _read(run_dir / "result.json", {}) if stage.get("run_id") else {}
        edits = result.get("edits", [])
        decisions = run.get("decisions", [])
        completed_batches = len({d.get("batch_id") for d in run.get("provenance", []) if d.get("batch_id")})
        exceptions = copy.deepcopy(run.get("exceptions", []))
        if corrupt:
            exceptions.append({"code": "run_snapshot_missing", "message": "Active terminology run snapshot is missing or unreadable"})
        if stage.get("status") == "ready" and not result:
            exceptions.append({"code": "result_snapshot_missing", "message": "Completed terminology result is missing or unreadable"})
        return {"recording_id": rid, "status": stage.get("status", "not_started"),
                "transcript_revision": manifest.get("transcript_revision", 0),
                "glossary_revision": stage.get("glossary_revision", 0),
                "pending_candidates": max(0, len(run.get("pending", [])) - len(decisions)),
                "batches_completed": completed_batches, "batches_remaining": max(0, len(batches) - completed_batches),
                "applied_asr_corrections": sum(e.get("kind") == "asr_error" for e in edits),
                "applied_canonicalizations": sum(bool(e.get("canonicalization")) for e in edits),
                "applied_aliases": sum(e.get("kind") == "alias" and not e.get("canonicalization") for e in edits),
                "abstentions": sum(d.get("target_id") is None for d in decisions),
                "exceptions": exceptions,
                "run_id": stage.get("run_id")}

    def next_batch(self, recording_id: str) -> dict[str, Any]:
        with _lock(self._workflow_lock_root):
            status = self._status(recording_id)
            if status["status"] != "awaiting_terminology":
                return status
            run_dir = self.archive.directory(recording_id) / "terminology" / status["run_id"]
            run = _read(run_dir / "run.json", {})
            if not run:
                raise ValueError("active terminology run snapshot is missing or unreadable")
            run = self._recover_submissions(run_dir, run)
            _atomic(run_dir / "run.json", run)
            if run.get("exceptions"):
                raise ValueError(run["exceptions"][0].get("message", "Terminology packet requires intervention"))
            transcript = _read(self.archive.directory(recording_id) / "transcript.json", {})
            manifest = self.archive.get(recording_id)
            if manifest.get("transcript_revision") != run.get("transcript_revision") or transcript.get("segments") != run.get("original_segments"):
                raise ValueError("transcript revision or source changed; terminology batch is stale")
            glossary_path = Path(run["glossary_path"])
            with _lock(glossary_path.parent / ".locks"):
                glossary = self._read_glossary(glossary_path)
            if glossary["revision"] != run.get("glossary_revision"):
                raise ValueError("glossary revision is stale")
            self._validate_run_candidates(run, glossary)
            pending_ids = {c["id"] for c in run.get("pending", [])}
            decided_ids = {d.get("candidate_id") for d in run.get("decisions", [])}
            if pending_ids.issubset(decided_ids):
                applied = self._apply(run["original_segments"], run["candidates"],
                                      run.get("direct_decisions", []) + run.get("decisions", []))
                return self._commit(run_dir, run, applied, run["transcript_revision"], run["glossary_revision"])
            decided = {d["candidate_id"] for d in run.get("decisions", [])}
            for batch in _read(run_dir / "batches.json", []):
                candidates = [c for c in batch["candidates"] if c["id"] not in decided]
                if candidates:
                    packet = {"recording_id": status["recording_id"], "batch_id": batch["id"],
                        "transcript_revision": run["transcript_revision"], "glossary_revision": run["glossary_revision"],
                        "topic": glossary.get("topic"), "candidates": candidates}
                    return packet
            return status

    def submit_batch(self, recording_id: str, batch_id: str, decisions: list[dict], *, transcript_revision: int,
                     glossary_revision: int, provenance: dict) -> dict[str, Any]:
        _nonempty(batch_id, "batch_id")
        _valid_revision(transcript_revision, "transcript_revision")
        _valid_revision(glossary_revision, "glossary_revision")
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be an object")
        if not isinstance(decisions, list):
            raise ValueError("decisions must be a list")
        with _lock(self._workflow_lock_root):
            status = self._status(recording_id)
            if not status.get("run_id"):
                raise ValueError("no terminology run is active")
            run_dir = self.archive.directory(recording_id) / "terminology" / status["run_id"]
            run = _read(run_dir / "run.json", {})
            if not run:
                raise ValueError("active terminology run snapshot is missing or unreadable")
            run = self._recover_submissions(run_dir, run)
            submission_path = run_dir / f"submission-{batch_id}.json"
            saved_submission = _read(submission_path, None)
            if saved_submission is not None:
                if saved_submission.get("decisions") == decisions and saved_submission.get("provenance") == provenance:
                    return self._status(recording_id)
                raise ValueError("batch was already submitted with different content")
            _atomic(run_dir / "run.json", run)
            manifest, transcript, _ = self._recording(recording_id)
            glossary_path = Path(run["glossary_path"])
            with _lock(glossary_path.parent / ".locks"):
                glossary = self._read_glossary(glossary_path)
            if transcript_revision != run.get("transcript_revision") or manifest.get("transcript_revision") != transcript_revision:
                raise ValueError("transcript_revision is stale")
            if transcript.get("segments") != run.get("original_segments"):
                raise ValueError("transcript source has changed")
            if glossary_revision != run.get("glossary_revision") or glossary["revision"] != glossary_revision:
                raise ValueError("glossary_revision is stale")
            self._validate_run_candidates(run, glossary)
            batches = _read(run_dir / "batches.json", [])
            batch = next((b for b in batches if b["id"] == batch_id), None)
            if batch is None:
                raise ValueError("unknown batch_id")
            expected_by_id = {c["id"]: c for c in run["candidates"]}
            if any(expected_by_id.get(c.get("id")) != c for c in batch.get("candidates", [])):
                raise ValueError("batch candidate data was changed")
            ids = {c["id"] for c in batch["candidates"]}
            if not decisions:
                raise ValueError("decisions must account for every candidate in the batch")
            seen: set[str] = set()
            for decision in decisions:
                if not isinstance(decision, dict) or decision.get("candidate_id") not in ids:
                    raise ValueError("decision references unknown candidate")
                cid = decision["candidate_id"]
                if cid in seen:
                    raise ValueError("duplicate candidate decision")
                seen.add(cid)
                if not (isinstance(decision.get("target_id"), str) or isinstance(decision.get("reason_code"), str)):
                    raise ValueError("decision must select target_id or provide reason_code to abstain")
                if decision.get("target_id") is not None and decision.get("reason_code") is not None:
                    raise ValueError("decision cannot select and abstain at once")
            if seen != ids:
                raise ValueError("decisions must account for every candidate in the batch")
            existing = {d["candidate_id"] for d in run.get("decisions", [])}
            candidate_map = {c["id"]: c for c in batch["candidates"]}
            for decision in decisions:
                if decision.get("target_id") is not None and decision["target_id"] not in {c["id"] for c in candidate_map[decision["candidate_id"]]["choices"]}:
                    raise ValueError("target_id is not an approved form choice")
            if existing.intersection(seen):
                raise ValueError("candidate decision was already submitted")
            pending_ids = {c["id"] for c in run["pending"]}
            next_decisions = copy.deepcopy(run["decisions"] + decisions)
            decided = {d["candidate_id"] for d in next_decisions}
            complete = pending_ids.issubset(decided)
            applied = self._apply(run["original_segments"], run["candidates"], run["direct_decisions"] + next_decisions) if complete else None
            entry = {"batch_id": batch_id, "decisions": copy.deepcopy(decisions), "provenance": copy.deepcopy(provenance)}
            _atomic(submission_path, entry)
            run["decisions"] = next_decisions
            run.setdefault("provenance", []).append({"batch_id": batch_id, **copy.deepcopy(provenance)})
            _atomic(run_dir / "run.json", run)
            if not complete:
                return self._status(recording_id)
            return self._commit(run_dir, run, applied, transcript_revision, glossary_revision)

    @staticmethod
    def _recover_submissions(run_dir: Path, run: dict) -> dict:
        recorded = {d.get("candidate_id") for d in run.get("decisions", [])}
        for path in sorted(run_dir.glob("submission-*.json")):
            submission = _read(path, {})
            additions = submission.get("decisions", [])
            ids = [d.get("candidate_id") for d in additions if isinstance(d, dict)]
            if ids and not any(cid in recorded for cid in ids):
                run.setdefault("decisions", []).extend(additions)
                run.setdefault("provenance", []).append({"batch_id": submission.get("batch_id"),
                                                          **copy.deepcopy(submission.get("provenance", {}))})
                recorded.update(ids)
        return run

    @staticmethod
    def _validate_run_candidates(run: dict, glossary: dict) -> None:
        regenerated = _generate_candidates(run["recording_id"], run["original_segments"], glossary)
        if regenerated != run.get("candidates"):
            raise ValueError("terminology candidate snapshot was changed")

    def _apply(self, original_segments: list[dict], candidates: list[dict], decisions: list[dict]) -> dict:
        by_id = {str(s.get("segment_id", s.get("id", ""))): i for i, s in enumerate(original_segments)}
        decision_map: dict[str, dict] = {}
        for d in decisions:
            if d["candidate_id"] in decision_map:
                raise ValueError("duplicate candidate decision")
            decision_map[d["candidate_id"]] = d
        proposals = []
        seen_ids = {c["id"] for c in candidates}
        if set(decision_map) - seen_ids:
            raise ValueError("decision references unknown candidate")
        for c in candidates:
            if c["mode"] == "direct" and c["id"] not in decision_map:
                continue
            d = decision_map.get(c["id"])
            if d is None or d.get("target_id") is None:
                continue
            choice = next((x for x in c["choices"] if x["id"] == d["target_id"]), None)
            if choice is None:
                raise ValueError("target_id is not an approved form choice")
            idx = by_id.get(c["segment_id"])
            if idx is None:
                raise ValueError("candidate segment is missing")
            text = original_segments[idx].get("text", "")
            if not (0 <= c["start"] < c["end"] <= len(text)) or text[c["start"]:c["end"]] != c["source"]:
                raise ValueError("candidate quote or span does not match transcript")
            if c["start"] < 0:
                raise ValueError("candidate span is invalid")
            proposals.append((idx, c, choice, d))
        proposals.sort(key=lambda x: (x[0], x[1]["start"], x[1]["end"]))
        for pos, (idx, c, _, _) in enumerate(proposals):
            for other_idx, other, _, _ in proposals[pos + 1:]:
                if other_idx != idx:
                    if other_idx > idx:
                        break
                    continue
                if other["start"] < c["end"]:
                    raise ValueError("overlapping accepted terminology spans")
        segments = copy.deepcopy(original_segments)
        edits = []
        for idx, c, choice, d in sorted(proposals, key=lambda x: (x[0], -x[1]["start"])):
            segment = segments[idx]
            segment["text"] = segment["text"][:c["start"]] + choice["text"] + segment["text"][c["end"]:]
            if segment.get("words"):
                segment["terminology_alignment_status"] = "original_words_retained"
            edits.append({"candidate_id": c["id"], "segment_id": c["segment_id"], "start": c["start"], "end": c["end"],
                "source": c["source"], "replacement": choice["text"], "target_id": choice["id"], "kind": c["kind"],
                "reason_code": d.get("reason_code", "context_choice"), "canonicalization": bool(c.get("canonicalization")),
                "decision_provenance": copy.deepcopy(d.get("provenance", {}))})
        return {"segments": segments, "edits": edits}

    def _create_batches(self, run_dir: Path, pending: list[dict], segments: list[dict], glossary: dict) -> None:
        batches, current = [], []
        for candidate in pending:
            trial = current + [candidate]
            packet = {"topic": glossary.get("topic"), "candidates": trial}
            size = len(json.dumps(packet, ensure_ascii=False, separators=(",", ":")))
            # Reserve room for packet identifiers and revision fields added by next_batch.
            if len(trial) > _MAX_CANDIDATES or size > _MAX_PACKET_CHARS - 512:
                if not current:
                    raise ValueError(f"candidate {candidate['id']} exceeds the maximum terminology packet size")
                batches.append(current)
                current = [candidate]
                if len(json.dumps({"topic": glossary.get("topic"), "candidates": current}, ensure_ascii=False, separators=(",", ":"))) > _MAX_PACKET_CHARS - 512:
                    raise ValueError(f"candidate {candidate['id']} exceeds the maximum terminology packet size")
            else:
                current = trial
        if current:
            batches.append(current)
        persisted = []
        for group in batches:
            ids = [c["id"] for c in group]
            persisted.append({"id": hashlib.sha256("|".join(ids).encode()).hexdigest(), "candidates": group})
        _atomic(run_dir / "batches.json", persisted)

    def _commit(self, run_dir: Path, run: dict, applied: dict, tr: int, gr: int) -> dict[str, Any]:
        rid = run["recording_id"]
        decisions = {d.get("candidate_id"): d for d in run.get("direct_decisions", []) + run.get("decisions", [])}
        provenance_by_candidate = {}
        for submission_path in run_dir.glob("submission-*.json"):
            submission = _read(submission_path, {})
            for decision in submission.get("decisions", []):
                provenance_by_candidate[decision.get("candidate_id")] = {
                    "batch_id": submission.get("batch_id"), **copy.deepcopy(submission.get("provenance", {}))}
        candidate_by_id = {c.get("id"): c for c in run.get("candidates", [])}
        original_by_id = {str(s.get("id", i)): s for i, s in enumerate(run.get("original_segments", []))}
        for edit in applied["edits"]:
            candidate = candidate_by_id.get(edit.get("candidate_id"), {})
            original = original_by_id.get(str(edit.get("segment_id")), {})
            words = original.get("words", []) if isinstance(original.get("words"), list) else []
            anchor = {"segment_text": original.get("text", ""),
                      "left_context": str(original.get("text", ""))[:int(edit.get("start", 0))][-80:],
                      "right_context": str(original.get("text", ""))[int(edit.get("end", 0)):][:80],
                      "start": original.get("start"), "end": original.get("end"),
                      "word_ids": [w["word_id"] for w in words if isinstance(w, dict) and w.get("word_id")],
                      "source": edit.get("source")}
            edit["provenance"] = {"source": "approved_terminology", "transcript_revision": tr,
                                   "glossary_revision": gr, "transfer_anchor": anchor,
                                   **provenance_by_candidate.get(edit["candidate_id"], {})}
            if edit["candidate_id"] in decisions:
                edit["decision_reason"] = decisions[edit["candidate_id"]].get("reason_code", "context_choice")
        result_path = run_dir / "result.json"
        result = {"recording_id": rid, "expected_transcript_revision": tr, "glossary_revision": gr,
                  "glossary_path": run.get("glossary_path"),
                  "original_segments": run["original_segments"], "segments": applied["segments"],
                  "edits": applied["edits"], "candidates": run["candidates"],
                  "provenance": run.get("provenance", [])}
        if _read(result_path, None) is None:
            _atomic(result_path, result)
        manifest, data, _ = self._recording(rid)
        if manifest.get("transcript_revision") == tr and data.get("segments") == run["original_segments"] and applied["segments"] != run["original_segments"]:
            self.archive.write_transcript(rid, applied["segments"], execution=data.get("execution"), expected_revision=tr,
                                          transfer_corrections=False)
            manifest = self.archive.get(rid)
            tr = manifest["transcript_revision"]
        elif manifest.get("transcript_revision") == tr and applied["segments"] == run["original_segments"]:
            # No text changes: record completion without bumping transcript revision.
            pass
        elif manifest.get("transcript_revision") == tr + 1:
            current = _read(self.archive.directory(rid) / "transcript.json", {})
            if current.get("segments") != applied["segments"]:
                raise ValueError("transcript changed during terminology commit")
            tr += 1
        else:
            raise ValueError("transcript_revision is stale")
        _atomic(run_dir / "provenance.json", {"edits": applied["edits"], "review": run.get("provenance", [])})
        run["status"] = "ready"
        run["result_transcript_revision"] = tr
        _atomic(run_dir / "run.json", run)
        self._mark_stage(rid, "ready", tr, gr, run_dir.name)
        return self._status(rid)

    def _mark_stage(self, rid: str, status: str, transcript_revision: int, glossary_revision: int, run_id: str) -> None:
        manifest = self.archive.get(rid)
        stages = copy.deepcopy(manifest.get("stages", {}))
        stages["terminology"] = {"status": status, "transcript_revision": transcript_revision,
                                  "glossary_revision": glossary_revision, "run_id": run_id}
        self.archive.update(rid, stages=stages)
