"""Conservative, label-based evaluation for terminology pilot results."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _metrics(tp: int, fp: int, fn: int) -> dict[str, Any]:
    pden, rden = tp + fp, tp + fn
    precision = tp / pden if pden else None
    recall = tp / rden if rden else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "precision_wilson95": _wilson(tp, pden), "recall_wilson95": _wilson(tp, rden)}


def evaluate(recordings: list[dict[str, Any]], results: list[dict[str, Any]] | dict[str, Any],
             labels: list[dict[str, Any]], *, minimum_corrections: int = 200) -> dict[str, Any]:
    """Score edits against verified labels; unlabelled edits remain explicit and block acceptance."""
    if not isinstance(minimum_corrections, int) or minimum_corrections < 0:
        raise ValueError("minimum_corrections must be a non-negative integer")
    if isinstance(results, dict):
        results = [results]
    if not isinstance(recordings, list) or not isinstance(results, list) or not isinstance(labels, list):
        raise ValueError("recordings, results and labels must be lists")
    recording_map: dict[str, dict[str, Any]] = {}
    for recording in recordings:
        if not isinstance(recording, dict) or not isinstance(recording.get("recording_id"), str):
            raise ValueError("each recording must have a recording_id")
        rid = recording["recording_id"]
        if rid in recording_map:
            raise ValueError(f"duplicate recording_id: {rid}")
        if recording.get("split") not in {"development", "holdout"}:
            raise ValueError(f"invalid split for {rid}")
        recording_map[rid] = recording

    label_keys: dict[tuple[Any, ...], dict[str, Any]] = {}
    candidate_labels: dict[str, dict[str, Any]] = {}
    excluded_unverified = 0
    for label in labels:
        if not isinstance(label, dict):
            raise ValueError("each label must be an object")
        required = ("candidate_id", "recording_id", "segment_id", "start", "end", "source", "expected_target_id", "verified", "kind", "split")
        if any(key not in label for key in required):
            raise ValueError("label is missing a required field")
        rid = label["recording_id"]
        if rid not in recording_map:
            raise ValueError(f"label references unknown recording: {rid}")
        if label["split"] not in {"development", "holdout"} or label["split"] != recording_map[rid]["split"]:
            raise ValueError(f"split mismatch for recording {rid}")
        if label["kind"] not in {"alias", "asr_error"}:
            raise ValueError(f"invalid label kind: {label['kind']}")
        if not isinstance(label["verified"], bool):
            raise ValueError("label verified must be boolean")
        if not isinstance(label["start"], int) or not isinstance(label["end"], int) or label["start"] < 0 or label["end"] <= label["start"]:
            raise ValueError("label span is invalid")
        key = (rid, label["segment_id"], label["start"], label["end"])
        if key in label_keys:
            prior = label_keys[key]
            if prior != label:
                raise ValueError(f"inconsistent labels for span {key}")
            raise ValueError(f"duplicate label for span {key}")
        if label["candidate_id"] in candidate_labels:
            raise ValueError(f"duplicate candidate label: {label['candidate_id']}")
        label_keys[key] = label
        candidate_labels[label["candidate_id"]] = label
        if not label["verified"]:
            excluded_unverified += 1

    edits: list[dict[str, Any]] = []
    result_recordings: set[str] = set()
    canonicalization_meta: list[dict[str, Any]] = []
    for result in results:
        rid = result.get("recording_id")
        if rid not in recording_map:
            raise ValueError(f"result references unknown recording: {rid}")
        if rid in result_recordings:
            raise ValueError(f"duplicate result for recording: {rid}")
        result_recordings.add(rid)
        if not isinstance(result.get("edits", []), list):
            raise ValueError("result edits must be a list")
        for edit in result.get("edits", []):
            if not isinstance(edit, dict):
                raise ValueError("each edit must be an object")
            edit = dict(edit)
            edit.setdefault("recording_id", rid)
            if edit["recording_id"] != rid:
                raise ValueError("edit recording_id mismatch")
            edits.append(edit)
        if "canonicalization" in result:
            canonicalization_meta.append(result["canonicalization"])

    counters = {(split, kind): [0, 0, 0] for split in ("development", "holdout") for kind in ("alias", "asr_error")}
    matched_verified_edits: set[str] = set()
    unverified_edits: dict[str, int] = defaultdict(int)
    applied_by_split_kind: dict[tuple[str, str], int] = defaultdict(int)
    false_replacements: dict[str, int] = defaultdict(int)
    seen_label_edit: set[str] = set()
    for edit in edits:
        rid = edit.get("recording_id")
        if rid not in recording_map:
            raise ValueError(f"edit references unknown recording: {rid}")
        split = recording_map[rid]["split"]
        kind = edit.get("kind")
        if kind == "canonicalization":
            continue
        if kind not in {"alias", "asr_error"}:
            raise ValueError(f"invalid edit kind: {kind}")
        applied_by_split_kind[(split, kind)] += 1
        key = (rid, edit.get("segment_id"), edit.get("start"), edit.get("end"))
        label = label_keys.get(key)
        # Candidate id must also identify the labelled case when supplied.
        if label and edit.get("candidate_id") and edit["candidate_id"] != label["candidate_id"]:
            label = None
        if label is None or not label["verified"]:
            unverified_edits[split] += 1
            continue
        cid = label["candidate_id"]
        bucket = counters[(split, kind)]
        if label["kind"] != kind:
            # A verified case of another kind cannot validate this edit.
            unverified_edits[split] += 1
            continue
        seen_label_edit.add(cid)
        if label["expected_target_id"] is None:
            bucket[1] += 1
            false_replacements[split] += 1
        elif edit.get("target_id") == label["expected_target_id"] and edit.get("start") == label["start"] and edit.get("end") == label["end"]:
            bucket[0] += 1
            matched_verified_edits.add(cid)
        else:
            bucket[1] += 1
            false_replacements[split] += 1

    for label in labels:
        if not label["verified"]:
            continue
        split, kind = label["split"], label["kind"]
        if label["expected_target_id"] is not None and label["candidate_id"] not in matched_verified_edits:
            counters[(split, kind)][2] += 1

    summary: dict[str, Any] = {}
    for split in ("development", "holdout"):
        summary[split] = {kind: _metrics(*counters[(split, kind)]) for kind in ("alias", "asr_error")}
        summary[split]["applied"] = {kind: applied_by_split_kind[(split, kind)] for kind in ("alias", "asr_error")}
        summary[split]["unverified_edits"] = unverified_edits[split]
        summary[split]["false_replacements"] = false_replacements[split]
    canonicalization = {"present": bool(canonicalization_meta), "records": canonicalization_meta,
                        "precision": None, "applied": 0, "verified": 0, "unverified": 0}
    # Optional result metadata can provide independently computed canonicalization counts.
    for meta in canonicalization_meta:
        if isinstance(meta, dict):
            canonicalization["applied"] += int(meta.get("applied", 0))
            canonicalization["verified"] += int(meta.get("verified", 0))
            canonicalization["unverified"] += int(meta.get("unverified", 0))
            if "precision" in meta:
                canonicalization["precision"] = meta["precision"]

    reasons: list[str] = []
    verified_holdout_asr = counters[("holdout", "asr_error")][0] + counters[("holdout", "asr_error")][1]
    holdout_asr = summary["holdout"]["asr_error"]
    if not labels or not any(label["verified"] for label in labels):
        status = "insufficient_evidence"
        reasons.append("no_verified_labels")
    else:
        if applied_by_split_kind[("holdout", "asr_error")] < minimum_corrections:
            reasons.append("holdout_asr_error_minimum_not_met")
        if holdout_asr["precision"] is None or holdout_asr["precision"] < 0.995:
            reasons.append("holdout_asr_error_precision_below_0.995")
        if holdout_asr["recall"] is None or holdout_asr["recall"] < 0.80:
            reasons.append("holdout_asr_error_recall_below_0.80")
        if unverified_edits["holdout"] > 0:
            reasons.append("holdout_edits_not_all_audio_verified")
        dev_positive = sum(tp + fn for tp, fp, fn in (counters[("development", k)] for k in ("alias", "asr_error")))
        dev_missed = sum(counters[("development", k)][2] for k in ("alias", "asr_error"))
        if dev_positive and dev_missed:
            reasons.append("development_positive_cases_not_all_corrected")
        if false_replacements["development"]:
            reasons.append("development_false_replacements_present")
        if canonicalization["present"] and (canonicalization["precision"] is None or canonicalization["precision"] < 0.995):
            reasons.append("canonicalization_precision_below_0.995")
        status = "pass" if not reasons else "fail"
    return {"status": status, "reasons": reasons,
            "by_split": summary,
            "counts": {"labels_total": len(labels), "labels_verified": len(labels) - excluded_unverified,
                       "labels_excluded_unverified": excluded_unverified,
                       "edits_total": len(edits), "edits_unverified": sum(unverified_edits.values()),
                       "holdout_asr_error_applied": applied_by_split_kind[("holdout", "asr_error")]},
            "canonicalization": canonicalization}
