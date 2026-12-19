"""Conservative transfer of confirmed terminology corrections."""

from __future__ import annotations

import json
from pathlib import Path


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _records(folder: Path):
    runs = folder / "terminology"
    if not runs.is_dir():
        return
    for provenance_path in sorted(runs.glob("run-*/provenance.json")):
        data = _read(provenance_path) or {}
        edits = data.get("edits", [])
        run = _read(provenance_path.parent / "run.json") or {}
        originals = {
            str(s.get("id", i)): s
            for i, s in enumerate(run.get("original_segments", []))
        }
        for edit in edits:
            if (
                not isinstance(edit, dict)
                or not edit.get("replacement")
                or not edit.get("source")
            ):
                continue
            anchor = (edit.get("provenance") or {}).get("transfer_anchor")
            if not isinstance(anchor, dict):
                seg = originals.get(str(edit.get("segment_id")), {})
                txt = str(seg.get("text", ""))
                start, end = edit.get("start", 0), edit.get("end", 0)
                anchor = {
                    "segment_text": txt,
                    "left_context": txt[max(0, int(start) - 80) : int(start)],
                    "right_context": txt[int(end) : int(end) + 80],
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "word_ids": [
                        w.get("word_id")
                        for w in seg.get("words", [])
                        if isinstance(w, dict)
                    ],
                }
            yield {
                "id": str(
                    edit.get("candidate_id")
                    or f"{provenance_path.parent.name}:{edit.get('segment_id')}:{edit.get('start')}"
                ),
                "source": edit["source"],
                "replacement": edit["replacement"],
                "anchor": anchor,
                "source_run": provenance_path.parent.name,
                "source_path": provenance_path.relative_to(folder).as_posix(),
            }


def _matches(edit, segments):
    """Match complete occurrences, including a replacement already in the ASR text."""
    import re

    anchor = edit["anchor"]
    ids = [x for x in anchor.get("word_ids", []) if x]
    left = (anchor.get("left_context") or "")[-32:]
    right = (anchor.get("right_context") or "")[:32]
    a, b = anchor.get("start"), anchor.get("end")
    options = sorted({edit["source"], edit["replacement"]}, key=len, reverse=True)
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(x) for x in options) + r")(?!\w)"
    )
    for i, seg in enumerate(segments):
        text = seg["text"]
        start, end = seg.get("start"), seg.get("end")
        timed = all(isinstance(t, (int, float)) for t in (a, b, start, end))
        if timed and (end <= a or start >= b):
            continue
        new_ids = [
            w.get("word_id") for w in seg.get("words") or [] if isinstance(w, dict)
        ]
        common = set(ids).intersection(new_ids)
        same_order = bool(common) and [x for x in ids if x in common] == [
            x for x in new_ids if x in common
        ]
        for m in pattern.finditer(text):
            before = text[: m.start()]
            after = text[m.end() :]
            # Require both available sides adjacent to the match. A split can
            # shorten context only if ordered word references were preserved.
            if (
                left
                and not before.endswith(left)
                and not (same_order and left.endswith(before))
            ):
                continue
            if (
                right
                and not after.startswith(right)
                and not (same_order and right.startswith(after))
            ):
                continue
            if not same_order and not (timed and (left.strip() or right.strip())):
                continue
            yield i, m.start(), m.end(), m.group() == edit["replacement"]


def transfer_confirmed_edits(folder: Path, segments: list[dict], previous=None):
    """Resolve against the unchanged text first, then apply disjoint ranges backwards."""
    applied, review, planned = [], [], {}
    for edit in _records(folder):
        ref = {
            "edit_id": edit["id"],
            "source_run": edit["source_run"],
            "source_path": edit["source_path"],
            "source": edit["source"],
            "replacement": edit["replacement"],
        }
        matches = list(_matches(edit, segments))
        if len(matches) != 1:
            review.append(
                {
                    **ref,
                    "status": "needs_review",
                    "reason": "ambiguous_anchor_match"
                    if matches
                    else "no_unique_anchor_match",
                }
            )
            continue
        idx, a, b, done = matches[0]
        ref["segment_id"] = segments[idx]["id"]
        planned.setdefault(idx, {}).setdefault((a, b, edit["replacement"]), (ref, done))
    for idx, edits in planned.items():
        text = segments[idx]["text"]
        for key, (ref, done) in sorted(edits.items(), reverse=True):
            a, b, replacement = key
            if any(k != key and k[0] < b and k[1] > a for k in edits):
                review.append(
                    {**ref, "status": "needs_review", "reason": "conflicting_edits"}
                )
                continue
            if not done:
                text = text[:a] + replacement + text[b:]
            applied.append(
                {**ref, "status": "already_corrected" if done else "applied"}
            )
        segments[idx]["text"] = text
    return {"applied": applied, "needs_review": review}
