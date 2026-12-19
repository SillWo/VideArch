"""Read-only transcript projections for agent callers."""

from __future__ import annotations

from .archive import _read


def _words(segment):
    """Legacy composite word times are part-local. New parent times are global."""
    origin = segment.get("global_start")
    local = segment.get("local_start")
    delta = (
        origin - local
        if origin is not None
        and local is not None
        and segment.get("speaker_scope") != "meeting"
        else 0
    )
    for word in segment.get("words") or []:
        w = dict(word) if isinstance(word, dict) else {"text": str(word)}
        for key in ("start", "end"):
            value = w.get(key)
            if isinstance(value, (int, float)):
                if delta:
                    w["local_" + key] = value
                w[key] = w.get("global_" + key, value + delta)
        yield w


def _project(s, decisions, role):
    words = list(_words(s))
    result = {k: s.get(k) for k in ("id", "speaker", "start", "end", "text", "part_id")}
    result.update(
        evidence_id=s["id"],
        speaker_scope=s.get(
            "speaker_scope", "part" if s.get("part_id") else "recording"
        ),
        relations=s.get("relations", []),
        attribution=s.get("attribution", {"status": "unknown"}),
    )
    for k in ("local_start", "local_end", "global_start", "global_end", "boundary"):
        if k in s:
            result[k] = s[k]
    if role:
        result["context_role"] = role
    result["word_times_ms"] = [
        [round(w["start"] * 1000), round(w["end"] * 1000)]
        if all(isinstance(w.get(k), (float, int)) for k in ("start", "end"))
        and w.get("timing_unit") != "segment"
        else None
        for w in words
    ]
    result["text_words_mismatch"] = not words or "".join(
        str(w.get("text", "")).strip() for w in words
    ) != "".join((s.get("text") or "").split())
    # Keep compact seam evidence, without repeating the part for every normal word.
    spans = [
        {"word_index": i, "spans": w["media_spans"]}
        for i, w in enumerate(words)
        if len(w.get("media_spans", [])) > 1
    ]
    if spans:
        result["media_spans"] = spans
    if decisions is not None:
        for w in words:
            if w.get("word_id") in decisions:
                w["decision"] = decisions[w["word_id"]]
        result["words"] = words
    return result


def project_transcript(
    archive,
    recording_id,
    manifest,
    data,
    *,
    view="legacy",
    evidence_id=None,
    context=0,
    expected_revision=None,
    limit=100,
    offset=0,
    start=None,
    end=None,
):
    if view not in {"legacy", "compact", "detailed"}:
        raise ValueError("view must be legacy, compact, or detailed")
    revision = manifest.get("transcript_revision", 0)
    if expected_revision is not None and expected_revision != revision:
        raise ValueError(
            f"transcript revision mismatch: expected {expected_revision}, current {revision}"
        )
    if view == "legacy" and evidence_id is None and not context:
        return None
    if context and not evidence_id:
        raise ValueError("context requires evidence_id")
    if limit < 1 or offset < 0 or context < 0:
        raise ValueError(
            "limit must be positive, offset and context must be non-negative"
        )
    selected = []
    for s in data.get("segments", []):
        if start is not None and (s.get("end") is None or s["end"] < start):
            continue
        if end is not None and (s.get("start") is None or s["start"] > end):
            continue
        selected.append(s)
    roles = {}
    if evidence_id:
        idx = next((i for i, s in enumerate(selected) if s["id"] == evidence_id), None)
        if idx is None:
            raise ValueError(f"evidence_id not found: {evidence_id}")

        def targets(s):
            return {rel.get("target_id") for rel in s.get("relations", [])}

        hit = selected[idx]
        related = targets(hit)
        related.update(s["id"] for s in selected if evidence_id in targets(s))
        n = min(context, 20)
        roles = {s["id"]: "neighbor" for s in selected[max(0, idx - n) : idx + n + 1]}
        roles.update({key: "related" for key in related})
        roles[evidence_id] = "hit"
        # Put the match first on a constrained first page.
        selected = [hit] + [
            s for s in selected if s["id"] != evidence_id and s["id"] in roles
        ]
    total = len(selected)
    page = selected[offset : offset + min(limit, 500)]
    extra = {}
    decisions = None
    transfer = data.get("correction_transfer") or {"applied": [], "needs_review": []}
    if view == "detailed":
        execution = (data.get("execution") or {}).get("speaker_attribution") or {}
        cp = _read(
            archive.directory(recording_id)
            / "work"
            / "checkpoints"
            / "speaker_attribution.json",
            {},
        )
        compatible = bool(
            execution.get("fingerprint")
            and cp.get("fingerprint") == execution["fingerprint"]
        )
        result = (cp.get("result") or {}) if compatible else {}
        decisions = {
            d["word_id"]: d for d in result.get("decisions", []) if d.get("word_id")
        }
        extra.update(
            decisions_available=bool(decisions),
            diagnostics=result.get("diagnostics", execution.get("diagnostics")),
            correction_transfer=transfer,
        )
    next_offset = offset + len(page) if offset + len(page) < total else None
    draft = (
        manifest.get("stages", {}).get("pipeline", {}).get("status")
        == "preliminary_ready"
    )
    return dict(
        recording_id=recording_id,
        transcript_revision=revision,
        view="compact" if view == "legacy" else view,
        segments=[_project(s, decisions, roles.get(s["id"])) for s in page],
        total=total,
        offset=offset,
        next_offset=next_offset,
        complete=next_offset is None,
        incomplete=next_offset is not None or context > 20,
        context_truncated=context > 20,
        preliminary_ready=draft,
        word_time_origin="meeting_start",
        word_time_source="asr",
        needs_review_count=len(transfer["needs_review"]),
        **extra,
    )
