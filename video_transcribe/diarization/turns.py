"""Form turns from ordered word references, never by a second time lookup."""

from .resolution import answer


def _boundary(group, w, cfg):
    last = group[-1]
    if w["part_id"] != last["part_id"]:
        return "part"
    if last["speaker"] != w["speaker"]:
        return "speaker"
    if (w["start"] is None) != (last["end"] is None):
        return "timing"
    unknown = w["speaker"] is None
    if unknown and (
        last["reason"] != w["reason"]
        or last.get("chain") != w.get("chain")
        or set(last["scores"]) != set(w["scores"])
        or last["segment_index"] != w["segment_index"]
    ):
        return "evidence"
    if w["start"] is None:
        return None
    gap = w["start"] - last["end"]
    pause = (
        cfg["unknown_pause"]
        if unknown
        else cfg["overlap_pause"]
        if w["overlap"] or last["overlap"]
        else cfg["turn_pause"]
    )
    if gap > pause:
        return "pause"
    stop = last["text"].rstrip().endswith((".", "?", "!", "…"))
    if (unknown and stop) or (
        answer(w)
        and (stop or w["segment_index"] != last["segment_index"])
        and gap > 0.1
    ):
        return "response"
    elapsed = w["start"] - group[0]["start"]
    if elapsed >= cfg["long_turn"] and (
        stop or gap > 0.15 or elapsed >= 1.25 * cfg["long_turn"]
    ):
        return "length"
    return None


def _turn(group, number, boundary):
    first = group[0]
    speaker = first["speaker"]
    reasons = list(dict.fromkeys(w["reason"] for w in group))
    candidates = list(dict.fromkeys(s for w in group for s in w["scores"]))
    for word in group:
        if (
            word.get("refinement")
            and word.get("speaker")
            and word["speaker"] not in candidates
        ):
            candidates.append(word["speaker"])
    text = "".join(w["separator"] + w["text"] for w in group)
    words = []
    for w in group:
        item = {key: w[key] for key in ("text", "start", "end", "word_id")}
        item.update(
            candidates=list(w["scores"]),
            attribution={key: w[key] for key in ("reason", "overlap", "speaker")},
        )
        if w.get("refinement"):
            if w.get("speaker") and w["speaker"] not in item["candidates"]:
                item["candidates"].append(w["speaker"])
            item["refinement"] = dict(w["refinement"])
        if w["fallback"]:
            item["timing_unit"] = "segment"
        words.append(item)
    attribution = {
        "status": "assigned"
        if speaker
        else ("ambiguous" if "ambiguous" in reasons else "unresolved"),
        "reason": reasons[0] if len(reasons) == 1 else "mixed",
        "reasons": reasons,
        "candidates": candidates,
        "overlap": any(w["overlap"] for w in group),
    }
    if speaker is None and any(w.get("_windowed") for w in group):
        attribution["label"] = "Говорящий не определён"
    return dict(
        id=f"turn-{number}",
        start=min(w["start"] for w in group) if first["start"] is not None else None,
        end=max(w["end"] for w in group) if first["end"] is not None else None,
        text=" ".join(text.split()),
        speaker=speaker,
        speaker_scope="meeting",
        speaker_ids=sorted(int(s[8:]) for s in candidates),
        words=words,
        relations=[],
        boundary=boundary,
        attribution=attribution,
        **({"part_id": first["part_id"]} if first["part_id"] is not None else {}),
    )


def make_turns(words, cfg):
    turns = []
    group = []
    boundary = "start"
    for word in words:
        split = _boundary(group, word, cfg) if group else None
        if split:
            turns.append(_turn(group, len(turns) + 1, boundary))
            group = []
            boundary = split
        group.append(word)
    if group:
        turns.append(_turn(group, len(turns) + 1, boundary))
    return turns
