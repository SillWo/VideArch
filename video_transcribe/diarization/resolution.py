"""Conservative decisions. Context can support but never manufacture a voice."""


def answer(word):
    return word["text"].strip().casefold().rstrip(".,?!…") in {
        "да",
        "нет",
        "ага",
        "угу",
        "ок",
        "давай",
        "хорошо",
        "спасибо",
        "yes",
        "no",
    }


def anchor(word, cfg):
    scores = word["scores"]
    if not scores:
        return None, "no_time" if word["start"] is None else "no_activity"
    best = next(iter(scores))
    top = scores[best]
    if word["fallback"]:
        if len(scores) == 1 and top["fraction"] >= 0.99:
            return best, "whole_segment_coverage"
        return None, "uncertain_segment"
    if len(scores) > 1 and word["margin"] <= max(1e-9, cfg["min_margin"]):
        return None, "ambiguous"
    if top["fraction"] >= cfg["min_coverage"] and (
        top["duration"] >= cfg["min_duration"] or top["fraction"] >= 0.9
    ):
        return best, "direct_coverage"
    return None, "weak_coverage"


def contextualize(words, cfg):
    # Freeze direct evidence before filling any gaps.
    anchors = [w["speaker"] for w in words]
    for i, w in enumerate(words):
        if anchors[i] or w["fallback"] or not w["scores"]:
            continue
        best = next(iter(w["scores"]))
        top = w["scores"][best]
        if (
            top["duration"] < cfg["edge_duration"]
            or top["fraction"] < cfg["edge_coverage"]
        ):
            continue
        support = []
        for j in (i - 1, i + 1):
            if (
                not 0 <= j < len(words)
                or not anchors[j]
                or words[j]["part_id"] != w["part_id"]
            ):
                continue
            left, right = words[min(i, j)], words[max(i, j)]
            if right["start"] - left["end"] <= cfg["turn_pause"]:
                support.append(anchors[j])
        if best not in support:
            continue
        if w["reason"] == "ambiguous":
            # Never break a tie by the speaker number or a single neighbour.
            if w["margin"] <= 1e-9 or support != [best, best] or answer(w):
                continue
            if top.get("exclusive_fraction", 0) < cfg["min_coverage"]:
                continue
        w.update(speaker=best, reason="supported_edge")
    i = 0
    while i < len(words):
        if words[i]["reason"] != "no_activity":
            i += 1
            continue
        j = i + 1
        while j < len(words) and words[j]["reason"] == "no_activity":
            j += 1
        if (
            i
            and j < len(words)
            and j - i <= cfg["bridge_max_words"]
            and anchors[i - 1]
            and anchors[i - 1] == anchors[j]
        ):
            left, right = words[i - 1], words[j]
            gap = words[i:j]
            if (
                max(right["start"] - left["end"], gap[-1]["end"] - gap[0]["start"])
                <= cfg["bridge_max_duration"]
                and all(x["part_id"] == left["part_id"] for x in words[i : j + 1])
                and not left["text"].rstrip().endswith((".", "?", "!", "…"))
                and not any(
                    answer(x)
                    or x["fallback"]
                    or x["segment_index"] != left["segment_index"]
                    for x in gap
                )
            ):
                for x in gap:
                    x.update(speaker=anchors[j], reason="bridged_internal_gap")
        i = j
