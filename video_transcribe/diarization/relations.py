"""Separate observed temporal overlap from hypotheses about continuation."""


def _link(turn, other, kind, status):
    turn["relations"].append({"type": kind, "target_id": other["id"], "status": status})


def add_relations(turns, cfg):
    active = []
    timed = [t for t in turns if t["start"] is not None and t["end"] is not None]
    for turn in sorted(timed, key=lambda x: x["start"]):
        active = [t for t in active if t["end"] > turn["start"]]
        for other in active:
            _link(turn, other, "overlaps", "observed")
            _link(other, turn, "overlaps", "observed")
        active.append(turn)
    for i, turn in enumerate(turns):
        if not i or not turn["speaker"] or turn["start"] is None:
            continue
        prev = turns[i - 1]
        if turn["boundary"] == "length":
            _link(turn, prev, "continuation", "structural")
            continue
        if prev["end"] is None:
            continue
        if (
            turn["boundary"] == "part"
            and turn["start"] - prev["end"] <= cfg["turn_pause"]
        ):
            source = prev
        elif (
            i >= 2
            and prev["speaker"]
            and prev["speaker"] != turn["speaker"]
            and prev["end"] - prev["start"] <= cfg["short_response"]
            and turn["start"] - prev["end"] <= cfg["turn_pause"]
            and turns[i - 2]["end"] is not None
            and prev["start"] - turns[i - 2]["end"] <= cfg["turn_pause"]
        ):
            source = turns[i - 2]
        else:
            continue
        if source["speaker"] == turn["speaker"] and not source[
            "text"
        ].rstrip().endswith((".", "!", "?")):
            _link(turn, source, "possible_continuation", "hypothesis")
