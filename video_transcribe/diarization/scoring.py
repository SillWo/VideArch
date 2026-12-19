"""Measure evidence without overwriting the model's overlapping tracks."""

from .candidates import coverage


def measure(word, tracks, exclusive, aliases):
    a, b = word["start"], word["end"]
    if a is None:
        return {}, 0.0, False, [], []
    spans, simultaneous, pieces = coverage(a, b, *tracks)
    extra = coverage(a, b, *exclusive)[0] if exclusive[0] else {}
    ranked = sorted(
        (s for s in spans if spans[s] > 0), key=lambda s: (-spans[s], aliases[s])
    )
    scores = {}
    for channel in ranked:
        value = spans[channel]
        item = {"duration": value, "fraction": value / (b - a)}
        if exclusive[0]:
            item["exclusive_fraction"] = extra.get(channel, 0.0) / (b - a)
        scores[aliases[channel]] = item
    margin = (
        (spans[ranked[0]] - (spans[ranked[1]] if len(ranked) > 1 else 0.0)) / (b - a)
        if ranked
        else 0.0
    )
    pairs = sorted(
        (sorted((aliases[x], aliases[y])), d) for (x, y), d in simultaneous.items()
    )
    activity = sorted((start, aliases[s]) for s in ranked for start, _ in pieces[s])
    return (
        scores,
        margin,
        bool(pairs),
        [{"speakers": pair, "duration": duration} for pair, duration in pairs],
        [s for _, s in activity],
    )
