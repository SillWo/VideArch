"""Indexed interval coverage and real cross-channel simultaneity."""

from collections import defaultdict
from bisect import bisect_right
from math import isfinite


def index(intervals):
    raw = defaultdict(list)
    for x in intervals:
        a, b = float(x["start"]), float(x["end"])
        if (
            not isinstance(x["speaker"], (str, int))
            or isinstance(x["speaker"], bool)
            or not str(x["speaker"]).strip()
        ):
            raise ValueError("invalid voice ID")
        if not isfinite(a) or not isfinite(b) or a < 0 or b <= a:
            raise ValueError("speaker interval end must exceed start")
        raw[x["speaker"]].append((a, b))
    merged = {}
    starts = {}
    for sp, vals in raw.items():
        vals.sort()
        out = []
        for a, b in vals:
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        merged[sp] = out
        starts[sp] = [x[0] for x in out]
    return merged, starts


def coverage(a, b, merged, starts):
    scores = {}
    spans = {}
    for sp, vals in merged.items():
        i = max(0, bisect_right(starts[sp], a) - 1)
        got = []
        while i < len(vals) and vals[i][0] < b:
            l = max(a, vals[i][0])
            r = min(b, vals[i][1])
            if r > l:
                got.append((l, r))
            i += 1
        scores[sp] = sum(r - l for l, r in got)
        spans[sp] = got
    # Concurrent active voices require actual temporal intersection.
    active = []
    for sp, ss in spans.items():
        if ss:
            active.append((sp, ss))
    concurrent = {}
    for i, (a_id, xs) in enumerate(active):
        for b_id, ys in active[i + 1 :]:
            duration = 0.0
            x = y = 0
            while x < len(xs) and y < len(ys):
                duration += max(0.0, min(xs[x][1], ys[y][1]) - max(xs[x][0], ys[y][0]))
                if xs[x][1] < ys[y][1]:
                    x += 1
                else:
                    y += 1
            if duration > 0:
                concurrent[a_id, b_id] = duration
    return scores, concurrent, spans
