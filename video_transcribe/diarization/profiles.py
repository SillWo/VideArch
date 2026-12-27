"""Per-meeting WeSpeaker profiles for conservative speaker review."""

from __future__ import annotations

import math
from collections import defaultdict


def _np():
    import numpy as np

    return np


def _unit(value):
    np = _np()
    row = np.asarray(value, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(row))
    if not np.isfinite(row).all() or not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding must be a finite nonzero vector")
    return row / norm


def _robust_center(values):
    np = _np()
    rows = np.stack([_unit(value) for value in values])
    similarities = rows @ rows.T
    medoid = rows[int(np.argmax(np.median(similarities, axis=1)))]
    return _unit(rows[(rows @ medoid) >= 0.32].mean(axis=0))


def _duration(sample):
    return sum(max(0.0, b - a) for a, b in sample["intervals"])


def _overlap(left, right):
    return any(a < d and c < b for a, b in left for c, d in right)


def _split_intervals(spans, count):
    """Split concatenated centisecond spans like numpy.array_split."""
    pieces = [(int(a) * 160, int(b) * 160) for a, b in spans]
    lengths = [max(0, b - a) for a, b in pieces]
    total = sum(lengths)
    if total <= 0 or count <= 0:
        return []
    quotient, remainder = divmod(total, count)
    sizes = [quotient + (index < remainder) for index in range(count)]
    result = []
    for index, size in enumerate(sizes):
        lo = index * quotient + min(index, remainder)
        hi, mapped, offset = lo + size, [], 0
        for (start, _), length in zip(pieces, lengths):
            left, right = max(lo, offset), min(hi, offset + length)
            if right > left:
                mapped.append(
                    [(left - offset + start) / 16000, (right - offset + start) / 16000]
                )
            offset += length
        result.append(mapped)
    return result


def _cluster(samples, check):
    np = _np()
    groups, sums = [], []
    for sample in samples:
        check()
        vector = _unit(sample["vec"])
        if vector.size != 256:
            sample["group"] = None
            continue
        sample["vec"] = vector
        if not groups:
            groups.append([sample])
            sums.append(vector.copy())
            continue
        scores = [float(np.dot(vector, _unit(total))) for total in sums]
        best = max(range(len(scores)), key=lambda index: (scores[index], -index))
        if scores[best] >= 0.55:
            groups[best].append(sample)
            sums[best] += vector
        else:
            groups.append([sample])
            sums.append(vector.copy())
    while True:
        check()
        centers = [_unit(total) for total in sums]
        pair = None
        for left in range(len(groups)):
            for right in range(left):
                score = float(np.dot(centers[left], centers[right]))
                candidate = (score, -left, -right)
                if score >= 0.62 and (pair is None or candidate > pair[0]):
                    pair = (candidate, left, right)
        if pair is None:
            break
        _, left, right = pair
        groups[right].extend(groups[left])
        sums[right] += sums[left]
        del groups[left]
        del sums[left]
    groups.sort(key=lambda g: (min(x["start"] for x in g), len(g)))
    accepted = []
    for group in groups:
        intervals = sorted(i for sample in group for i in sample["intervals"])
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        if len(group) >= 2 and sum(b - a for a, b in merged) >= 6:
            accepted.append(group)
    for group_id, group in enumerate(accepted, 1):
        for sample in group:
            sample["group"] = group_id
    for sample in samples:
        sample.setdefault("group", None)
    intervals = sorted(
        (start, end, id(sample))
        for sample in samples
        for start, end in sample["intervals"]
    )
    non_overlapping = True
    furthest_end = float("-inf")
    furthest_sample = None
    for start, end, sample_id in intervals:
        if start < furthest_end and sample_id != furthest_sample:
            non_overlapping = False
            break
        if end > furthest_end:
            furthest_end = end
            furthest_sample = sample_id
    sums_by_group = defaultdict(lambda: [None, 0])
    for sample in samples:
        group = sample.get("group")
        if group is None:
            continue
        if sums_by_group[group][0] is None:
            sums_by_group[group][0] = sample["vec"].copy()
        else:
            sums_by_group[group][0] += sample["vec"]
        sums_by_group[group][1] += 1
    return {
        "samples": samples,
        "sums": dict(sums_by_group),
        "non_overlapping": non_overlapping,
    }


def _chain_labels(words):
    totals = defaultdict(lambda: defaultdict(float))
    for word in words:
        chain, label = word.get("chain"), word.get("speaker")
        start, end = word.get("start"), word.get("end")
        if chain is None or label is None or start is None or end is None:
            continue
        try:
            number = int(str(label).removeprefix("speaker_"))
            totals[int(chain)][number] += max(0.01, float(end) - float(start))
        except (TypeError, ValueError):
            continue
    return {
        chain: max(labels, key=lambda x: (labels[x], -x))
        for chain, labels in totals.items()
        if labels
    }


def _sample_label(sample, chain_labels):
    return chain_labels.get(int(sample["chain"]))


def _centers_for(bank, intervals, *, exclude_sample=None):
    np = _np()
    if exclude_sample is not None and bank["non_overlapping"]:
        group = exclude_sample.get("group")
        return {
            candidate: _unit(
                total - (exclude_sample["vec"] if candidate == group else 0)
            )
            for candidate, (total, count) in bank["sums"].items()
            if count - (candidate == group) >= 2
        }
    grouped = defaultdict(list)
    for sample in bank["samples"]:
        group = sample.get("group")
        if group is not None and not _overlap(sample["intervals"], intervals):
            grouped[int(group)].append(sample["vec"])
    return {
        group: _unit(np.mean(np.stack(rows), axis=0))
        for group, rows in grouped.items()
        if len(rows) >= 2
    }


def _score(vector, centers):
    np = _np()
    if vector is None or not centers:
        return None, None, None
    normalized = _unit(vector)
    scores = sorted(
        (
            (float(np.dot(normalized, center)), group)
            for group, center in centers.items()
        ),
        reverse=True,
    )
    score, group = scores[0]
    margin = score - (scores[1][0] if len(scores) > 1 else -1.0)
    return group, score, margin


def _merge_runs(items):
    items.sort(key=lambda x: (x["source"], x["alt"] or 0, x["start"], x["end"]))
    result = []
    for item in items:
        if (
            result
            and result[-1]["source"] == item["source"]
            and result[-1]["alt"] == item["alt"]
            and item["start"] - result[-1]["end"] <= 1.1
        ):
            result[-1]["end"] = max(result[-1]["end"], item["end"])
            result[-1]["word_ids"].extend(item["word_ids"])
        else:
            result.append(dict(item))
    for item in result:
        item["word_ids"] = list(dict.fromkeys(item["word_ids"]))
    return result


def _window_conflicts(words, windows, mappings, chain_labels, hints, check):
    conflicts = []
    ordered = sorted(windows, key=lambda w: (w["l"], w["h"]))
    for index in range(len(ordered) - 1):
        check()
        left, right = ordered[index : index + 2]
        lo, hi = (
            max(float(left["l"]), float(right["l"])),
            min(float(left["h"]), float(right["h"])),
        )
        if hi <= lo:
            continue
        for word in words:
            start, end, label = word.get("start"), word.get("end"), word.get("speaker")
            if start is None or end is None or label is None:
                continue
            midpoint = (float(start) + float(end)) / 2
            if not lo <= midpoint < hi:
                continue

            def at(window, mapping, midpoint):
                active = {
                    item["speaker"]
                    for item in window.get("ts", [])
                    if item.get("start") is not None
                    and item.get("end") is not None
                    and float(item["start"]) <= midpoint < float(item["end"])
                }
                chains = {mapping[sid] for sid in active if sid in mapping}
                return (
                    chain_labels.get(next(iter(chains))) if len(chains) == 1 else None
                )

            a, b = (
                at(left, mappings[index], midpoint),
                at(right, mappings[index + 1], midpoint),
            )
            if a is None or b is None or a == b:
                continue
            try:
                actual = int(str(label).removeprefix("speaker_"))
            except ValueError:
                continue
            if actual == a:
                alt = b
            elif actual == b:
                alt = a
            else:
                continue
            if tuple(sorted((actual, alt))) not in hints:
                conflicts.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "source": actual,
                        "alt": alt,
                        "word_ids": [word["word_id"]],
                    }
                )
    return _merge_runs(conflicts)


def build_review(words, windows, mappings, spans, vectors, hints, *, check):
    """Build B profiles and acoustic review flags for one meeting."""
    samples = []
    for raw_chain in sorted(vectors):
        check()
        chain = int(raw_chain)
        rows = vectors[raw_chain]
        intervals_by_vector = _split_intervals(spans.get(chain, []), len(rows))
        if len(intervals_by_vector) != len(rows):
            continue
        for vector, intervals in zip(rows, intervals_by_vector):
            try:
                unit = _unit(vector)
            except (TypeError, ValueError):
                continue
            if unit.size == 256 and intervals:
                samples.append(
                    {
                        "start": intervals[0][0],
                        "end": intervals[-1][1],
                        "intervals": intervals,
                        "chain": chain,
                        "vec": unit,
                        "group": None,
                    }
                )
    samples.sort(key=lambda x: (x["start"], x["end"], x["chain"]))
    bank = _cluster(samples, check)
    chain_labels = _chain_labels(words)
    tally, confident, scored = (
        defaultdict(lambda: defaultdict(float)),
        defaultdict(float),
        [],
    )
    for sample in samples:
        check()
        if _duration(sample) < 2:
            continue
        label = _sample_label(sample, chain_labels)
        if label is None:
            continue
        centers = _centers_for(bank, sample["intervals"], exclude_sample=sample)
        group, score, margin = _score(sample["vec"], centers)
        scored.append((sample, label, group, score, margin, frozenset(centers)))
        if group is not None and score >= 0.50 and margin >= 0.10:
            tally[label][group] += _duration(sample)
            confident[label] += _duration(sample)
    mapping, winner_seconds = {}, {}
    for label, groups in tally.items():
        group, duration = max(groups.items(), key=lambda x: (x[1], -x[0]))
        if duration >= 6 and duration / max(confident[label], 1e-9) >= 0.60:
            mapping[label] = group
            winner_seconds[label] = duration
    reverse = {}
    for label, group in mapping.items():
        if (
            group not in reverse
            or winner_seconds[label] > winner_seconds[reverse[group]]
        ):
            reverse[group] = label
    flags = []
    for sample, source, group, score, margin, available_groups in scored:
        if (
            source not in mapping
            or group is None
            or mapping[source] == group
            or score < 0.58
            or margin < 0.15
        ):
            continue
        if mapping[source] not in available_groups:
            continue
        islands = []
        for start, end in sorted(sample["intervals"]):
            if islands and start - islands[-1][1] <= 1:
                islands[-1][1] = max(islands[-1][1], end)
            else:
                islands.append([start, end])
        for start, end in islands:
            if end - start < 1:
                continue
            ids = [
                w["word_id"]
                for w in words
                if w.get("start") is not None
                and w.get("end") is not None
                and start <= (float(w["start"]) + float(w["end"])) / 2 < end
                and w.get("chain") == sample["chain"]
                and w.get("speaker") == f"speaker_{source}"
            ]
            flags.append(
                {
                    "start": start,
                    "end": end,
                    "source": source,
                    "alt": reverse.get(group),
                    "score": score,
                    "margin": margin,
                    "neighbor": False,
                    "chain": sample["chain"],
                    "group": group,
                    "word_ids": ids,
                }
            )
    neighbor = (
        _window_conflicts(
            words,
            windows,
            mappings,
            chain_labels,
            {tuple(sorted(pair)) for pair in hints},
            check,
        )
        if flags
        else []
    )
    for flag in flags:
        matches = [
            x
            for x in neighbor
            if x["source"] == flag["source"]
            and x["alt"] == flag["alt"]
            and x["start"] < flag["end"]
            and x["end"] > flag["start"]
        ]
        flag["neighbor"] = bool(matches)
        if matches:
            flag["start"] = min([flag["start"]] + [x["start"] for x in matches])
            flag["end"] = max([flag["end"]] + [x["end"] for x in matches])
            flag["word_ids"] = list(
                dict.fromkeys(
                    flag["word_ids"] + [wid for x in matches for wid in x["word_ids"]]
                )
            )
    return bank, mapping, flags


def match_voice(bank, start, end, seconds, vectors):
    """Match one local rerun voice to a B profile with leave-window-out centers."""
    try:
        if float(seconds) < 1.5 or not vectors:
            return None
        voice = _robust_center(vectors)
        if voice.size != 256:
            return None
        centers = _centers_for(bank, [(float(start), float(end))])
        group, score, margin = _score(voice, centers)
        return group if group is not None and score >= 0.50 and margin >= 0.10 else None
    except (TypeError, ValueError, OverflowError):
        return None
