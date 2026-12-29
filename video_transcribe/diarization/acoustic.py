"""Independent, per-meeting acoustic checks for windowed speaker labels."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict


def _cores(samples, check):
    import numpy as np

    from .profiles import _unit

    grouped = defaultdict(list)
    for index, sample in enumerate(samples):
        check()
        grouped[sample["label"]].append(index)
    cores = {}
    for label, indices in grouped.items():
        check()
        if len(indices) < 3:
            continue
        matrix = np.stack([samples[i]["vec"] for i in indices])
        medians = np.empty(len(indices), dtype=np.float64)
        for start in range(0, len(indices), 128):
            check()
            medians[start : start + 128] = np.median(
                matrix[start : start + 128] @ matrix.T, axis=1
            )
        medoid = matrix[int(np.argmax(medians))]
        kernel = [
            i for i in indices if float(np.dot(samples[i]["vec"], medoid)) >= 0.55
        ]
        if len(kernel) >= 3:
            total = np.sum([samples[index]["vec"] for index in kernel], axis=0)
            cores[label] = (frozenset(kernel), total, _unit(total))
    return cores


def _prepare_words(words, check):
    by_chain = defaultdict(list)
    for word in words:
        check()
        if (
            word.get("chain") is not None
            and word.get("speaker") is not None
            and word.get("start") is not None
            and word.get("end") is not None
        ):
            by_chain[word["chain"]].append(word)
    midpoints = {}
    for chain, rows in by_chain.items():
        check()
        rows.sort(key=lambda word: (float(word["start"]) + float(word["end"])) / 2)
        midpoints[chain] = [
            (float(word["start"]) + float(word["end"])) * 50 for word in rows
        ]
    return by_chain, midpoints


def _match(sample, sample_index, cores):
    import numpy as np

    from .profiles import _unit

    label = sample["label"]
    scores = {}
    for candidate, (members, total, center) in cores.items():
        if candidate == label and sample_index in members:
            # Exclude only the sample being checked from its own core center.
            total = total - sample["vec"]
            center = _unit(total)
        scores[candidate] = float(np.dot(sample["vec"], center))
    if label not in scores:
        return None
    decision = _confident_match(scores)
    if decision is None or decision[0] == label:
        return None
    return decision


def _confident_match(scores):
    if len(scores) < 2:
        return None
    ordered = sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))
    target, similarity = ordered[0]
    margin = similarity - ordered[1][1]
    if similarity < 0.58 or margin < 0.15:
        return None
    return target, similarity, margin


def _apply_transfer(sample, decision, check):
    target, similarity, margin = decision
    changed = 0
    for word in sample["editable_words"]:
        check()
        if word.get("speaker") != sample["label"]:
            continue
        previous = word.get("refinement")
        refinement = {
            "action": "acoustic_transfer",
            "from": sample["label"],
            "to": target,
            "start": sample["start"],
            "end": sample["end"],
            "similarity": float(similarity),
            "margin": float(margin),
        }
        if previous is not None:
            refinement["previous"] = previous
        word["speaker"] = target
        word["reason"] = "voice_acoustic_transfer"
        word["refinement"] = refinement
        changed += 1
    return changed


def _gap_requests(words, windows, first_key, check):
    import numpy as np

    from .windows import _atgrid

    requests, gaps = {}, {}
    by_window = defaultdict(list)
    for word in words:
        check()
        if (
            word.get("speaker") is None
            and word.get("reason") == "no_activity"
            and word.get("window") is not None
            and word.get("start") is not None
            and word.get("end") is not None
        ):
            by_window[word["window"]].append(word)

    ordered = sorted(windows, key=lambda window: float(window["l"]))
    starts = [float(window["l"]) for window in ordered]
    ends = [float(window["h"]) for window in ordered]
    key = first_key
    for win in ordered:
        check()
        win_id = win.get("i")
        if win_id not in by_window:
            continue
        overlap_lo = bisect_right(ends, float(win["start"]))
        overlap_hi = bisect_left(starts, float(win["end"]))
        for other in ordered[overlap_lo:overlap_hi]:
            check()
            if other.get("i") == win_id:
                continue
            start = max(float(win["start"]), float(other["l"]))
            end = min(float(win["end"]), float(other["h"]))
            if end - start < 2.0:
                continue
            first_cs = round(start * 100)
            last_cs = round(end * 100)
            grid = (np.arange(first_cs, last_cs) + 0.5) / 100
            primary = _atgrid(win.get("ts", []), grid)
            neighbor = _atgrid(other.get("ts", []), grid)
            valid = (primary == 0) & (neighbor > 0)
            indices = np.flatnonzero(valid)
            if not len(indices):
                continue
            channels = neighbor[indices]
            cuts = np.flatnonzero((np.diff(indices) > 1) | (np.diff(channels) != 0)) + 1
            runs = np.split(indices, cuts)

            for run in runs:
                check()
                run_first, run_last = int(run[0]), int(run[-1])
                lo = first_cs + run_first + 8
                hi = first_cs + run_last + 1 - 8
                if hi - lo < 200:
                    continue
                selected = [
                    word
                    for word in by_window[win_id]
                    if lo <= (float(word["start"]) + float(word["end"])) * 50 < hi
                ]
                if not selected:
                    continue
                if len({word.get("part_id") for word in selected}) > 1:
                    continue
                requests[key] = [(lo, hi)]
                gaps[key] = {
                    "neighbor_window": other.get("i"),
                    "start": lo,
                    "end": hi,
                    "words": selected,
                }
                key += 1
    return requests, gaps


def _gap_match(vector, cores, check):
    import numpy as np

    scores = {}
    for label, (_, _, center) in cores.items():
        check()
        scores[label] = float(np.dot(vector, center))
    return _confident_match(scores)


def _recover_gaps(gaps, vectors, cores, check):
    from .profiles import _split_intervals, _unit

    suggestions = defaultdict(list)
    for token, gap in gaps.items():
        check()
        rows = vectors.get(token, [])
        pieces = _split_intervals([(int(gap["start"]), int(gap["end"]))], len(rows))
        for vector, intervals in zip(rows, pieces):
            check()
            if (
                not intervals
                or sum(max(0.0, end - start) for start, end in intervals) < 2
            ):
                continue
            unit = _unit(vector)
            if unit.size != 256:
                continue
            decision = _gap_match(unit, cores, check)
            if decision is None:
                continue
            target, similarity, margin = decision
            start, end = intervals[0][0], intervals[-1][1]
            for word in gap["words"]:
                check()
                midpoint = (float(word["start"]) + float(word["end"])) / 2
                if start <= midpoint < end:
                    suggestions[word["word_id"]].append(
                        (
                            word,
                            target,
                            similarity,
                            margin,
                            start,
                            end,
                            gap["neighbor_window"],
                        )
                    )

    recovered = 0
    for proposals in suggestions.values():
        check()
        targets = {proposal[1] for proposal in proposals}
        if len(targets) != 1:
            continue
        word, target, similarity, margin, start, end, neighbor_window = max(
            proposals, key=lambda proposal: (proposal[2], proposal[3])
        )
        if word.get("speaker") is not None or word.get("reason") != "no_activity":
            continue
        refinement = {
            "action": "acoustic_recovery",
            "from": None,
            "to": target,
            "start": start,
            "end": end,
            "similarity": float(similarity),
            "margin": float(margin),
            "neighbor_window": neighbor_window,
        }
        if word.get("refinement") is not None:
            refinement["previous"] = word["refinement"]
        word["speaker"] = target
        word["reason"] = "voice_acoustic_recovery"
        word["refinement"] = refinement
        recovered += 1
    return recovered


def review_acoustics(words, spans, vectorize, *, check, windows=None):
    """Transfer clearly mismatched chain samples using robust acoustic cores."""
    from .profiles import _split_intervals, _unit

    stats = {
        "acoustic_samples": 0,
        "acoustic_profiles": 0,
        "acoustic_transfers": 0,
    }
    if windows is not None:
        stats.update(acoustic_gap_intervals=0, acoustic_recoveries=0)
    votes = defaultdict(Counter)
    for word in words:
        check()
        if word.get("chain") is not None and word.get("speaker") is not None:
            votes[word["chain"]][word["speaker"]] += 1
    primary = {chain: counts.most_common(1)[0][0] for chain, counts in votes.items()}
    if len(set(primary.values())) < 2:
        return stats

    requests, span_for_key = {}, {}
    key = 1
    for chain in sorted(primary):
        check()
        for a, b in spans.get(chain, []):
            a, b = int(a), int(b)
            if b - a < 200:
                continue
            requests[key] = [(a, b)]
            span_for_key[key] = (chain, a, b, primary[chain])
            key += 1
    gap_requests, gaps = ({}, {})
    if windows is not None:
        gap_requests, gaps = _gap_requests(words, windows, key, check)
        stats["acoustic_gap_intervals"] = len(gap_requests)
        requests.update(gap_requests)
    if not requests:
        return stats

    check()
    vectors = vectorize(requests)
    check()
    if vectors is None:
        vectors = {}
    if not isinstance(vectors, dict):
        raise TypeError("voice vector callback must return a mapping")

    words_by_chain, mids = _prepare_words(words, check)
    words_for_span = {}
    for token, (chain, a, b, _) in span_for_key.items():
        check()
        rows = words_by_chain.get(chain, [])
        points = mids.get(chain, [])
        covered = rows[bisect_left(points, a) : bisect_left(points, b)]
        protected = len({word.get("speaker") for word in covered}) > 1 or any(
            word.get("reason") == "voice_profile_transfer" for word in covered
        )
        words_for_span[token] = [] if protected else covered

    samples = []
    for token, (chain, a, b, label) in span_for_key.items():
        check()
        rows = vectors.get(token, [])
        pieces = _split_intervals(requests[token], len(rows))
        for vector, intervals in zip(rows, pieces):
            check()
            if (
                not intervals
                or sum(max(0.0, end - start) for start, end in intervals) < 2
            ):
                continue
            unit = _unit(vector)
            if unit.size == 256:
                samples.append(
                    {
                        "chain": chain,
                        "label": label,
                        "span_cs": (a, b),
                        "start": intervals[0][0],
                        "end": intervals[-1][1],
                        "vec": unit,
                        "editable_words": [
                            word
                            for word in words_for_span[token]
                            if word.get("speaker") == label
                            and intervals[0][0]
                            <= (float(word["start"]) + float(word["end"])) / 2
                            < intervals[-1][1]
                        ],
                    }
                )
    stats["acoustic_samples"] = len(samples)
    if not samples:
        return stats

    cores = _cores(samples, check)
    stats["acoustic_profiles"] = len(cores)
    if len(cores) < 2:
        return stats

    if gaps:
        stats["acoustic_recoveries"] = _recover_gaps(gaps, vectors, cores, check)

    # Protected spans still contribute samples and profiles; they only block edits.
    for sample_index, sample in enumerate(samples):
        check()
        if sample["label"] not in cores or not sample["editable_words"]:
            continue
        decision = _match(sample, sample_index, cores)
        if decision is not None:
            stats["acoustic_transfers"] += _apply_transfer(sample, decision, check)
    return stats
