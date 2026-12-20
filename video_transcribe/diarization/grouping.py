"""Deterministic, conservative clustering of diarization chains."""


def group_chains(first, seconds, vectors, conflicts, *, cancelled=None):
    """Return stable speaker labels and JSON-safe diagnostics for chains."""
    import numpy as np

    def check_cancel():
        if cancelled is not None and cancelled():
            raise InterruptedError("voice grouping cancelled")

    keys = sorted(first)
    conflict = {frozenset(pair) for pair in conflicts}
    normalized = {}
    for key in keys:
        values = []
        for value in vectors.get(key, ()):
            vector = np.asarray(value, dtype=np.float64).reshape(-1)
            norm = np.linalg.norm(vector)
            if not np.isfinite(vector).all() or not np.isfinite(norm) or norm == 0:
                raise ValueError(f"invalid vector for chain {key}")
            values.append(vector / norm)
        normalized[key] = values

    def profile(chain):
        rows = normalized[chain]
        if not rows:
            return None
        matrix = np.stack(rows)
        similarities = matrix @ matrix.T
        medians = np.median(similarities, axis=1)
        medoid = matrix[int(np.argmax(medians))]
        selected = matrix[(matrix @ medoid) >= 0.32]
        center = selected.mean(axis=0)
        return center / np.linalg.norm(center)

    centers = {key: profile(key) for key in keys}
    pair_similarity = {}

    def chain_similarity(left, right):
        pair = (min(left, right), max(left, right))
        if pair not in pair_similarity:
            pair_similarity[pair] = float(np.dot(centers[left], centers[right]))
        return pair_similarity[pair]

    def contains_conflict(left, right):
        return any(frozenset((a, b)) in conflict for a in left for b in right)

    def group_similarity(left, right):
        count = len(left) * len(right)
        return sum(chain_similarity(a, b) for a in left for b in right) / count

    groups = [(key,) for key in keys]
    eligible = {
        key
        for key in keys
        if float(seconds.get(key, 0) or 0) >= 2 and centers[key] is not None
    }
    while True:
        check_cancel()
        best = None
        for i in range(len(groups)):
            left = groups[i]
            if not set(left) <= eligible:
                continue
            for j in range(i):
                right = groups[j]
                if not set(right) <= eligible or contains_conflict(left, right):
                    continue
                score = group_similarity(left, right)
                if score >= 0.60 and (best is None or (score, i, j) > best):
                    best = (score, i, j)
        if best is None:
            break
        _, i, j = best
        merged = tuple(sorted(groups[i] + groups[j]))
        groups = [group for index, group in enumerate(groups) if index not in (i, j)]
        groups.append(merged)

    groups.sort(key=lambda group: (min(first[key] for key in group), min(group)))
    group_ids = {
        key: group_id for group_id, group in enumerate(groups, 1) for key in group
    }
    labels = {key: (group_ids[key] if key in eligible else None) for key in keys}
    details = {}
    for key in keys:
        duration = float(seconds.get(key, 0) or 0)
        reason = (
            "short"
            if duration < 2
            else "no_vector"
            if centers[key] is None
            else "grouped"
        )
        details[key] = {
            "reason": reason,
            "seconds": duration,
            "rank": [],
            "gap": None,
            "group": group_ids[key] if key in eligible else None,
        }

    long_groups = [
        (group_ids[group[0]], group)
        for group in groups
        if all(key in eligible for key in group)
    ]
    short_keys = [key for key in keys if float(seconds.get(key, 0) or 0) < 2]
    pending = {}
    for key in short_keys:
        check_cancel()
        if centers[key] is None:
            labels[key] = None
            details[key]["reason"] = "no_vector"
            continue
        candidates = []
        for group_id, members in long_groups:
            score = group_similarity((key,), members)
            blocked = contains_conflict((key,), members)
            candidates.append({"id": group_id, "score": score, "blocked": blocked})
        candidates.sort(key=lambda item: (-item["score"], item["id"]))
        details[key]["rank"] = candidates[:2]
        if len(candidates) < 2:
            labels[key] = None
            details[key]["reason"] = "no_runner_up"
            continue
        gap = candidates[0]["score"] - candidates[1]["score"]
        details[key]["gap"] = gap
        top = candidates[0]
        if top["score"] < 0.45:
            labels[key] = None
            details[key]["reason"] = "weak"
        elif gap < 0.15:
            labels[key] = None
            details[key]["reason"] = "ambiguous"
        elif top["blocked"]:
            labels[key] = None
            details[key]["reason"] = "conflict"
        else:
            pending[key] = top["id"]

    ordered_pending = sorted(
        pending, key=lambda key: (-details[key]["rank"][0]["score"], key)
    )
    for key in ordered_pending:
        group_id = pending[key]
        attached = {member for member, label in labels.items() if label == group_id}
        if contains_conflict((key,), attached):
            labels[key] = None
            details[key]["reason"] = "conflict"
        else:
            labels[key] = group_id
            details[key].update(reason="attached", group=group_id)
    return labels, details
