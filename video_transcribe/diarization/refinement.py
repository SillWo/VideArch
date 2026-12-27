"""Conservative within-meeting corrections from Nemotron and voice profiles."""

from __future__ import annotations

from collections import Counter, defaultdict


def _speaker_id(value):
    if not isinstance(value, str) or not value.startswith("speaker_"):
        return None
    try:
        number = int(value[8:])
    except ValueError:
        return None
    return number if number > 0 else None


def _active_channels(window, midpoint):
    return {
        item["speaker"]
        for item in window.get("ts", [])
        if isinstance(item, dict)
        and "speaker" in item
        and float(item.get("start", 0)) <= midpoint < float(item.get("end", 0))
    }


def _pair_hints(hints, mapping):
    pairs = sorted(
        {
            tuple(sorted((int(a), int(b))))
            for a, b in hints
            if isinstance(a, int)
            and not isinstance(a, bool)
            and isinstance(b, int)
            and not isinstance(b, bool)
            and a != b
        }
    )
    direct = [
        pair
        for pair in pairs
        if mapping.get(pair[0]) is not None
        and mapping.get(pair[0]) == mapping.get(pair[1])
    ]
    degree = Counter(value for pair in direct for value in pair)
    return [pair for pair in direct if degree[pair[0]] == degree[pair[1]] == 1]


def _rerun_vectors(flags, rerun, vectorize, cancelled):
    """Run each local duration once and batch all requested voice embeddings."""
    from .windows import link_windows

    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("speaker refinement cancelled")

    rows = []
    requests = {}
    vector_tokens = {}
    for flag_index, flag in enumerate(flags):
        word_ids = flag.get("word_ids") or []
        if not word_ids:
            continue
        start, end = round(float(flag["start"]), 2), round(float(flag["end"]), 2)
        if end <= start:
            continue
        center = round((start + end) / 2, 2)
        for duration in (30, 16):
            check()
            window = rerun(center, duration)
            if not isinstance(window, dict) or not isinstance(window.get("ts"), list):
                raise TypeError("local diarization rerun returned an invalid window")
            mappings, _, spans = link_windows([window], cancelled=cancelled)
            rows.append((flag_index, duration, window, mappings[0], spans))
            for chain, intervals in spans.items():
                token = len(requests) + 1
                requests[token] = intervals
                vector_tokens[flag_index, duration, chain] = token

    vectors = vectorize(requests) if requests else {}
    if vectors is None:
        vectors = {}
    if not isinstance(vectors, dict):
        raise TypeError("voice vector callback must return a mapping")

    by_pass = {
        (flag_index, duration): (window, channel_to_chain, spans)
        for flag_index, duration, window, channel_to_chain, spans in rows
    }
    return by_pass, vectors, vector_tokens


def refine_words(
    words, flags, bank, mapping, hints, rerun, vectorize, *, cancelled=None
):
    """Apply B's two-pass transfer and direct-profile merge rules to word labels."""
    from .profiles import match_voice

    def check():
        if cancelled is not None and cancelled():
            raise InterruptedError("speaker refinement cancelled")

    check()
    checks = Counter()
    by_pass, vectors, vector_tokens = _rerun_vectors(flags, rerun, vectorize, cancelled)
    checks["windows"] = len(by_pass)

    voice_matches = {}
    for pass_key, (window, channel_to_chain, spans) in by_pass.items():
        check()
        matches = {}
        for channel, chain in channel_to_chain.items():
            intervals = spans.get(chain, [])
            seconds = sum(max(0, b - a) for a, b in intervals) / 100.0
            token = vector_tokens.get((*pass_key, chain))
            matches[channel] = match_voice(
                bank,
                float(window["l"]),
                float(window["h"]),
                seconds,
                vectors.get(token, []) if token is not None else [],
            )
        voice_matches[pass_key] = matches

    words_by_id = {word["word_id"]: word for word in words}
    supports = defaultdict(lambda: {30: False, 16: False})
    candidates_by_word = defaultdict(list)
    for flag_index, flag in enumerate(flags):
        group = flag.get("group")
        source, alt = flag.get("source"), flag.get("alt")
        for word_id in flag.get("word_ids") or []:
            candidates_by_word[word_id].append((flag_index, flag))
            word = words_by_id.get(word_id)
            if word is None or word.get("start") is None or word.get("end") is None:
                continue
            original = _speaker_id(word.get("speaker"))
            if (
                not isinstance(source, int)
                or source != original
                or not isinstance(alt, int)
            ):
                continue
            if (
                mapping.get(alt) != group
                or mapping.get(source) is None
                or mapping.get(source) == group
            ):
                continue
            midpoint = (float(word["start"]) + float(word["end"])) / 2.0
            for duration in (30, 16):
                item = by_pass.get((flag_index, duration))
                if item is None:
                    continue
                window, _, _ = item
                active = _active_channels(window, midpoint)
                if len(active) != 1:
                    continue
                channel = next(iter(active))
                voice_group = voice_matches.get((flag_index, duration), {}).get(channel)
                if voice_group == group:
                    supports[word_id, flag_index][duration] = True

    counts = Counter(
        number
        for word in words
        if (number := _speaker_id(word.get("speaker"))) is not None
    )
    pairs = _pair_hints(hints, mapping)
    merges = {}
    for a, b in pairs:
        if counts[a] > counts[b]:
            keep, move = a, b
        elif counts[b] > counts[a]:
            keep, move = b, a
        else:
            keep, move = min(a, b), max(a, b)
        merges[move] = keep

    for word in words:
        check()
        word_id = word["word_id"]
        original = _speaker_id(word.get("speaker"))
        related = candidates_by_word.get(word_id, [])
        alts = {
            flag.get("alt") for _, flag in related if isinstance(flag.get("alt"), int)
        }
        source_flags = [
            (index, flag) for index, flag in related if flag.get("source") == original
        ]
        support30 = any(supports[word_id, index][30] for index, _ in source_flags)
        support16 = any(supports[word_id, index][16] for index, _ in source_flags)
        target = next(iter(alts)) if len(alts) == 1 else None
        can_transfer = (
            original is not None
            and target is not None
            and bool(source_flags)
            and support30
            and support16
            and mapping.get(target) is not None
        )
        if len(alts) > 1:
            checks["ambiguous_word_candidates"] += 1
        final = target if can_transfer else original
        withheld = bool(original in merges and source_flags and not can_transfer)
        if can_transfer:
            checks["local_transfers"] += 1
        elif source_flags:
            checks["unconfirmed_local_words"] += 1
        if isinstance(final, int) and not withheld:
            final = merges.get(final, final)
        if final != original:
            word["refinement"] = {
                "action": "local_transfer" if can_transfer else "profile_merge",
                "from": f"speaker_{original}",
                "to": f"speaker_{final}",
            }
            word["speaker"] = f"speaker_{final}"
        if can_transfer:
            word["reason"] = "voice_profile_transfer"
        elif final != original:
            word["reason"] = "voice_profile_merge"
    checks["merged_words"] = sum(
        1
        for word in words
        if isinstance(word.get("refinement"), dict)
        and word["refinement"].get("action") == "profile_merge"
    )
    checks["merge_pairs"] = len(merges)
    return merges, dict(checks)
