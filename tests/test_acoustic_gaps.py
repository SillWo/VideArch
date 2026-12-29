from copy import deepcopy

import numpy as np
import pytest

from video_transcribe.diarization.acoustic import review_acoustics


def _v(index):
    value = np.zeros(256)
    value[index] = 1
    return value


def _word(word_id, start, end, speaker, chain=None, reason="direct_coverage", **extra):
    return {
        "word_id": word_id,
        "start": start,
        "end": end,
        "speaker": speaker,
        "chain": chain,
        "reason": reason,
        **extra,
    }


def _profiles(*, include_third=False):
    spans = {
        1: [(0, 200), (200, 400), (400, 600)],
        2: [(1000, 1200), (1200, 1400), (1400, 1600)],
    }
    words = [
        _word(f"p{chain}-{index}", start / 100, end / 100, f"speaker_{chain}", chain)
        for chain, intervals in spans.items()
        for index, (start, end) in enumerate(intervals)
    ]
    if include_third:
        spans[3] = [(1800, 2000), (2000, 2200), (2200, 2400)]
        words.extend(
            _word(f"p3-{index}", start / 100, end / 100, "speaker_3", 3)
            for index, (start, end) in enumerate(spans[3])
        )
    return spans, words


def _windows(channel=20):
    return [
        {
            "i": 0,
            "l": 0,
            "h": 8,
            "start": 0,
            "end": 6,
            "ts": [
                {"start": 0, "end": 2, "speaker": 10},
                {"start": 6, "end": 8, "speaker": 10},
            ],
        },
        {
            "i": 1,
            "l": 2,
            "h": 10,
            "start": 6,
            "end": 10,
            "ts": [{"start": 2, "end": 6, "speaker": channel}],
        },
    ]


def _run(words=None, *, windows=None, gap_vectors=None, include_third=False):
    spans, profile_words = _profiles(include_third=include_third)
    words = [*profile_words, *([] if words is None else words)]
    gap_vectors = gap_vectors or [_v(1)]
    calls = []

    profile_vectors = {
        (a, b): [_v(chain - 1)]
        for chain, intervals in spans.items()
        for a, b in intervals
    }

    def vectorize(requested):
        calls.append(deepcopy(requested))
        response = {}
        gap_index = 0
        for token, interval_list in reversed(list(requested.items())):
            interval = tuple(interval_list[0])
            if interval in profile_vectors:
                response[token] = profile_vectors[interval]
            else:
                response[token] = [gap_vectors[min(gap_index, len(gap_vectors) - 1)]]
                gap_index += 1
        return response

    stats = review_acoustics(
        words, spans, vectorize, check=lambda: None, windows=windows
    )
    return words, spans, calls, stats


def test_gap_recovers_by_voice_profile_and_preserves_word_evidence():
    target = _word(
        "gap",
        3.9,
        4.1,
        None,
        reason="no_activity",
        window=0,
        local_reason="no_activity",
        local_scores={"raw": 0.4},
    )
    words, _spans, calls, stats = _run([target], windows=_windows())
    recovered = words[-1]

    assert recovered["speaker"] == "speaker_2"
    assert recovered["reason"] == "voice_acoustic_recovery"
    assert recovered["refinement"]["action"] == "acoustic_recovery"
    assert recovered["refinement"]["from"] is None
    assert recovered["refinement"]["to"] == "speaker_2"
    assert recovered["refinement"]["neighbor_window"] == 1
    assert recovered["refinement"]["start"] == pytest.approx(2.08)
    assert recovered["refinement"]["end"] == pytest.approx(5.92)
    assert recovered["chain"] is None
    assert recovered["local_reason"] == "no_activity"
    assert recovered["local_scores"] == {"raw": 0.4}
    assert len(calls) == 1
    assert len(calls[0]) == 7
    assert stats["acoustic_samples"] == 6
    assert stats["acoustic_profiles"] == 2
    assert stats["acoustic_gap_intervals"] == 1
    assert stats["acoustic_recoveries"] == 1


def test_gap_does_not_recover_without_two_cores_or_when_match_is_weak():
    gap = _word("gap", 3.9, 4.1, None, reason="no_activity", window=0)
    e2 = _v(1)
    spans, profile_words = _profiles()
    weak = 0.57 * e2 + np.sqrt(1 - 0.57**2) * _v(2)
    words, _, _, stats = _run([gap], windows=_windows(), gap_vectors=[weak])
    assert words[-1]["speaker"] is None
    assert stats["acoustic_recoveries"] == 0

    # Keep only two samples in each profile: neither voice has a core.
    short_spans = {1: spans[1][:2], 2: spans[2][:2]}
    short_profile_vectors = {
        (a, b): [_v(0 if chain == 1 else 1)]
        for chain, intervals in short_spans.items()
        for a, b in intervals
    }

    def vectorize_short(requested):
        return {
            token: short_profile_vectors.get(tuple(intervals[0]), [e2])
            for token, intervals in requested.items()
        }

    no_cores = review_acoustics(
        [*profile_words[:2], *profile_words[3:5], gap],
        short_spans,
        vectorize_short,
        check=lambda: None,
        windows=_windows(),
    )
    assert no_cores["acoustic_profiles"] == 0
    assert no_cores["acoustic_recoveries"] == 0


def test_ambiguous_gap_voice_and_competing_neighbors_are_left_unknown():
    e2, e3 = _v(1), _v(2)
    ambiguous = 0.75 * e2 + 0.66 * e3 + 0.03535534 * _v(3)
    gap = _word("gap", 3.9, 4.1, None, reason="no_activity", window=0)
    words, _, _, stats = _run(
        [gap], windows=_windows(), gap_vectors=[ambiguous], include_third=True
    )
    assert words[-1]["speaker"] is None
    assert stats["acoustic_recoveries"] == 0

    overlap = _windows()
    overlap[1]["ts"].append({"start": 2, "end": 6, "speaker": 30})
    words, _, _, stats = _run([gap], windows=overlap, gap_vectors=[e2])
    assert words[-1]["speaker"] is None
    assert stats["acoustic_gap_intervals"] == 0
    assert stats["acoustic_recoveries"] == 0

    competing = _windows(channel=20)
    competing.append(
        {
            "i": 2,
            "l": 2,
            "h": 12,
            "start": 8,
            "end": 12,
            "ts": [{"start": 2, "end": 6, "speaker": 30}],
        }
    )
    words, _, _, stats = _run(
        [gap], windows=competing, gap_vectors=[e2, e3], include_third=True
    )
    assert words[-1]["speaker"] is None
    assert stats["acoustic_recoveries"] == 0


@pytest.mark.parametrize("windows", [None, []])
def test_gap_needs_neighbor_window(windows):
    gap = _word("gap", 3.9, 4.1, None, reason="no_activity", window=0)
    words, _, _, stats = _run([gap], windows=windows)
    assert words[-1]["speaker"] is None
    assert stats.get("acoustic_gap_intervals", 0) == 0
    assert stats.get("acoustic_recoveries", 0) == 0


def test_short_gap_and_assigned_or_ambiguous_words_are_not_recovered():
    gap = _word("gap", 3.9, 4.1, None, reason="no_activity", window=0)
    assigned = _word(
        "assigned", 3.9, 4.1, "speaker_1", reason="direct_coverage", window=0
    )
    ambiguous = _word("ambiguous", 3.9, 4.1, None, reason="ambiguous", window=0)
    short = _windows()
    short[0]["end"] = 3.8  # shared span is 1.8 s after 80 ms edge cuts
    words, _, _, stats = _run([gap, assigned, ambiguous], windows=short)
    assert words[-3]["speaker"] is None
    assert words[-2]["speaker"] == "speaker_1"
    assert words[-1]["speaker"] is None
    assert stats["acoustic_gap_intervals"] == 0
    assert stats["acoustic_recoveries"] == 0


def test_long_gap_is_split_by_neighbor_channel_and_word_midpoint():
    spans, profile_words = _profiles()
    windows = [
        {"i": 0, "l": 0, "h": 14, "start": 0, "end": 14, "ts": []},
        {
            "i": 1,
            "l": 2,
            "h": 16,
            "start": 14,
            "end": 16,
            "ts": [
                {"start": 2, "end": 8, "speaker": 20},
                {"start": 8, "end": 14, "speaker": 30},
            ],
        },
    ]
    words = [
        _word("first", 3.9, 4.1, None, reason="no_activity", window=0),
        _word("second", 9.9, 10.1, None, reason="no_activity", window=0),
        _word("at-window-end", 13.9, 14.1, None, reason="no_activity", window=0),
    ]
    calls = []

    def vectorize(requested):
        calls.append(deepcopy(requested))
        result = {}
        for token, intervals in requested.items():
            interval = tuple(intervals[0])
            if interval in {(a, b) for rows in spans.values() for a, b in rows}:
                chain = 1 if interval[0] < 1000 else 2
                result[token] = [_v(chain - 1)]
            else:
                result[token] = [_v(1 if interval[0] < 800 else 0)]
        return result

    stats = review_acoustics(
        [*profile_words, *words], spans, vectorize, check=lambda: None, windows=windows
    )
    assert words[0]["speaker"] == "speaker_2"
    assert words[1]["speaker"] == "speaker_1"
    assert words[2]["speaker"] is None  # right edge of responsibility is excluded
    assert stats["acoustic_gap_intervals"] == 2
    assert stats["acoustic_recoveries"] == 2


def test_one_long_channel_run_splits_at_midpoint_and_keeps_part_ids():
    spans, profile_words = _profiles()
    windows = [
        {"i": 0, "l": 0, "h": 14, "start": 0, "end": 14, "ts": []},
        {
            "i": 1,
            "l": 2,
            "h": 16,
            "start": 14,
            "end": 16,
            "ts": [{"start": 2, "end": 14, "speaker": 20}],
        },
    ]
    words = [
        _word("first", 3.9, 4.1, None, reason="no_activity", window=0, part_id="a"),
        _word("boundary", 7.9, 8.1, None, reason="no_activity", window=0, part_id="a"),
        _word(
            "gap-end", 13.82, 14.02, None, reason="no_activity", window=0, part_id="a"
        ),
        _word(
            "assigned",
            5.9,
            6.1,
            "speaker_1",
            reason="direct_coverage",
            window=0,
            part_id="a",
        ),
    ]
    profile_intervals = {interval for rows in spans.values() for interval in rows}

    def vectorize(requested):
        result = {}
        for token, intervals in requested.items():
            interval = tuple(intervals[0])
            if interval in profile_intervals:
                result[token] = [_v(0 if interval[0] < 1000 else 1)]
            else:
                result[token] = [_v(1), _v(0)]
        return result

    stats = review_acoustics(
        [*profile_words, *words], spans, vectorize, check=lambda: None, windows=windows
    )
    assert words[0]["speaker"] == "speaker_2"
    assert words[1]["speaker"] == "speaker_1"  # midpoint at split belongs to right part
    assert words[2]["speaker"] is None  # right edge of the trimmed gap is excluded
    assert words[3]["speaker"] == "speaker_1"
    assert [word["part_id"] for word in words] == ["a", "a", "a", "a"]
    assert stats["acoustic_gap_intervals"] == 1
    assert stats["acoustic_recoveries"] == 2


def test_different_part_ids_protect_the_whole_neighbor_run():
    spans, profile_words = _profiles()
    windows = [
        {"i": 0, "l": 0, "h": 14, "start": 0, "end": 14, "ts": []},
        {
            "i": 1,
            "l": 2,
            "h": 16,
            "start": 14,
            "end": 16,
            "ts": [{"start": 2, "end": 14, "speaker": 20}],
        },
    ]
    words = [
        _word("short-a", 3.9, 4.1, None, reason="no_activity", window=0, part_id="a"),
        _word("short-b", 4.1, 4.3, None, reason="no_activity", window=0, part_id="a"),
        _word("long-a", 8.0, 8.2, None, reason="no_activity", window=0, part_id="b"),
        _word("long-b", 10.0, 10.2, None, reason="no_activity", window=0, part_id="b"),
    ]
    profile_intervals = {interval for rows in spans.values() for interval in rows}

    def vectorize(requested):
        return {
            token: [
                _v(
                    0
                    if tuple(intervals[0]) in profile_intervals
                    and intervals[0][0] < 1000
                    else 1
                )
            ]
            for token, intervals in requested.items()
        }

    stats = review_acoustics(
        [*profile_words, *words], spans, vectorize, check=lambda: None, windows=windows
    )
    assert stats["acoustic_gap_intervals"] == 0
    assert [word["speaker"] for word in words] == [None, None, None, None]
    assert [word["part_id"] for word in words] == ["a", "a", "b", "b"]
    assert stats["acoustic_recoveries"] == 0
