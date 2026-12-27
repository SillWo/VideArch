import numpy as np
import pytest

from video_transcribe.diarization.profiles import (
    _centers_for,
    _split_intervals,
    build_review,
    match_voice,
)


def vector(axis):
    result = np.zeros(256)
    result[axis] = 1
    return result.tolist()


def make_case(*, acoustic=True, windows_disagree=True):
    words = []
    spans = {
        1: [[0, 200], [200, 400], [400, 600], [600, 800]],
        2: [[1000, 1200], [1200, 1400], [1400, 1600]],
    }
    vectors = {
        1: [vector(0), vector(0), vector(1 if acoustic else 0), vector(0)],
        2: [vector(1), vector(1), vector(1)],
    }
    for chain, label, ranges in (
        (1, "speaker_1", [(0, 2), (2, 4), (4, 6), (6, 8)]),
        (2, "speaker_2", [(10, 12), (12, 14), (14, 16)]),
    ):
        for index, (start, end) in enumerate(ranges):
            words.append(
                {
                    "word_id": f"{chain}-{index}",
                    "start": 5.8 if chain == 1 and index == 3 else start + 0.1,
                    "end": 6.2 if chain == 1 and index == 3 else min(end, start + 0.6),
                    "speaker": label,
                    "chain": chain,
                }
            )
    windows = [
        {"i": 0, "l": 0, "h": 10, "ts": [{"start": 0, "end": 10, "speaker": 1}]},
        {
            "i": 1,
            "l": 4,
            "h": 14,
            "ts": [{"start": 4, "end": 14, "speaker": 2 if windows_disagree else 1}],
        },
    ]
    mappings = [
        {1: 1},
        {2 if windows_disagree else 1: 2 if windows_disagree else 1},
    ]
    return words, windows, mappings, spans, vectors


def run(case, *, check=lambda: None, hints=()):
    words, windows, mappings, spans, vectors = case
    return build_review(words, windows, mappings, spans, vectors, hints, check=check)


def test_split_intervals_matches_array_split_across_disjoint_spans():
    assert _split_intervals([[0, 200], [1000, 1400]], 3) == [
        [[0, 2]],
        [[10, 12]],
        [[12, 14]],
    ]


def test_acoustic_flag_is_extended_by_adjacent_window_conflict():
    _, _, flags = run(make_case())
    assert len(flags) == 1
    assert flags[0]["source"] == 1
    assert flags[0]["alt"] == 2
    assert flags[0]["neighbor"] is True
    assert flags[0]["start"] == 4
    assert flags[0]["end"] > 6
    assert "1-2" in flags[0]["word_ids"]


def test_window_disagreement_alone_does_not_create_flag():
    _, _, flags = run(make_case(acoustic=False))
    assert flags == []


def test_profile_hint_suppresses_neighbor_extension():
    _, _, flags = run(make_case(), hints={(1, 2)})
    assert len(flags) == 1
    assert flags[0]["neighbor"] is False


def make_bank():
    bank = {"samples": [], "sums": {}}
    for group, axis, starts in ((1, 0, (0, 2, 4)), (2, 1, (10, 12, 14))):
        total = np.zeros(256)
        for start in starts:
            row = np.asarray(vector(axis))
            bank["samples"].append(
                {
                    "group": group,
                    "vec": row,
                    "intervals": [[start, start + 2]],
                }
            )
            total += row
        bank["sums"][group] = [total, len(starts)]
    return bank


def test_match_voice_threshold_and_leave_window_out():
    bank = make_bank()
    assert match_voice(bank, 100, 101, 1.49, [vector(0)]) is None
    assert match_voice(bank, 100, 101, 2, [vector(0)]) == 1
    assert match_voice(bank, 0, 4, 2, [vector(0)]) is None


def test_short_leave_out_profile_without_two_remaining_samples_is_unavailable():
    bank = make_bank()
    assert 1 not in _centers_for(bank, [(0, 4)])
    assert match_voice(bank, 0, 4, 2, [vector(0)]) is None


def test_overlapping_samples_use_full_interval_exclusion_path():
    bank = make_bank()
    bank["non_overlapping"] = False
    bank["samples"][1]["intervals"] = [[2, 4]]
    centers = _centers_for(bank, [(1, 3)])
    assert set(centers) == {2}


def test_match_voice_rejects_ambiguous_evidence():
    mixed = (np.asarray(vector(0)) + np.asarray(vector(1))).tolist()
    assert match_voice(make_bank(), 100, 101, 2, [mixed]) is None


def test_empty_and_cancelled_inputs():
    bank, mapping, flags = run(([], [], [], {}, {}))
    assert bank["samples"] == []
    assert mapping == {}
    assert flags == []

    def cancel():
        raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError):
        run(make_case(), check=cancel)
