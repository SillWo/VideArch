import json
from copy import deepcopy

import numpy as np
import pytest

from video_transcribe.diarization import grouping, meeting, profiles
from video_transcribe.diarization.acoustic import review_acoustics


def _vector(*coordinates):
    result = np.zeros(256, dtype=np.float64)
    for index, value in coordinates:
        result[index] = value
    return result


def _fixture(chain1=None, chain2=None, *, chain3=None, protected=None):
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    spans = {
        1: [(0, 2200)] if protected else [(0, 200), (200, 400), (400, 600), (600, 800)],
        2: [(1000, 1200), (1200, 1400), (1400, 1600)],
    }
    vectors = {
        1: list(chain1 or [e2, e1, e1, e1]),
        2: list(chain2 or [e2, e2, e2]),
    }
    if chain3 is not None:
        spans[3] = [(1800, 2000), (2000, 2200), (2200, 2400)]
        vectors[3] = list(chain3)
    words = []
    for chain, intervals in spans.items():
        word_intervals = (
            [(0, 200), (200, 400), (400, 600), (600, 800)] if chain == 1 else intervals
        )
        for index, (start_cs, end_cs) in enumerate(word_intervals):
            speaker = f"speaker_{chain}"
            word = {
                "word_id": f"c{chain}-{index}",
                "chain": chain,
                "speaker": speaker,
                "start": start_cs / 100,
                "end": end_cs / 100,
                "reason": "direct_coverage",
                "scores": {speaker: {"duration": 2.0, "fraction": 1.0}},
            }
            if chain == 1 and index == 0:
                word["refinement"] = {
                    "action": "profile_merge",
                    "from": "speaker_3",
                    "to": "speaker_1",
                }
            if protected == "mixed" and chain == 1 and index == 3:
                word["speaker"] = "speaker_2"
            if protected == "profile-transfer" and chain == 1 and index == 3:
                word["reason"] = "voice_profile_transfer"
            words.append(word)

    calls = []
    source_intervals = [(0, 200), (200, 400), (400, 600), (600, 800)]
    by_interval = {
        interval: [vector]
        for chain, intervals in spans.items()
        for interval, vector in zip(
            source_intervals if chain == 1 else intervals, vectors[chain]
        )
    }
    if protected:
        by_interval[(0, 2200)] = vectors[1]

    def vectorize(requested):
        calls.append(deepcopy(requested))
        return {
            token: by_interval[tuple(intervals[0])]
            for token, intervals in requested.items()
        }

    return words, spans, vectorize, calls


def _run(chain1=None, chain2=None, *, chain3=None, protected=None):
    words, spans, vectorize, calls = _fixture(
        chain1, chain2, chain3=chain3, protected=protected
    )
    stats = review_acoustics(words, spans, vectorize, check=lambda: None)
    return words, spans, calls, stats


def test_clear_acoustic_transfer_keeps_old_evidence_and_batches_samples():
    words, spans, calls, stats = _run()

    target = words[0]
    assert target["speaker"] == "speaker_2"
    assert target["reason"] == "voice_acoustic_transfer"
    assert target["refinement"]["action"] == "acoustic_transfer"
    assert target["refinement"]["from"] == "speaker_1"
    assert target["refinement"]["to"] == "speaker_2"
    assert target["refinement"]["start"] == pytest.approx(0.0)
    assert target["refinement"]["end"] == pytest.approx(2.0)
    assert target["refinement"]["similarity"] >= 0.58
    assert target["refinement"]["margin"] >= 0.15
    assert target["refinement"]["previous"] == {
        "action": "profile_merge",
        "from": "speaker_3",
        "to": "speaker_1",
    }
    assert len(calls) == 1
    assert len(calls[0]) == 7
    assert all(len(intervals) == 1 for intervals in calls[0].values())
    assert sorted(tuple(intervals[0]) for intervals in calls[0].values()) == sorted(
        interval for rows in spans.values() for interval in rows
    )
    assert stats["acoustic_samples"] == 7
    assert stats["acoustic_profiles"] == 2
    assert stats["acoustic_transfers"] == 1


def test_transfer_requires_three_sample_cores():
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    chain1 = [e2, e1, e1, e2]
    chain2 = [e2, e2, e2]
    words, _, _, stats = _run(chain1, chain2)
    assert words[0]["speaker"] == "speaker_1"
    assert (
        "refinement" not in words[0]
        or words[0]["refinement"]["action"] != "acoustic_transfer"
    )
    assert stats["acoustic_transfers"] == 0


def test_leave_one_out_keeps_candidate_in_core_but_excludes_it_from_own_score():
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    sample_in_core = _vector((0, 0.6), (1, 0.8))
    words, _, _, stats = _run([sample_in_core, e1, e1, e1], [e2, e2, e2])
    assert words[0]["speaker"] == "speaker_2"
    assert words[0]["refinement"]["similarity"] == pytest.approx(0.8)
    assert words[0]["refinement"]["margin"] == pytest.approx(0.2)
    assert stats["acoustic_transfers"] == 1


def test_missing_alternative_core_prevents_transfer():
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    words, _, _, stats = _run([_vector((1, 1)), e1, e1, e1], [e2, e2, _vector((2, 1))])
    assert words[0]["speaker"] == "speaker_1"
    assert stats["acoustic_transfers"] == 0


def test_weak_alternative_similarity_prevents_transfer():
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    weak = _vector((1, 0.57), (2, np.sqrt(1 - 0.57**2)))
    words, _, _, stats = _run([weak, e1, e1, e1], [e2, e2, e2])
    assert words[0]["speaker"] == "speaker_1"
    assert stats["acoustic_transfers"] == 0


def test_close_second_alternative_prevents_transfer():
    e1, e2, e3 = _vector((0, 1)), _vector((1, 1)), _vector((2, 1))
    # Both alternative cores are similarly close to the disputed sample.
    mixed = _vector((1, 0.75), (2, 0.66), (3, 0.03535534))
    words, _, _, stats = _run([mixed, e1, e1, e1], [e2, e2, e2], chain3=[e3, e3, e3])
    assert words[0]["speaker"] == "speaker_1"
    assert stats["acoustic_transfers"] == 0


def test_mixed_voice_chain_span_is_protected():
    words, _, _, stats = _run(protected="mixed")
    assert words[0]["speaker"] == "speaker_1"
    assert stats["acoustic_samples"] == 7
    assert stats["acoustic_profiles"] == 2
    assert stats["acoustic_transfers"] == 0


def test_prior_profile_transfer_protects_the_whole_span():
    words, _, _, stats = _run(protected="profile-transfer")
    assert words[0]["speaker"] == "speaker_1"
    assert stats["acoustic_samples"] == 7
    assert stats["acoustic_profiles"] == 2
    assert stats["acoustic_transfers"] == 0


def test_part_bounds_unknown_word_and_short_span_filtering():
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    spans = {
        1: [(0, 2200)],
        2: [(900, 1099), (1100, 1300), (1300, 1500), (1500, 1700)],
    }

    def word(word_id, chain, speaker, start, *, reason="direct_coverage"):
        return {
            "word_id": word_id,
            "chain": chain,
            "speaker": speaker,
            "start": start,
            "end": start + 0.2,
            "reason": reason,
        }

    words = [
        word("left-edge", 1, "speaker_1", 5.4),
        word("unknown", 1, None, 7.9, reason="no_window"),
        word("right-edge", 1, "speaker_1", 10.9),
        *[
            word(f"source-{i}", 1, "speaker_1", start)
            for i, start in enumerate((1.0, 3.0, 13.0))
        ],
        *[
            word(f"alt-{i}", 2, "speaker_2", start)
            for i, start in enumerate((11.1, 13.1, 15.1))
        ],
    ]
    calls = []

    def vectorize(requested):
        calls.append(deepcopy(requested))
        vectors = {
            (0, 2200): [e1, e2, e1, e1],
            (1100, 1300): [e2],
            (1300, 1500): [e2],
            (1500, 1700): [e2],
        }
        return {
            token: vectors[tuple(intervals[0])]
            for token, intervals in requested.items()
        }

    stats = review_acoustics(words, spans, vectorize, check=lambda: None)
    decisions = {word["word_id"]: word for word in words}
    assert decisions["left-edge"]["speaker"] == "speaker_2"  # left edge included
    assert decisions["right-edge"]["speaker"] == "speaker_1"  # right edge excluded
    assert decisions["unknown"]["speaker"] is None
    assert len(calls) == 1
    assert sorted(tuple(value[0]) for value in calls[0].values()) == [
        (0, 2200),
        (1100, 1300),
        (1300, 1500),
        (1500, 1700),
    ]
    assert stats == {
        "acoustic_samples": 7,
        "acoustic_profiles": 2,
        "acoustic_transfers": 1,
    }


def test_cancellation_is_checked_before_review_work():
    words, spans, vectorize, _ = _fixture()

    def cancel():
        raise InterruptedError("stopped")

    with pytest.raises(InterruptedError, match="stopped"):
        review_acoustics(words, spans, vectorize, check=cancel)


def test_windowed_rerun_without_profile_flags_reports_acoustic_decision(monkeypatch):
    e1, e2 = _vector((0, 1)), _vector((1, 1))
    spans = {
        1: [(0, 200), (200, 400), (400, 600), (600, 800)],
        2: [(1000, 1200), (1200, 1400), (1400, 1600)],
    }
    monkeypatch.setattr(
        meeting,
        "link_windows",
        lambda *_args, **_kwargs: ([{10: 1, 20: 2}], set(), spans),
    )
    monkeypatch.setattr(
        grouping,
        "group_chains_with_matches",
        lambda *_args, **_kwargs: (
            {1: 1, 2: 2},
            {1: {"reason": "grouped"}, 2: {"reason": "grouped"}},
            set(),
        ),
    )
    monkeypatch.setattr(
        profiles, "build_review", lambda *_args, **_kwargs: ({}, {}, [])
    )
    calls = []

    def vectorize(requested):
        calls.append(deepcopy(requested))
        if len(calls) == 1:
            assert requested == spans
            return {1: [e2, e1, e1, e1], 2: [e2, e2, e2]}
        interval_vectors = {
            (0, 200): e2,
            (200, 400): e1,
            (400, 600): e1,
            (600, 800): e1,
            (1000, 1200): e2,
            (1200, 1400): e2,
            (1400, 1600): e2,
        }
        return {
            token: [interval_vectors[tuple(intervals[0])]]
            for token, intervals in requested.items()
        }

    segments = [
        {
            "id": "s",
            "text": "a b c d e f g",
            "words": [
                {"word_id": f"w{i}", "text": chr(97 + i), "start": start, "end": end}
                for i, (start, end) in enumerate(
                    [(0, 2), (2, 4), (4, 6), (6, 8), (10, 12), (12, 14), (14, 16)]
                )
            ],
        }
    ]
    windows = [
        {
            "i": 0,
            "l": 0,
            "h": 16,
            "start": 0,
            "end": 16,
            "ts": [
                {"start": 0, "end": 8, "speaker": 10},
                {"start": 10, "end": 16, "speaker": 20},
            ],
        }
    ]

    result = meeting.process_windowed(
        segments,
        windows,
        vectorize=vectorize,
        rerun=lambda *_args: pytest.fail("rerun must not run without review flags"),
    )

    assert len(calls) == 2
    assert calls[0] == spans
    assert calls[0] != calls[1]
    assert len(calls[1]) == 7
    assert all(len(intervals) == 1 for intervals in calls[1].values())
    assert result["decisions"][0]["speaker"] == "speaker_2"
    assert result["decisions"][0]["reason"] == "voice_acoustic_transfer"
    assert result["decisions"][0]["refinement"]["action"] == "acoustic_transfer"
    assert result["decisions"][0]["candidates"] == ["speaker_1", "speaker_2"]
    assert result["segments"][0]["words"][0]["attribution"]["speaker"] == "speaker_2"
    assert result["diagnostics"]["speaker_refinement"]["acoustic_transfers"] == 1
    assert result["speaker_channels"] == {"speaker_1": [1], "speaker_2": [1, 2]}
    assert "vec" not in json.dumps(result)
