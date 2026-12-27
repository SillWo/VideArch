import pytest

from video_transcribe.diarization import profiles
from video_transcribe.diarization.grouping import group_chains_with_matches
from video_transcribe.diarization.meeting import (
    _positive_overlap_conflicts,
    process_windowed,
)
from video_transcribe.diarization.refinement import _pair_hints, refine_words


def _rerun(duration, *, active=(("a", 0.0, 10.0),)):
    return {
        "i": 0,
        "l": 0.0,
        "h": float(duration),
        "start": 0.0,
        "end": float(duration),
        "ts": [
            {"start": start, "end": end, "speaker": speaker}
            for speaker, start, end in active
        ],
    }


def _word(word_id="w1", speaker="speaker_1", start=2.0, end=2.4):
    return {
        "word_id": word_id,
        "speaker": speaker,
        "start": start,
        "end": end,
        "scores": {speaker: {"duration": end - start, "fraction": 1.0}},
        "overlap": False,
        "fallback": False,
        "reason": "direct_coverage",
    }


def _flag(word_ids=("w1",), source=1, alt=2, group=2):
    return {
        "start": 1.0,
        "end": 3.0,
        "source": source,
        "alt": alt,
        "group": group,
        "word_ids": list(word_ids),
    }


def _run(words, flags, local_windows, *, hints=(), profile_match=2, mapping=None):
    def rerun(_center, duration):
        return local_windows[duration]

    def vectorize(spans):
        return {token: [[1.0, 0.0]] for token in spans}

    original = profiles.match_voice
    profiles.match_voice = lambda *_args: profile_match
    try:
        return refine_words(
            words,
            flags,
            {},
            mapping or {1: 1, 2: 2},
            set(hints),
            rerun,
            vectorize,
        )
    finally:
        profiles.match_voice = original


def test_transfer_uses_one_active_midpoint_channel_without_comparing_local_ids():
    words = [_word()]
    _run(
        words,
        [_flag()],
        {
            30: _rerun(30, active=(("old-local-id", 0, 5),)),
            16: _rerun(16, active=(("new-local-id", 0, 5),)),
        },
    )
    assert words[0]["speaker"] == "speaker_2"
    assert words[0]["refinement"] == {
        "action": "local_transfer",
        "from": "speaker_1",
        "to": "speaker_2",
    }
    assert words[0]["scores"]["speaker_1"]["duration"] == pytest.approx(0.4)


def test_transfer_requires_single_active_channel_at_word_midpoint():
    words = [_word()]
    _run(
        words,
        [_flag()],
        {
            30: _rerun(30, active=(("a", 0, 5), ("b", 1, 4))),
            16: _rerun(16, active=(("c", 0, 5),)),
        },
    )
    assert words[0]["speaker"] == "speaker_1"
    assert "refinement" not in words[0]


def test_uncertain_profile_match_leaves_original_assignment():
    words = [_word()]
    _run(
        words,
        [_flag()],
        {30: _rerun(30), 16: _rerun(16)},
        profile_match=None,
    )
    assert words[0]["speaker"] == "speaker_1"
    assert "refinement" not in words[0]


def test_ambiguous_alternatives_do_not_transfer():
    words = [_word()]
    _run(
        words,
        [_flag(alt=2), _flag(alt=3)],
        {
            30: _rerun(30),
            16: _rerun(16),
        },
    )
    assert words[0]["speaker"] == "speaker_1"
    assert "refinement" not in words[0]


def test_direct_merge_protects_only_unconfirmed_flagged_words():
    words = [
        _word("keep-1", "speaker_1"),
        _word("keep-2", "speaker_1"),
        _word("keep-3", "speaker_1"),
        _word("merge", "speaker_2"),
        _word("flag", "speaker_2"),
    ]
    flags = [_flag(("flag",), source=2, alt=3, group=2)]
    merges, stats = _run(
        words,
        flags,
        {
            30: _rerun(30, active=(("x", 0, 5),)),
            16: _rerun(16, active=(("y", 0, 5),)),
        },
        hints=((1, 2),),
        profile_match=None,
        mapping={1: 1, 2: 1, 3: 2},
    )
    assert merges == {2: 1}
    assert [word["speaker"] for word in words] == [
        "speaker_1",
        "speaker_1",
        "speaker_1",
        "speaker_1",
        "speaker_2",
    ]
    assert stats["unconfirmed_local_words"] == 1


def test_process_windowed_keeps_evidence_and_reports_final_voice(monkeypatch):
    monkeypatch.setattr(
        profiles,
        "build_review",
        lambda *_args, **_kwargs: ({}, {1: 1, 2: 2}, [_flag(("w1",))]),
    )
    monkeypatch.setattr(profiles, "match_voice", lambda *_args: 2)
    segments = [
        {
            "id": "s",
            "text": "one",
            "words": [{"word_id": "w1", "text": "one", "start": 1.0, "end": 1.4}],
        }
    ]
    windows = [
        {
            "i": 0,
            "l": 0.0,
            "h": 5.0,
            "start": 0.0,
            "end": 5.0,
            "ts": [{"start": 0.0, "end": 5.0, "speaker": 9}],
        }
    ]
    result = process_windowed(
        segments,
        windows,
        vectorize=lambda spans: {key: [[1.0] * 256] for key in spans},
        rerun=lambda _center, duration: _rerun(duration),
    )
    decision = result["decisions"][0]
    turn_word = result["segments"][0]["words"][0]
    assert decision["speaker"] == "speaker_2"
    assert decision["scores"]["speaker_1"]["duration"] == pytest.approx(0.4)
    assert decision["scores"]["speaker_1"]["fraction"] == 1.0
    assert decision["candidates"] == ["speaker_1", "speaker_2"]
    assert decision["refinement"]["from"] == "speaker_1"
    assert turn_word["attribution"]["speaker"] == "speaker_2"
    assert turn_word["candidates"] == ["speaker_1", "speaker_2"]
    assert turn_word["refinement"]["to"] == "speaker_2"
    assert result["diagnostics"]["speaker_count"] == 1
    assert result["speaker_channels"] == {"speaker_2": [1]}


def test_positive_overlap_blocks_profile_hint_but_touching_allows_it():
    windows = [
        {
            "l": 0.0,
            "h": 2.0,
            "start": 0.0,
            "end": 2.0,
            "ts": [
                {"start": 0.0, "end": 1.0, "speaker": 10},
                {"start": 1.0, "end": 2.0, "speaker": 20},
            ],
        }
    ]
    mappings = [{10: 1, 20: 2}]
    conflicts = {(1, 2)}
    first, seconds = {1: 0.0, 2: 1.0}, {1: 5.0, 2: 5.0}
    vectors = {1: [[1.0, 0.0]], 2: [[1.0, 0.0]]}
    touching = _positive_overlap_conflicts(windows, mappings)
    assert touching == set()
    labels, _, hints = group_chains_with_matches(
        first, seconds, vectors, conflicts, touching
    )
    assert labels[1] != labels[2]
    assert hints == {(min(labels[1], labels[2]), max(labels[1], labels[2]))}

    windows[0]["ts"][1]["start"] = 0.99
    overlapping = _positive_overlap_conflicts(windows, mappings)
    assert overlapping == {(1, 2)}
    _, _, blocked_hints = group_chains_with_matches(
        first, seconds, vectors, conflicts, overlapping
    )
    assert blocked_hints == set()


def test_ambiguous_direct_merge_hints_are_rejected():
    assert _pair_hints({(1, 2), (2, 3)}, {1: 8, 2: 8, 3: 8}) == []
