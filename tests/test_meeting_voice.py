import pytest

from video_transcribe.diarization.meeting import process_windowed


def test_windowed_keeps_words_without_time_and_returns_voice_diagnostics():
    segments = [
        {
            "id": "s",
            "text": "one two",
            "words": [
                {"text": "one", "start": 0.1, "end": 0.3},
                {"text": "two", "start": None, "end": None},
            ],
        }
    ]
    windows = [
        {
            "i": 0,
            "l": 0,
            "h": 1,
            "start": 0,
            "end": 1,
            "ts": [{"start": 0, "end": 0.8, "speaker": 7}],
        }
    ]
    result = process_windowed(segments, windows, vectorize=lambda spans: {})
    assert [w["text"] for t in result["segments"] for w in t["words"]] == ["one", "two"]
    assert result["decisions"][1]["reason"] == "no_time"
    assert result["diagnostics"]["speaker_count"] == 0
    assert result["diagnostics"]["unassigned_words"] == 2
    assert result["segments"][0]["attribution"]["label"] == "Говорящий не определён"
    assert result["decisions"][0]["voice_match"]["reason"] == "no_vector"
    assert segments[0]["words"][0]["start"] == 0.1


def test_windowed_four_seconds_assigns_voice_and_links_permuted_local_ids():
    segments = [
        {
            "id": "s",
            "text": "a b c d",
            "words": [
                {"text": "a", "start": 0.1, "end": 0.9},
                {"text": "b", "start": 1.1, "end": 1.9},
                {"text": "c", "start": 2.1, "end": 2.9},
                {"text": "d", "start": 3.1, "end": 3.9},
            ],
        }
    ]
    windows = [
        {
            "i": 0,
            "l": 0,
            "h": 5,
            "start": 0,
            "end": 3,
            "ts": [{"start": 0, "end": 5, "speaker": 2}],
        },
        {
            "i": 1,
            "l": 1,
            "h": 6,
            "start": 3,
            "end": 6,
            "ts": [{"start": 1, "end": 6, "speaker": 7}],
        },
    ]
    result = process_windowed(
        segments, windows, vectorize=lambda spans: {1: [[1.0, 0.0]]}
    )
    speakers = [
        w["attribution"]["speaker"] for t in result["segments"] for w in t["words"]
    ]
    assert speakers == ["speaker_1"] * 4


def test_adjacent_rejected_chains_split_unknown_turns():
    segments = [
        {
            "id": "s",
            "text": "a b",
            "words": [
                {"text": "a", "start": 0.1, "end": 0.4},
                {"text": "b", "start": 1.1, "end": 1.4},
            ],
        }
    ]
    windows = [
        {
            "i": 0,
            "l": 0,
            "h": 1.5,
            "start": 0,
            "end": 1,
            "ts": [{"start": 0, "end": 0.8, "speaker": 3}],
        },
        {
            "i": 1,
            "l": 0.5,
            "h": 2,
            "start": 1,
            "end": 2,
            "ts": [{"start": 0.5, "end": 1.8, "speaker": 4}],
        },
    ]
    result = process_windowed(segments, windows, vectorize=lambda spans: {})
    assert len(result["segments"]) == 2
    assert [turn["speaker"] for turn in result["segments"]] == [None, None]


def _windowed_fixture(intervals, words):
    return (
        [{"id": "s", "text": " ".join(w["text"] for w in words), "words": words}],
        [
            {
                "i": 0,
                "l": 0,
                "h": 7,
                "start": 0,
                "end": 7,
                "ts": intervals,
            }
        ],
    )


def _same_voice(spans):
    return {chain: [[1.0, 0.0]] for chain in spans}


def test_windowed_merges_nonoverlapping_local_channels_with_same_voice():
    segments, windows = _windowed_fixture(
        [
            {"start": 0, "end": 3, "speaker": 4},
            {"start": 3.1, "end": 6.1, "speaker": 9},
        ],
        [
            {"text": "first", "start": 0.5, "end": 2.5},
            {"text": "second", "start": 3.5, "end": 5.5},
        ],
    )

    result = process_windowed(segments, windows, vectorize=_same_voice)
    words = [w for turn in result["segments"] for w in turn["words"]]

    assert [w["text"] for w in words] == ["first", "second"]
    assert [w["attribution"]["speaker"] for w in words] == ["speaker_1"] * 2
    assert result["diagnostics"]["speaker_count"] == 1


def test_windowed_keeps_overlapping_local_channels_separate_with_same_voice():
    segments, windows = _windowed_fixture(
        [
            {"start": 0, "end": 4, "speaker": 4},
            {"start": 3, "end": 7, "speaker": 9},
        ],
        [
            {"text": "first", "start": 0.5, "end": 2.5},
            {"text": "second", "start": 4.5, "end": 6.5},
        ],
    )

    result = process_windowed(segments, windows, vectorize=_same_voice)
    words = [w for turn in result["segments"] for w in turn["words"]]

    assert [w["text"] for w in words] == ["first", "second"]
    assert [w["attribution"]["speaker"] for w in words] == ["speaker_1", "speaker_2"]
    assert result["diagnostics"]["speaker_count"] == 2


def test_windowed_boundary_word_preserves_local_scores_and_full_merged_coverage():
    segments, windows = _windowed_fixture(
        [
            {"start": 0, "end": 3, "speaker": 4},
            {"start": 3, "end": 6, "speaker": 9},
        ],
        [
            {"text": "left", "start": 0.5, "end": 2.5},
            {"text": "edge", "start": 2.8, "end": 3.2},
            {"text": "right", "start": 3.5, "end": 5.5},
        ],
    )

    result = process_windowed(segments, windows, vectorize=_same_voice)
    words = [w for turn in result["segments"] for w in turn["words"]]
    edge = result["decisions"][1]

    assert [w["text"] for w in words] == ["left", "edge", "right"]
    assert [w["attribution"]["speaker"] for w in words] == [
        "speaker_1",
        None,
        "speaker_1",
    ]
    assert edge["local_speaker"] is None
    assert edge["reason"] == "ambiguous"
    assert list(edge["local_scores"]) == ["speaker_1", "speaker_2"]
    assert edge["local_scores"]["speaker_1"]["duration"] == pytest.approx(0.2)
    assert edge["local_scores"]["speaker_2"]["duration"] == pytest.approx(0.2)
    assert edge["scores"]["speaker_1"]["duration"] == pytest.approx(0.4)
    assert edge["scores"]["speaker_1"]["fraction"] == pytest.approx(1.0)
