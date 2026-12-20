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
