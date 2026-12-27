import wave

import pytest

from video_transcribe.diarization.windows import link_windows, run_windows


def wav(path, seconds):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\0\0" * (seconds * 16000))


def test_short_and_long_windows(tmp_path):
    short = tmp_path / "short.wav"
    wav(short, 30)
    assert (
        len(
            run_windows(
                short, tmp_path, lambda _: [{"speaker": 2, "start": 1, "end": 2}]
            )
        )
        == 1
    )
    long = tmp_path / "long.wav"
    wav(long, 180)
    result = run_windows(long, tmp_path, lambda _: [])
    assert len(result) == 3
    assert result[0]["start"] == 0 and result[-1]["end"] == 180


def test_overlap_linking_conflict_and_spans():
    windows = [
        {
            "l": 0,
            "h": 90,
            "start": 0,
            "end": 45,
            "ts": [
                {"start": 10, "end": 25, "speaker": 1},
                {"start": 20, "end": 30, "speaker": 2},
                {"start": 46, "end": 60, "speaker": 1},
            ],
        },
        {
            "l": 45,
            "h": 100,
            "start": 45,
            "end": 90,
            "ts": [{"start": 46, "end": 60, "speaker": 7}],
        },
    ]
    maps, conflicts, spans = link_windows(windows)
    assert maps[0] == {1: 1, 2: 2}
    assert maps[1][7] == 1
    assert conflicts == {(1, 2)}
    assert spans[1]


def test_cancelled(tmp_path):
    path = tmp_path / "short.wav"
    wav(path, 1)
    with pytest.raises(InterruptedError):
        run_windows(path, tmp_path, lambda _: [], cancelled=lambda: True)


def test_linking_handles_local_id_permutation():
    windows = [
        {
            "l": 0,
            "h": 90,
            "start": 0,
            "end": 45,
            "ts": [
                {"start": 46, "end": 60, "speaker": 1},
                {"start": 65, "end": 80, "speaker": 2},
            ],
        },
        {
            "l": 45,
            "h": 135,
            "start": 45,
            "end": 90,
            "ts": [
                {"start": 46, "end": 60, "speaker": 2},
                {"start": 65, "end": 80, "speaker": 1},
                {"start": 91, "end": 105, "speaker": 2},
                {"start": 110, "end": 125, "speaker": 1},
            ],
        },
        {
            "l": 90,
            "h": 180,
            "start": 90,
            "end": 135,
            "ts": [
                {"start": 91, "end": 105, "speaker": 1},
                {"start": 110, "end": 125, "speaker": 2},
            ],
        },
    ]
    mappings, conflicts, _ = link_windows(windows)
    assert mappings == [{1: 1, 2: 2}, {1: 2, 2: 1}, {1: 1, 2: 2}]
    assert conflicts == set()


def test_conflicts_require_positive_interval_overlap():
    windows = [
        {
            "l": 0,
            "h": 10,
            "start": 0,
            "end": 10,
            "ts": [
                {"start": 1, "end": 2, "speaker": 1},
                {"start": 2, "end": 3, "speaker": 2},
                {"start": 4, "end": 5, "speaker": 1},
                {"start": 5, "end": 6, "speaker": 2},
            ],
        }
    ]
    _, conflicts, _ = link_windows(windows)
    assert conflicts == set()


def test_conflicts_include_sub_millisecond_overlap():
    windows = [
        {
            "l": 0,
            "h": 10,
            "start": 0,
            "end": 10,
            "ts": [
                {"start": 1, "end": 2, "speaker": 1},
                {"start": 1.9999, "end": 3, "speaker": 2},
            ],
        }
    ]
    _, conflicts, _ = link_windows(windows)
    assert conflicts == {(1, 2)}


def test_conflicts_track_nested_unsorted_intervals_by_chain():
    windows = [
        {
            "l": 0,
            "h": 20,
            "start": 0,
            "end": 20,
            "ts": [
                {"start": 11, "end": 12, "speaker": 2},
                {"start": 0, "end": 10, "speaker": 1},
                {"start": 4, "end": 5, "speaker": 3},
                {"start": 2, "end": 3, "speaker": 2},
                {"start": 0.5, "end": 1.5, "speaker": 1},
            ],
        }
    ]
    _, conflicts, _ = link_windows(windows)
    assert conflicts == {(1, 2), (1, 3)}


def test_conflict_uses_full_window_and_mapped_ids():
    windows = [
        {
            "l": 0,
            "h": 10,
            "start": 0,
            "end": 5,
            "ts": [
                {"start": 5, "end": 7, "speaker": 10},
                {"start": 8, "end": 9, "speaker": 20},
            ],
        },
        {
            "l": 5,
            "h": 15,
            "start": 5,
            "end": 10,
            "ts": [
                {"start": 8, "end": 9, "speaker": 1},
                {"start": 5, "end": 7, "speaker": 2},
                {"start": 11, "end": 13, "speaker": 1},
                {"start": 12, "end": 14, "speaker": 2},
            ],
        },
    ]
    mappings, conflicts, _ = link_windows(windows)
    assert mappings[1] == {1: 2, 2: 1}
    assert conflicts == {(1, 2)}
