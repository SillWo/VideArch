import wave

import pytest

from video_transcribe.composite_audio import concatenate_pcm


def _wav(path, values, rate=16000):
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(
            b"".join(int(value).to_bytes(2, "little", signed=True) for value in values)
        )


def test_joint_audio_is_contiguous_and_preserves_part_order(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _wav(a, [1, 2])
    _wav(b, [3, 4, 5])
    result = concatenate_pcm([a, b], tmp_path / "meeting.wav")
    with wave.open(result["path"], "rb") as stream:
        assert stream.getframerate() == 16000
        assert stream.getnchannels() == 1
        assert stream.readframes(99) == b"".join(
            x.to_bytes(2, "little", signed=True) for x in [1, 2, 3, 4, 5]
        )
    assert result["duration_seconds"] == pytest.approx(5 / 16000)


def test_joint_audio_rejects_non_normalized_input(tmp_path):
    bad = tmp_path / "bad.wav"
    _wav(bad, [1], rate=8000)
    with pytest.raises(ValueError, match="16 kHz"):
        concatenate_pcm([bad], tmp_path / "meeting.wav")
