import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from services.asr_engine import _prepare_audio
from services.task_errors import TaskFailure


def write_pcm(path: Path, rate=16000, channels=1):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"\0\0" * rate * channels)


def test_prepare_audio_reuses_valid_pcm_source(tmp_path):
    source = tmp_path / "source.wav"
    write_pcm(source)
    assert _prepare_audio(source, tmp_path) == source


def test_prepare_audio_rejects_missing_source(tmp_path):
    with pytest.raises(TaskFailure) as error:
        _prepare_audio(tmp_path / "missing.wav", tmp_path)
    assert error.value.code == "source_invalid"


def test_prepare_audio_converts_noncanonical_wav(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    write_pcm(source, rate=8000)

    def fake_run(command, **_kwargs):
        target = Path(command[-1])
        write_pcm(target)
        return type("Completed", (), {"returncode": 0, "stderr": "", "stdout": ""})()

    monkeypatch.setattr("services.asr_engine.shutil.which", lambda _name: "ffmpeg")
    with patch("services.asr_engine.subprocess.run", side_effect=fake_run) as run:
        result = _prepare_audio(source, tmp_path)
    assert result.name == "input-pcm16k-mono.wav"
    assert run.call_args.args[0][0] == "ffmpeg"
