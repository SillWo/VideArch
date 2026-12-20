"""Shared audio preparation helper retained for model and diarization adapters."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

from services.task_errors import TaskFailure

APP_ROOT = Path(__file__).resolve().parents[1]


def _is_pcm_16k_mono(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as audio:
            return (audio.getnchannels() == 1 and audio.getsampwidth() == 2
                    and audio.getframerate() == 16000 and audio.getcomptype() == "NONE"
                    and audio.getnframes() > 0)
    except (OSError, wave.Error, EOFError):
        return False


def _prepare_audio(source: Path, workspace: Path) -> Path:
    """Return source PCM WAV or convert it to mono 16 kHz PCM in workspace."""
    if not source.is_file():
        raise TaskFailure(f"Аудиофайл не найден: {source}", "source_invalid", stage="source")
    if _is_pcm_16k_mono(source):
        return source
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise TaskFailure("FFmpeg не найден.", "dependency_missing", stage="source")
    target = workspace / "input-pcm16k-mono.wav"
    command = [ffmpeg, "-nostdin", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_s16le", "-f", "wav", str(target)]
    try:
        completed = subprocess.run(command, cwd=APP_ROOT, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", check=False)
    except OSError as exc:
        raise TaskFailure(f"Не удалось запустить FFmpeg: {exc}", "source_invalid", stage="source") from exc
    if completed.returncode or not target.is_file() or not _is_pcm_16k_mono(target):
        detail = (completed.stderr or completed.stdout or "FFmpeg did not produce PCM16 mono 16000 Hz WAV").strip()
        raise TaskFailure(f"Не удалось подготовить аудио: {detail[-1200:]}", "source_invalid", stage="source")
    return target
