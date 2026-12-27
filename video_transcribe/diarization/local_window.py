"""One-off, full-attention diarization windows for a voice review."""

from __future__ import annotations

import math
import tempfile
import wave
from pathlib import Path


def run_local_window(audio_path, workdir, center, duration, infer, *, cancelled=None):
    """Infer a 16- or 30-second PCM window and return absolute intervals.

    The temporary clip is deleted on success, failure, and cancellation. This
    helper deliberately does not persist a checkpoint.
    """
    if isinstance(duration, bool) or duration not in (16, 30):
        raise ValueError("local diarization duration must be 16 or 30 seconds")
    duration = int(duration)
    center = float(center)
    if not math.isfinite(center) or center < 0:
        raise ValueError("local diarization center must be finite and non-negative")
    if cancelled is not None and cancelled():
        raise InterruptedError("Diarization cancelled.")
    audio_path = Path(audio_path)
    with wave.open(str(audio_path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("audio must be mono PCM16 16 kHz WAV")
        total_frames = source.getnframes()
        if total_frames <= 0:
            raise ValueError("audio must have positive duration")
        frames = min(duration * 16000, total_frames)
        lo = min(max(0, round((center - frames / 32000) * 16000)), total_frames - frames)
        hi = lo + frames
        start, end = lo / 16000, hi / 16000
        source.setpos(lo)
        payload = source.readframes(frames)

    folder = Path(workdir or ".").resolve()
    folder.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="diarization-review-", suffix=".wav", dir=folder, delete=False
        ) as temporary:
            temp_path = Path(temporary.name)
        with wave.open(str(temp_path), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(16000)
            clip.writeframes(payload)
        if cancelled is not None and cancelled():
            raise InterruptedError("Diarization cancelled.")
        rows = infer(str(temp_path))
        from services.diarization import validate_intervals

        rows = validate_intervals(rows, end - start)
        intervals = []
        for row in rows:
            absolute_start = max(start, round(start + float(row["start"]), 6))
            absolute_end = min(end, round(start + float(row["end"]), 6))
            if absolute_end > absolute_start:
                intervals.append(
                    {"start": absolute_start, "end": absolute_end, "speaker": row["speaker"]}
                )
        return {
            "i": 0,
            "l": start,
            "h": end,
            "start": start,
            "end": end,
            "ts": intervals,
        }
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
