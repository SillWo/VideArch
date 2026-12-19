"""PCM helpers for joint speech processing of composite recordings."""

from __future__ import annotations

import wave
from pathlib import Path


def concatenate_pcm(paths, destination: str | Path, durations=None, *, cancelled=None):
    """Stream normalized inputs onto one frame clock, padding/truncating tails."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    params = None
    frames = 0
    elapsed = 0.0
    with wave.open(str(destination), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        for index, path in enumerate(paths):
            with wave.open(str(path), "rb") as src:
                current = (
                    src.getnchannels(),
                    src.getsampwidth(),
                    src.getframerate(),
                    src.getcomptype(),
                )
                if current != (1, 2, 16000, "NONE"):
                    raise ValueError(f"Expected normalized 16 kHz mono PCM WAV: {path}")
                if params is None:
                    params = current
                elif current != params:
                    raise ValueError(f"Incompatible normalized audio: {path}")
                if durations is not None:
                    elapsed += float(durations[index])
                    target = round(elapsed * 16000) - frames
                else:
                    target = src.getnframes()
                if target < 0:
                    raise ValueError("Invalid timeline duration")
                remaining = min(src.getnframes(), target)
                while remaining:
                    if cancelled and cancelled():
                        raise InterruptedError("Joint audio preparation cancelled")
                    chunk = src.readframes(min(8192, remaining))
                    if not chunk:
                        raise ValueError(f"Truncated PCM data in {path}")
                    out.writeframesraw(chunk)
                    count = len(chunk) // 2
                    frames += count
                    remaining -= count
                missing = target - min(src.getnframes(), target)
                silence = b"\0" * (min(8192, missing) * 2)
                while missing:
                    if cancelled and cancelled():
                        raise InterruptedError("Joint audio preparation cancelled")
                    count = min(8192, missing)
                    out.writeframesraw(silence[: count * 2])
                    frames += count
                    missing -= count
    return {
        "path": str(destination),
        "duration_seconds": frames / 16000,
        "frames": frames,
    }
