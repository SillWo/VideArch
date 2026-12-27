"""Windowed diarization helpers for long recordings."""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Diarization cancelled.")


def _atgrid(items, grid):
    import numpy as np

    values = np.zeros(len(grid), dtype=int)
    for interval in items:
        mask = (grid >= interval["start"]) & (grid < interval["end"])
        values[mask] = np.where(
            (values[mask] != 0) & (values[mask] != interval["speaker"]),
            -1,
            interval["speaker"],
        )
    return values


def run_windows(
    audio_path, workdir, infer, *, cancelled=None, progress=None
) -> list[dict]:
    """Infer diarization in overlapping 90-second windows of PCM16 16 kHz mono WAV."""
    from services.diarization import validate_intervals

    audio_path = Path(audio_path)
    with wave.open(str(audio_path), "rb") as source:
        if (
            source.getnchannels() != 1
            or source.getsampwidth() != 2
            or source.getframerate() != 16000
        ):
            raise ValueError("audio must be PCM16 16 kHz mono WAV")
        frame_count = source.getnframes()
        duration = frame_count / 16000
        if duration <= 0:
            raise ValueError("audio must have positive duration")
    if duration <= 90:
        starts = [0.0]
    else:
        steps = max(1, round((duration - 90) / 45))
        starts = [
            round((duration - 90) * i / steps * 16000) / 16000 for i in range(steps + 1)
        ]
    centers = [0.0]
    ends = []
    for i, start in enumerate(starts):
        end = min(duration, start + 90)
        ends.append(end)
        if i:
            centers.append((starts[i] + ends[i - 1]) / 2)
    centers.append(duration)
    result = []
    Path(workdir).mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(
            dir=workdir, prefix="diarization-windows-"
        ) as temporary,
        wave.open(str(audio_path), "rb") as source,
    ):
        for index, (start, end) in enumerate(zip(starts, ends)):
            _cancel(cancelled)
            lo, hi = round(start * 16000), round(end * 16000)
            path = Path(temporary) / f"window-{index:04d}.wav"
            source.setpos(lo)
            audio_frames = source.readframes(hi - lo)
            with wave.open(str(path), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(audio_frames)
            try:
                intervals = validate_intervals(infer(str(path)), end - start)
            finally:
                path.unlink(missing_ok=True)
            ts = []
            for item in intervals:
                absolute_start = item["start"] + start
                absolute_end = item["end"] + start
                rounded_start = max(start, round(absolute_start, 6))
                rounded_end = min(end, round(absolute_end, 6))
                if rounded_end <= rounded_start:
                    rounded_start, rounded_end = absolute_start, absolute_end
                ts.append(
                    {
                        "start": rounded_start,
                        "end": rounded_end,
                        "speaker": item["speaker"],
                    }
                )
            result.append(
                {
                    "i": index,
                    "l": start,
                    "h": end,
                    "start": centers[index],
                    "end": centers[index + 1],
                    "ts": ts,
                }
            )
            if progress is not None:
                progress(
                    {
                        "window": index + 1,
                        "windows": len(starts),
                        "start": start,
                        "end": end,
                    }
                )
    return result


def link_windows(windows, *, cancelled=None):
    """Link local speaker ids across adjacent windows and derive confident spans."""
    import numpy as np

    ordered = sorted(windows, key=lambda w: (w["l"], w["h"]))
    mappings = []
    next_id = 1
    for wi, window in enumerate(ordered):
        _cancel(cancelled)
        channels = sorted({item["speaker"] for item in window.get("ts", [])})
        mapped = {}
        if wi:
            prev = ordered[wi - 1]
            prior_items = prev.get("ts", [])
            cur_items = window.get("ts", [])
            grid = np.arange(window["l"] + 0.005, prev["h"], 0.01)
            previous_grid = _atgrid(prior_items, grid)
            current_grid = _atgrid(cur_items, grid)
            for c in channels:
                candidates = [
                    (int(np.sum((previous_grid == p) & (current_grid == c))), p)
                    for p in mappings[-1]
                ]
                overlap, p = max(candidates, default=(0, None))
                if (
                    p is not None
                    and overlap >= 100
                    and overlap
                    >= 0.8 * max(np.sum(previous_grid == p), np.sum(current_grid == c))
                    and mappings[wi - 1][p] not in mapped.values()
                ):
                    mapped[c] = mappings[wi - 1][p]
        for c in channels:
            if c not in mapped:
                mapped[c] = next_id
                next_id += 1
        mappings.append(mapped)
    conflicts = set()
    for wi, window in enumerate(ordered):
        latest_end = {}
        intervals = sorted(window.get("ts", []), key=lambda item: item["start"])
        for item in intervals:
            sid = mappings[wi].get(item["speaker"])
            if sid is None:
                continue
            start, end = item["start"], item["end"]
            if end <= start:
                continue
            for other, other_end in latest_end.items():
                if other != sid and other_end > start:
                    conflicts.add((min(sid, other), max(sid, other)))
            latest_end[sid] = max(latest_end.get(sid, end), end)
    duration = max((w["h"] for w in ordered), default=0)
    frames = np.zeros(round(duration * 100), dtype=int)
    for wi, window in enumerate(ordered):
        lo, hi = (
            max(0, round(window["start"] * 100)),
            min(len(frames), round(window["end"] * 100)),
        )
        for item in window.get("ts", []):
            a, b = (
                max(lo, round(item["start"] * 100)),
                min(hi, round(item["end"] * 100)),
            )
            sid = mappings[wi].get(item["speaker"])
            if sid is None or b <= a:
                continue
            values = frames[a:b]
            values[:] = np.where((values == 0) | (values == sid), sid, -1)
    spans = {}
    for sid in set(frames.tolist()) - {0, -1}:
        positions = np.flatnonzero(frames == sid)
        if not len(positions):
            continue
        cuts = np.where(np.diff(positions) > 1)[0] + 1
        for run in np.split(positions, cuts):
            if len(run) >= 46:
                spans.setdefault(sid, []).append(
                    (int(run[0] + 8), int(run[-1] + 1 - 8))
                )
    return mappings, conflicts, spans
