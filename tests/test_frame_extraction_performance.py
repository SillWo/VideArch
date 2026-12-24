from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_transcribe import media
from video_transcribe.frame_encode import FrameEncoder


FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not FFMPEG, reason="FFmpeg is required")


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "frames.mp4"
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=160x90:rate=10:duration=2", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=2", "-itsoffset", "0.35", "-f", "lavfi", "-i",
         "sine=frequency=880:sample_rate=48000:duration=2", "-map", "0:v", "-map", "1:a", "-map", "2:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return path


def test_frame_progress_is_wall_clock_throttled(video: Path, tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    class Clock:
        value = -0.1

        def monotonic(self):
            self.value += 0.1
            return self.value

    clock = Clock()
    monkeypatch.setattr(media.time, "monotonic", clock.monotonic)
    events: list[dict] = []
    event_times: list[float] = []

    def progress(event):
        events.append(event)
        event_times.append(clock.value)

    result = media.extract_frames(video, tmp_path / "archive", progress=progress)
    running = [event for event in events if event.get("status") != "complete"]
    running_times = [at for event, at in zip(events, event_times) if event.get("status") != "complete"]
    assert all(later - earlier >= 0.5 for earlier, later in zip(running_times, running_times[1:]))
    assert events[0]["processed_seconds"] == pytest.approx(0)
    assert events[-1]["status"] == "complete"
    assert result["status"] == "available"


def test_final_cancellation_preserves_published_screenshots(video: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "archive"
    frames = output / "frames"
    frames.mkdir(parents=True)
    original_jpeg = frames / "000001.jpg"
    original_jpeg.write_bytes(b"existing screenshot")
    manifest_path = output / "frames.json"
    original_manifest = json.dumps({"existing": True}).encode()
    manifest_path.write_bytes(original_manifest)
    cancelled = False

    class CancelAtFinish:
        def __init__(self, base):
            self.base = base

        def sample(self, timestamp):
            return self.base.sample(timestamp)

        def select(self, timestamp, thumb):
            return self.base.select(timestamp, thumb)

        def finish(self, timestamp):
            nonlocal cancelled
            cancelled = True
            return self.base.finish(timestamp)

    from video_transcribe import frame_selector
    monkeypatch.setattr(frame_selector, "make_selector",
                        lambda sample, checkpoint: CancelAtFinish(
                            frame_selector.PythonSelector(sample, checkpoint)))
    with pytest.raises(media.MediaCancelled):
        media.extract_frames(video, output, cancelled=lambda: cancelled)
    assert original_jpeg.read_bytes() == b"existing screenshot"
    assert manifest_path.read_bytes() == original_manifest
    assert not list(output.glob(".frames-*.tmp"))


def test_optional_encoder_does_not_change_selected_frame_artifacts(video: Path, tmp_path: Path) -> None:
    class Encoder:
        path = None

        def __init__(self):
            self.timestamps = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def feed(self, frame, origin):
            self.timestamps.append(frame.time - origin)

        def finish(self):
            self.finished = True

    plain = media.extract_frames(video, tmp_path / "plain")
    encoder = Encoder()
    encoded = media.extract_frames(video, tmp_path / "encoded", _encoder=encoder)
    assert encoded == plain
    assert encoder.finished
    assert len(encoder.timestamps) == plain["coverage"]["decoded_frame_count"]
    plain_root, encoded_root = tmp_path / "plain", tmp_path / "encoded"
    assert (plain_root / "frames.json").read_bytes() == (encoded_root / "frames.json").read_bytes()
    for frame in plain["frames"]:
        assert (plain_root / frame["path"]).read_bytes() == (encoded_root / frame["path"]).read_bytes()


def test_real_encoder_keeps_frames_and_muxes_audio_streams(video: Path, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    plain = media.extract_frames(video, tmp_path / "plain")
    calls = []
    run_ffmpeg = media._run_ffmpeg

    def spy(args, **kwargs):
        calls.append(args)
        return run_ffmpeg(args, **kwargs)

    monkeypatch.setattr(media, "_run_ffmpeg", spy)
    with FrameEncoder(tmp_path / "encoder") as encoder:
        encoded = media.extract_frames(video, tmp_path / "encoded", _encoder=encoder)
        assert encoder.path is not None and encoder.path.is_file()
        assert encoded == plain
        assert (tmp_path / "encoded" / "frames.json").read_bytes() == (
            tmp_path / "plain" / "frames.json").read_bytes()
        for frame in plain["frames"]:
            assert (tmp_path / "encoded" / frame["path"]).read_bytes() == (
                tmp_path / "plain" / frame["path"]).read_bytes()
        result = media.compress_media(video, tmp_path / "archive", _encoder=encoder)
        assert len(calls) == 1
        assert calls[0][calls[0].index("-c:v") + 1] == "copy"
    output = Path(result["path"])
    if not output.is_absolute():
        output = tmp_path / "archive" / output
    info = media.probe_media(output)
    assert info["kind"] == "video"
    assert sum(stream["codec_type"] == "audio" for stream in info["streams"]) == 2
    assert result["timeline"]["source_audio_start_offsets_seconds"] == pytest.approx(
        result["timeline"]["output_audio_start_offsets_seconds"], abs=0.15)
    assert result["timeline"]["source_video_start_offsets_seconds"] == pytest.approx(
        result["timeline"]["output_video_start_offsets_seconds"], abs=0.15)


def test_invalid_encoder_mux_falls_back_to_original_compression(video: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    original_run = media._run_ffmpeg
    calls = []

    def fail_mux_once(args, **kwargs):
        calls.append(args)
        if "copy" in args and "-c:v" in args:
            raise media.MediaError("mock mux failure", code="ffmpeg_failed")
        return original_run(args, **kwargs)

    monkeypatch.setattr(media, "_run_ffmpeg", fail_mux_once)
    result = media.compress_media(video, tmp_path / "archive",
                                  _encoder=SimpleNamespace(path=video, offset_seconds=0.0))
    assert len(calls) == 2
    assert calls[0][calls[0].index("-c:v") + 1] == "copy"
    assert calls[1][calls[1].index("-c:v") + 1] == "libx264"
    assert result["status"] == "available"


def test_late_cancellation_cleans_encoder_and_frame_staging(video: Path, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "archive"
    cancelled = False

    class CancelAtFinish:
        def __init__(self, base):
            self.base = base

        def sample(self, timestamp):
            return self.base.sample(timestamp)

        def select(self, timestamp, thumb):
            return self.base.select(timestamp, thumb)

        def finish(self, timestamp):
            nonlocal cancelled
            cancelled = True
            return self.base.finish(timestamp)

    from video_transcribe import frame_selector
    monkeypatch.setattr(frame_selector, "make_selector",
                        lambda sample, checkpoint: CancelAtFinish(
                            frame_selector.PythonSelector(sample, checkpoint)))
    encoder_root = tmp_path / "encoder"
    with FrameEncoder(encoder_root) as encoder:
        with pytest.raises(media.MediaCancelled):
            media.extract_frames(video, output, _encoder=encoder, cancelled=lambda: cancelled)
        assert encoder.path is not None and encoder.path.exists()
    assert not list(encoder_root.glob(".frame-encode-*.mkv"))
    assert not list(output.glob(".frames-*.tmp"))
    assert not (output / "frames").exists()
    assert not (output / "frames.json").exists()
