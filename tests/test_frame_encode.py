from pathlib import Path
import shutil
import subprocess

import av
import pytest

from video_transcribe.frame_encode import FrameEncoder

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(not FFMPEG, reason="FFmpeg is required")


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.mp4"
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc2=size=1280x720:rate=10:duration=2", "-pix_fmt", "yuv420p",
         "-c:v", "libx264", "-preset", "ultrafast", str(path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return path


@pytest.fixture
def offset_video(tmp_path: Path) -> Path:
    path = tmp_path / "offset.mkv"
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc2=size=640x360:rate=10:duration=2", "-pix_fmt", "yuv420p",
         "-c:v", "libx264", "-preset", "ultrafast", "-output_ts_offset", "0.065", str(path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return path


def test_encodes_video_at_eight_fps_and_cleans_up(synthetic_video, tmp_path):
    with av.open(str(synthetic_video)) as source:
        stream = next(s for s in source.streams if s.type == "video")
        origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        encoder = FrameEncoder(tmp_path)
        with encoder:
            for frame in source.decode(video=0):
                encoder.feed(frame, origin)
            output = encoder.finish()
            assert output is not None
            with av.open(str(output)) as encoded:
                video = next(s for s in encoded.streams if s.type == "video")
                frames = list(encoded.decode(video=0))
                assert video.codec_context.name == "h264"
                assert (video.width, video.height) == (960, 540)
                assert len(frames) == pytest.approx(16, abs=1)
                assert frames[0].pts == 0
            assert encoder.offset_seconds >= 0
        assert not output.exists()


def test_unsupported_format_disables_without_partial_file(tmp_path):
    class UnsupportedFrame:
        format = type("Format", (), {"name": "rgb24"})()

    encoder = FrameEncoder(tmp_path)
    with encoder:
        encoder.feed(UnsupportedFrame(), 0.0)
        assert encoder.path is None
        assert encoder.finish() is None
    assert list(tmp_path.iterdir()) == []


def test_encoder_failure_disables_and_cleans_partial_output(synthetic_video, tmp_path):
    with av.open(str(synthetic_video)) as source:
        frames = source.decode(video=0)
        frame = next(frames)
        next_frame = next(frames)
        original_pts = frame.pts
        original_image = frame.to_image().tobytes()
        encoder = FrameEncoder(tmp_path)
        with encoder:
            encoder.feed(frame, 0.0)
            assert frame.pts == original_pts
            assert frame.to_image().tobytes() == original_image
            assert encoder.path is not None
            encoder._write_filtered = lambda: (_ for _ in ()).throw(RuntimeError("failure"))
            encoder.feed(next_frame, 0.0)
            assert encoder.path is None
            assert encoder.finish() is None
        assert not list(tmp_path.glob(".frame-encode-*.mkv"))


def test_nonzero_start_offset_and_video_end(offset_video, tmp_path):
    with av.open(str(offset_video)) as source:
        encoder = FrameEncoder(tmp_path)
        with encoder:
            for frame in source.decode(video=0):
                encoder.feed(frame, 0.0)
            output = encoder.finish()
            assert output is not None
            assert encoder.offset_seconds == pytest.approx(0.065, abs=0.02)
            with av.open(str(output)) as encoded:
                frames = list(encoded.decode(video=0))
                assert frames[0].pts == 0
                duration = frames[-1].time + float(frames[-1].time_base)
                assert duration == pytest.approx(2.0, abs=0.2)
        assert not output.exists()
