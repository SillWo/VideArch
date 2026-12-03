from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import wave
from pathlib import Path

import av
import pytest

from video_transcribe import media


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="FFmpeg/ffprobe are required")


def _run(*args: str) -> None:
    result = subprocess.run(args, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.mp4"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=red:s=320x240:r=10:d=2",
         "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=10:d=2",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
         "-itsoffset", "0.35", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=4",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
         "-map", "2:a", "-map", "3:a", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(path))
    return path


@pytest.fixture
def synthetic_audio(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(b"\x00\x00\x00\x00" * 48000 * 2)
    return path


def test_probe_returns_dimensions_streams_and_metadata(synthetic_video: Path) -> None:
    result = media.probe_media(synthetic_video)
    assert result["kind"] == "video"
    assert result["duration_seconds"] == pytest.approx(4.35, abs=0.15)
    assert (result["width"], result["height"]) == (320, 240)
    assert any(stream["codec_type"] == "video" for stream in result["streams"])
    # Unix st_ctime must never be treated as a birth/creation timestamp.
    if os.name != "nt":
        assert all(candidate["field"] != "st_ctime" for candidate in result["date_candidates"])


def test_probe_preserves_timezone_evidence_for_embedded_naive_timestamp(synthetic_audio: Path, tmp_path: Path) -> None:
    from video_transcribe.inspection import inspect_media_files
    media_path = tmp_path / "naive-date.wav"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(synthetic_audio),
         "-metadata", "date=2025-01-02T03:04:05", "-c:a", "copy", str(media_path))
    probe = media.probe_media(media_path)
    candidate = next(item for item in probe["date_candidates"] if item["field"].lower() == "date")
    assert candidate["raw_value"] == "2025-01-02T03:04:05"
    assert candidate["timezone_known"] is False
    inspected = inspect_media_files(tmp_path / "no-archive", [media_path], probe=lambda _: probe)
    assert inspected["files"][0]["recording_time"]["status"] == "unknown"


def test_missing_probe_durations_remain_unknown_for_inspection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from video_transcribe.inspection import inspect_media_files
    first, second = tmp_path / "missing-duration-a.wav", tmp_path / "missing-duration-b.wav"
    first.write_bytes(b"first"); second.write_bytes(b"second")
    raw = {"format": {}, "streams": [{"codec_type": "audio", "index": 0,
                                       "tags": {"creation_time": "2025-01-01T00:00:00Z"}}]}
    monkeypatch.setattr(media, "_tool", lambda _: "ffprobe")
    monkeypatch.setattr(media, "_run_json", lambda *args, **kwargs: raw)
    first_probe = media.probe_media(first)
    assert first_probe["duration_seconds"] is None
    second_probe = {"duration_seconds": 1, "date_candidates": [
        {"value": "2025-01-01T00:00:01Z", "provenance": "ffprobe"}]}
    inspected = inspect_media_files(tmp_path / "no-archive", [first, second],
        probe=lambda path: first_probe if path.name == first.name else second_probe)
    assert inspected["adjacency"][0]["reason"] == "unknown_duration"


def test_extract_frames_keeps_native_size_change_and_checkpoint(synthetic_video: Path, tmp_path: Path) -> None:
    result = media.extract_frames(synthetic_video, tmp_path / "recording", sample_seconds=0.5,
                                  checkpoint_seconds=1.0)
    frames = result["frames"]
    manifest_path = tmp_path / "recording" / "frames.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert len(frames) >= 4
    assert all(frame["width"] == 320 and frame["height"] == 240 for frame in frames)
    assert all((tmp_path / "recording" / frame["path"]).is_file() for frame in frames)
    assert any("change" in frame["reason"] for frame in frames)
    assert any("checkpoint" in frame["reason"] for frame in frames)
    assert frames[0]["start"] == pytest.approx(0, abs=0.12)
    assert all(frame["end"] >= frame["start"] for frame in frames)
    assert frames[-1]["start"] == pytest.approx(4, abs=0.15)
    assert "may be missed" in result["coverage"]["limitations"]


def test_extract_frames_with_audio_before_video_stream(synthetic_video: Path, tmp_path: Path) -> None:
    source = tmp_path / "audio-first.mkv"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(synthetic_video),
         "-map", "0:a:0", "-map", "0:v:0", "-c", "copy", str(source))
    with av.open(str(source)) as container:
        assert [(stream.type, stream.index) for stream in container.streams] == [
            ("audio", 0), ("video", 1),
        ]

    output = tmp_path / "audio-first-frames"
    result = media.extract_frames(source, output)
    frames = result["frames"]
    manifest = json.loads((output / "frames.json").read_text(encoding="utf-8"))
    assert result["status"] == "available"
    assert frames
    assert manifest["coverage"]["status"] == "available"
    assert manifest["coverage"]["sampled_frame_count"] == len(frames)
    assert all((output / frame["path"]).is_file() for frame in frames)
    assert all(frame["width"] == 320 and frame["height"] == 240 for frame in frames)


def test_audio_extraction_creates_no_screen_artifacts(synthetic_audio: Path, tmp_path: Path) -> None:
    output = tmp_path / "recording"
    result = media.extract_frames(synthetic_audio, output)
    assert result["status"] == "not_applicable"
    assert result["frames"] == []
    assert not output.exists()


def test_frame_cancellation_leaves_no_published_or_staging_files(synthetic_video: Path, tmp_path: Path) -> None:
    output = tmp_path / "cancelled-frames"
    with pytest.raises(media.MediaCancelled):
        media.extract_frames(synthetic_video, output, cancelled=lambda: True)
    assert not (output / "frames").exists()
    assert not (output / "frames.json").exists()
    assert not list(output.glob(".frames-*.tmp"))


def test_prepare_audio_keeps_late_audio_on_video_timeline(tmp_path: Path) -> None:
    source = tmp_path / "late-audio.mkv"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=4",
         "-itsoffset", "2", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000:duration=2",
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "pcm_s16le", str(source))
    result = media.prepare_audio(source, tmp_path / "prepared")
    assert Path(result["path"]).is_file()
    assert result["duration_seconds"] == pytest.approx(4, abs=0.15)
    assert result["timeline_origin_seconds"] == pytest.approx(0, abs=0.05)
    assert result["audio_offset_seconds"] == pytest.approx(2, abs=0.08)
    with wave.open(result["path"], "rb") as prepared:
        assert prepared.getframerate() == 16000
        assert prepared.getnchannels() == 1
        assert prepared.getnframes() / prepared.getframerate() == pytest.approx(4, abs=0.15)
        samples = prepared.readframes(32000)
    import array
    assert max(abs(value) for value in array.array("h", samples)) < 30


def test_compress_audio_is_playable_and_preserves_source(synthetic_audio: Path, tmp_path: Path) -> None:
    original = hashlib.sha256(synthetic_audio.read_bytes()).digest()
    result = media.compress_media(synthetic_audio, tmp_path / "package")
    published = tmp_path / "package" / result["path"]
    assert result["status"] == "available"
    assert published.suffix == ".mka"
    assert result["size_bytes"] == published.stat().st_size
    assert media.probe_media(published)["kind"] == "audio"
    assert hashlib.sha256(synthetic_audio.read_bytes()).digest() == original


def test_compress_video_is_playable_and_source_is_unchanged(synthetic_video: Path, tmp_path: Path) -> None:
    original = hashlib.sha256(synthetic_video.read_bytes()).digest()
    result = media.compress_media(synthetic_video, tmp_path / "package")
    published = tmp_path / "package" / result["path"]
    output_probe = media.probe_media(published)
    assert result["kind"] == "video"
    assert result["result"] == "available"
    assert result["profile"]["video_codec"] == "h264"
    assert published.suffix == ".mkv"
    assert output_probe["kind"] == "video"
    assert output_probe["duration_seconds"] == pytest.approx(4.35, abs=0.2)
    assert sum(stream["codec_type"] == "audio" for stream in output_probe["streams"]) == 2
    assert result["timeline"]["source_audio_start_offsets_seconds"] == pytest.approx([0.0, 0.35], abs=0.03)
    assert result["timeline"]["output_audio_start_offsets_seconds"] == pytest.approx([0.0, 0.35], abs=0.15)
    assert hashlib.sha256(synthetic_video.read_bytes()).digest() == original
    assert not list((tmp_path / "package" / "media").glob("*.partial*"))


def test_compress_video_retains_source_when_conversion_breaks_timeline(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "delayed-video.mkv"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
         "-itsoffset", "0.4", "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=10:d=2.5",
         "-map", "0:a:0", "-map", "1:v:0", "-c:a", "pcm_s16le", "-c:v", "libx264",
         "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-f", "matroska", str(source))
    source_bytes = source.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    source_info = media.probe_media(source)
    assert source_info["kind"] == "video"
    assert source_info["duration_seconds"] == pytest.approx(3.0, abs=0.15)
    assert media._stream_offsets(source_info, "audio") == pytest.approx([0.0], abs=0.05)
    assert media._stream_offsets(source_info, "video") == pytest.approx([0.4], abs=0.05)

    run_ffmpeg = media._run_ffmpeg

    def shift_converted_video(args, **kwargs):
        shifted_args = list(args)
        vf_index = shifted_args.index("-vf") + 1
        shifted_args[vf_index] = "setpts=PTS-0.4/TB," + shifted_args[vf_index]
        run_ffmpeg(shifted_args, **kwargs)

    monkeypatch.setattr(media, "_run_ffmpeg", shift_converted_video)
    result = media.compress_media(source, tmp_path / "package")
    published = tmp_path / "package" / result["path"]

    assert result["result"] == "original_retained"
    assert result["profile"]["container"] == "original"
    assert result["profile"]["reason"] == "conversion_validation_failed"
    assert "video stream start alignment" in result["profile"]["validation_error"]
    assert hashlib.sha256(published.read_bytes()).hexdigest() == source_hash
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    assert published.read_bytes() == source_bytes
    assert result["duration_seconds"] == pytest.approx(source_info["duration_seconds"], abs=0.01)
    assert result["timeline"]["source_audio_start_offsets_seconds"] == pytest.approx([0.0], abs=0.05)
    assert result["timeline"]["output_audio_start_offsets_seconds"] == pytest.approx([0.0], abs=0.05)
    assert result["timeline"]["source_video_start_offsets_seconds"] == pytest.approx([0.4], abs=0.05)
    assert result["timeline"]["output_video_start_offsets_seconds"] == pytest.approx([0.4], abs=0.05)
    assert not list((tmp_path / "package" / "media").glob("*.partial*"))


def test_compress_source_inside_media_does_not_replace_it(tmp_path: Path) -> None:
    media_dir = tmp_path / "package" / "media"
    media_dir.mkdir(parents=True)
    source = media_dir / "already-imported.wav"
    with wave.open(str(source), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(b"\x00\x00" * 48000 * 2)
    original = hashlib.sha256(source.read_bytes()).digest()
    result = media.compress_media(source, tmp_path / "package")
    assert source.is_file()
    assert hashlib.sha256(source.read_bytes()).digest() == original
    assert (tmp_path / "package" / result["path"]).is_file()


def test_large_original_fallback_is_validated_without_reencoding_limits(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "large-frame.mp4"
    _run(FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=1920x1080:r=1:d=1", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", str(source))
    original = hashlib.sha256(source.read_bytes()).digest()

    def fake_transcode(args, **_kwargs):
        shutil.copyfile(source, args[-1])

    monkeypatch.setattr(media, "_run_ffmpeg", fake_transcode)
    result = media.compress_media(source, tmp_path / "package")
    retained = tmp_path / "package" / result["path"]
    assert result["result"] == "original_retained"
    assert media.probe_media(retained)["width"] == 1920
    assert hashlib.sha256(source.read_bytes()).digest() == original


def test_cancel_and_ffmpeg_error_leave_no_partial_output(synthetic_audio: Path, tmp_path: Path) -> None:
    output = tmp_path / "cancelled"
    with pytest.raises(media.MediaCancelled):
        media.compress_media(synthetic_audio, output, cancelled=lambda: True)
    assert not list((output / "media").glob("*.partial*"))

    with pytest.raises(media.MediaError) as error:
        media.compress_media(tmp_path / "missing.wav", tmp_path / "failed")
    assert error.value.code == "source_not_found"
    assert error.value.action


def test_missing_ffprobe_is_structured_and_actionable(synthetic_audio: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media.shutil, "which", lambda _name: None)
    monkeypatch.delenv("FFPROBE", raising=False)
    with pytest.raises(media.MediaError) as error:
        media.probe_media(synthetic_audio)
    assert error.value.code == "missing_executable"
    assert "Install FFmpeg" in error.value.action


def test_missing_ffmpeg_is_structured_and_actionable(synthetic_audio: Path, monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    monkeypatch.setattr(media.shutil, "which", lambda name: FFPROBE if name == "ffprobe" else None)
    monkeypatch.delenv("FFMPEG", raising=False)
    with pytest.raises(media.MediaError) as error:
        media.compress_media(synthetic_audio, tmp_path / "package")
    assert error.value.code == "missing_executable"
    assert "Install FFmpeg" in error.value.action
