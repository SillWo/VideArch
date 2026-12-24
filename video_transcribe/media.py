"""Portable probing, frame extraction and compact media preparation.

This module deliberately has no OCR, model, UI, or desktop dependencies. FFmpeg
tools and image/video decoders are loaded only when the corresponding operation
is requested.
"""

from __future__ import annotations

import datetime as _datetime
import hashlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable


Progress = Callable[[dict[str, Any]], Any] | None
Cancelled = Callable[[], bool] | None
_LOGGER = logging.getLogger(__name__)


class MediaError(RuntimeError):
    """Actionable media operation failure."""

    def __init__(self, message: str, *, code: str = "media_error", action: str | None = None):
        super().__init__(message)
        self.code = code
        self.action = action

    def as_dict(self) -> dict[str, str]:
        result = {"code": self.code, "message": str(self)}
        if self.action:
            result["action"] = self.action
        return result


class MediaCancelled(MediaError):
    def __init__(self, message: str = "Media operation was cancelled."):
        super().__init__(message, code="cancelled")


def _tool(name: str) -> str:
    env_name = name.upper()
    configured = os.environ.get(env_name)
    candidate = configured or shutil.which(name)
    if not candidate:
        raise MediaError(f"{name} executable was not found.", code="missing_executable",
                         action=f"Install FFmpeg (including {name}) or set {env_name} to its path.")
    return candidate


def _run_json(args: list[str], *, source: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", check=False)
    except OSError as exc:
        raise MediaError(f"Could not run {Path(args[0]).name}: {exc}", code="executable_error",
                         action="Check the FFmpeg installation and executable permissions.") from exc
    if completed.returncode:
        detail = completed.stderr.strip()[-1500:]
        raise MediaError(f"Could not inspect media file {source}: {detail or 'ffprobe failed'}",
                         code="probe_failed", action="Check that the file exists and is a readable media file.")
    try:
        return json.loads(completed.stdout)
    except (ValueError, TypeError) as exc:
        raise MediaError("ffprobe returned invalid JSON.", code="probe_failed") from exc


def _parse_timestamp(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip().replace("Z", "+00:00")
    try:
        parsed = _datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed.isoformat()


def _probe(source: Path) -> dict[str, Any]:
    if not source.is_file():
        raise MediaError(f"Media source does not exist or is not a file: {source}", code="source_not_found",
                         action="Provide an existing local audio or video file.")
    ffprobe = _tool("ffprobe")
    raw = _run_json([ffprobe, "-v", "error", "-show_format", "-show_streams",
                     "-of", "json", str(source)], source=source)
    streams = raw.get("streams") or []
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    kind = "video" if videos else "audio" if audio else "unknown"
    fmt = raw.get("format") or {}
    duration = _number(fmt.get("duration"))
    if duration is None:
        stream_durations = [_number(s.get("duration")) for s in streams]
        stream_durations = [value for value in stream_durations if value is not None and value >= 0]
        duration = max(stream_durations) if stream_durations else None
    duration = duration if duration is not None and math.isfinite(duration) and duration >= 0 else None
    video = videos[0] if videos else {}
    candidates: list[dict[str, str]] = []
    for metadata, source_name in ((fmt.get("tags") or {}, "format"),
                                  *((s.get("tags") or {}, f"stream:{s.get('index')}") for s in streams)):
        for key, value in metadata.items():
            if key.lower() in {"creation_time", "date", "date_recorded", "recorded_date"}:
                raw_value = str(value)
                parsed = _parse_timestamp(raw_value)
                if parsed:
                    candidates.append({"value": parsed, "provenance": "ffprobe", "source": source_name,
                                       "field": key, "raw_value": raw_value,
                                       "timezone_known": _datetime.datetime.fromisoformat(parsed).tzinfo is not None})
    # st_birthtime is the platform's explicit creation/birth time. Never use st_ctime,
    # which is metadata-change time on Unix and is not recording creation.
    try:
        stat = source.stat()
        birth = getattr(stat, "st_birthtime", None)
        if birth is not None:
            candidates.append({"value": _datetime.datetime.fromtimestamp(
                birth, tz=_datetime.timezone.utc).isoformat(), "provenance": "filesystem_birthtime",
                "source": "filesystem", "field": "st_birthtime"})
    except OSError:
        pass
    stream_starts = [_number(s.get("start_time")) for s in streams]
    stream_starts = [value for value in stream_starts if value is not None]
    media_origin = min(stream_starts) if stream_starts else (_number(fmt.get("start_time")) or 0.0)
    return {"kind": kind, "duration_seconds": duration,
            "width": int(video["width"]) if video.get("width") else None,
            "height": int(video["height"]) if video.get("height") else None,
            "streams": streams, "date_candidates": candidates,
            "start_time_seconds": _number(fmt.get("start_time")),
            "media_origin_seconds": media_origin}


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def probe_media(source: str | os.PathLike[str]) -> dict[str, Any]:
    """Return stream, duration, dimension and trustworthy date metadata."""
    return _probe(Path(source).expanduser().resolve())


def _check_cancel(cancelled: Cancelled) -> None:
    if cancelled and cancelled():
        raise MediaCancelled()


def _progress(progress: Progress, **payload: Any) -> None:
    if progress:
        progress(payload)


def _stop_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=1.5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _process_controller():
    """Use the shared portable process-tree owner when available."""
    try:
        from services.job_processes import JobProcessController
        return JobProcessController()
    except ImportError:
        return None


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _publish_frames(staging: Path, destination: Path, manifest_path: Path,
                    manifest: dict[str, Any]) -> None:
    """Keep the old frame directory until the atomic manifest commit succeeds."""
    directory_backup = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.old")
    directory_saved = False
    staging_installed = False
    try:
        if destination.exists():
            os.replace(destination, directory_backup)
            directory_saved = True
        os.replace(staging, destination)
        staging_installed = True
        _atomic_json(manifest_path, manifest)
    except Exception as publication_error:
        try:
            if staging_installed:
                os.replace(destination, staging)
                staging_installed = False
            if directory_saved and not destination.exists():
                os.replace(directory_backup, destination)
                directory_saved = False
        except Exception as restore_error:
            # Keep any backup that could not be restored for manual recovery.
            raise MediaError(
                f"Frame publication failed and the previous frame set could not be fully restored: {restore_error}",
                code="publication_rollback_failed",
                action="Preserve the .old frame backup directory and restore the previous frames/ directory.",
            ) from publication_error
        raise
    if directory_saved:
        shutil.rmtree(directory_backup, ignore_errors=True)


def extract_frames(source: str | os.PathLike[str], output_dir: str | os.PathLike[str], *,
                   sample_seconds: float = 1.0, checkpoint_seconds: float = 30.0,
                   progress: Progress = None, cancelled: Cancelled = None,
                   _encoder: Any = None) -> dict[str, Any]:
    """Select native-resolution frames by change and periodic checkpoints."""
    if sample_seconds <= 0 or checkpoint_seconds <= 0:
        raise ValueError("sample_seconds and checkpoint_seconds must be positive")
    source_path = Path(source).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    probe = _probe(source_path)
    if probe["kind"] != "video":
        return {"frames": [], "coverage": {"status": "not_applicable", "reason": "audio_only",
                                              "sample_seconds": sample_seconds,
                                              "limitations": "Audio-only recordings have no screen frames."},
                "status": "not_applicable"}
    duration = probe["duration_seconds"] or 0.0
    try:
        import av
        from PIL import Image
        from .frame_selector import make_selector
    except ImportError as exc:
        raise MediaError("Frame extraction requires PyAV and Pillow.", code="missing_decoder",
                         action="Install PyAV and Pillow in the active Python environment.") from exc

    root.mkdir(parents=True, exist_ok=True)
    frames_target = root / "frames"
    staging = root / f".frames-{uuid.uuid4().hex}.tmp"
    selected: list[dict[str, Any]] = []
    decoded_frame_count = 0
    sampled_candidate_times: list[float] = []
    selector = make_selector(sample_seconds, checkpoint_seconds)
    staging.mkdir()
    origin: float | None = None
    last_frame = None
    last_time = 0.0
    container = None
    try:
        container = av.open(str(source_path))
        video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
        if video_stream is None:
            return {"frames": [], "coverage": {"status": "not_applicable", "reason": "no_video_stream",
                                                  "sample_seconds": sample_seconds}, "status": "not_applicable"}
        video_stream.thread_type = "AUTO"
        frame_encoder = _encoder
        sample_aspect_ratio = getattr(video_stream, "sample_aspect_ratio", None)
        if sample_aspect_ratio is not None and float(sample_aspect_ratio) != 1.0:
            frame_encoder = None
        starts = [float(s.start_time * s.time_base) for s in container.streams
                  if s.start_time is not None and s.time_base is not None]
        origin = min(starts) if starts else (probe.get("start_time_seconds") or 0.0)

        def save_frame(frame: Any, timestamp: float, reason: str, image: Any = None) -> dict[str, Any]:
            if image is None:
                image = frame.to_image()
            index = len(selected) + 1
            name = f"{index:06d}.jpg"
            path = staging / name
            image.save(path, format="JPEG", quality=90, optimize=True)
            item = {"id": index, "start": max(0.0, timestamp), "end": max(0.0, timestamp),
                    "path": f"frames/{name}", "width": image.width, "height": image.height,
                    "reason": reason}
            selected.append(item)
            return item

        _check_cancel(cancelled)
        next_cancel_check = time.monotonic() + 0.2
        last_progress = None
        for frame in container.decode(video=0):
            now = time.monotonic()
            if now >= next_cancel_check:
                _check_cancel(cancelled)
                next_cancel_check = now + 0.2
            if frame.pts is None or frame.time is None:
                continue
            timestamp = max(0.0, float(frame.time) - origin)
            last_frame, last_time = frame, timestamp
            decoded_frame_count += 1
            if progress is not None and (last_progress is None or now - last_progress >= 0.5):
                _progress(progress, phase="extract_frames", processed_seconds=timestamp,
                          duration_seconds=duration, frames_selected=len(selected))
                last_progress = now
            if frame_encoder is not None:
                frame_encoder.feed(frame, origin)
            if not selector.sample(timestamp):
                continue
            sampled_candidate_times.append(timestamp)
            native_image = frame.to_image()
            thumb = native_image.convert("L").resize((160, 90), Image.Resampling.BILINEAR)
            reason = selector.select(timestamp, thumb.tobytes())
            if reason:
                save_frame(frame, timestamp, reason, native_image)
            del native_image, thumb
        if decoded_frame_count == 0:
            raise MediaError(
                "The video stream decoded no frames with usable presentation timestamps.",
                code="no_usable_video_frames",
                action="Check the video timestamps or provide a playable video with valid frame timing.",
            )
        if frame_encoder is not None:
            frame_encoder.finish()
        container.close()
        final_reason = selector.finish(last_time)
        if last_frame is not None:
            if final_reason == "last":
                save_frame(last_frame, last_time, "last")
            elif final_reason == "append" and selected and "last" not in selected[-1]["reason"].split("+"):
                selected[-1]["reason"] += "+last"
        selected.sort(key=lambda item: (item["start"], item["id"]))
        for index, item in enumerate(selected):
            item["id"] = index + 1
            item["end"] = selected[index + 1]["start"] if index + 1 < len(selected) else max(
                item["start"], duration or last_time)
        coverage = {"status": "available", "duration_seconds": duration or last_time,
                    "decoded_frame_count": decoded_frame_count, "sampled_frame_count": len(selected),
                    "sample_seconds": sample_seconds, "checkpoint_seconds": checkpoint_seconds,
                    "change_detection": {"thumbnail_width": 160, "thumbnail_height": 90,
                                         "mean_grayscale_delta_threshold": 0.035,
                                         "changed_pixel_delta_threshold": 24,
                                         "changed_pixel_fraction_threshold": 0.06},
                    "sampled_candidate_timestamps": [round(x, 6) for x in sampled_candidate_times],
                    "selected_timestamps": [round(item["start"], 6) for item in selected],
                    "limitations": (f"Pixel-change detection examines one decoded frame at each {sample_seconds:g}s sampling step; "
                                   "brief visual events between samples may be missed. Sampling is not OCR or scene understanding.")}
        manifest = {"schema_version": 1, "frames": selected, "coverage": coverage}
        _check_cancel(cancelled)
        _publish_frames(staging, frames_target, root / "frames.json", manifest)
        _progress(progress, phase="extract_frames", processed_seconds=duration or last_time,
                  duration_seconds=duration, frames_selected=len(selected), status="complete")
        return {"frames": selected, "coverage": coverage, "status": "available"}
    except MediaCancelled:
        raise
    except MediaError:
        raise
    except Exception as exc:
        raise MediaError(f"Frame extraction failed: {exc}", code="frame_extraction_failed") from exc
    finally:
        if container is not None:
            container.close()
        shutil.rmtree(staging, ignore_errors=True)


def prepare_audio(source: str | os.PathLike[str], workdir: str | os.PathLike[str], *,
                  progress: Progress = None, cancelled: Cancelled = None) -> dict[str, Any]:
    """Prepare one PCM 16 kHz mono WAV on the recording's timeline.

    Audio starting after the recording origin receives leading silence so its
    WAV sample positions continue to match video frame timestamps.
    """
    source_path = Path(source).expanduser().resolve()
    root = Path(workdir).expanduser().resolve()
    info = _probe(source_path)
    audio_streams = [stream for stream in info["streams"] if stream.get("codec_type") == "audio"]
    if not audio_streams:
        raise MediaError("Source contains no audio stream.", code="no_audio_stream")
    origin = info.get("start_time_seconds")
    if origin is None:
        origin = info.get("media_origin_seconds") or 0.0
    first_audio = _number(audio_streams[0].get("start_time"))
    if first_audio is None:
        first_audio = origin
    offset = max(0.0, first_audio - origin)

    # Already-normalized WAV input can be handed to the caller unchanged.
    stream = audio_streams[0]
    if (source_path.suffix.lower() == ".wav" and stream.get("codec_name") == "pcm_s16le"
            and str(stream.get("sample_rate")) == "16000" and int(stream.get("channels") or 0) == 1
            and offset <= 0.001):
        return {"path": str(source_path), "duration_seconds": info["duration_seconds"],
                "timeline_origin_seconds": origin, "audio_offset_seconds": 0.0}

    _tool("ffmpeg")
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "audio_16k_mono.wav"
    if destination.resolve() == source_path:
        destination = root / f"audio_16k_mono_{hashlib.sha256(str(source_path).encode()).hexdigest()[:10]}.wav"
    staging = root / f".{uuid.uuid4().hex}.partial.wav"
    args = [_tool("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-copyts", "-start_at_zero",
            "-i", str(source_path), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", str(staging)]
    try:
        _run_ffmpeg(args, progress=progress, cancelled=cancelled, duration=info["duration_seconds"],
                    phase="prepare_audio")
        _check_cancel(cancelled)
        output = _probe(staging)
        output_audio = [item for item in output["streams"] if item.get("codec_type") == "audio"]
        if (output["kind"] != "audio" or len(output_audio) != 1
                or output_audio[0].get("codec_name") != "pcm_s16le"
                or str(output_audio[0].get("sample_rate")) != "16000"
                or int(output_audio[0].get("channels") or 0) != 1):
            raise MediaError("Prepared audio is not PCM 16 kHz mono WAV.", code="validation_failed")
        expected_duration = info.get("duration_seconds")
        actual_duration = output.get("duration_seconds")
        if expected_duration is not None and (actual_duration is None or
                abs(actual_duration - expected_duration) > max(0.2, expected_duration * 0.002)):
            raise MediaError("Prepared audio duration does not cover the source timeline.",
                             code="validation_failed")
        _check_cancel(cancelled)
        os.replace(staging, destination)
        _progress(progress, phase="prepare_audio", status="complete", duration_seconds=actual_duration)
        return {"path": str(destination), "duration_seconds": actual_duration,
                "timeline_origin_seconds": origin, "audio_offset_seconds": offset}
    except Exception:
        staging.unlink(missing_ok=True)
        raise


def _run_ffmpeg(args: list[str], *, progress: Progress, cancelled: Cancelled,
                duration: float | None, phase: str = "compress_media") -> None:
    # A seekable file prevents verbose FFmpeg output from filling a pipe and
    # deadlocking a long transcode. Errors read below are limited to the tail.
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    args = [args[0], "-loglevel", "error", "-nostats", *args[1:]]
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                              "stderr": stderr_file}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    owner = _process_controller()
    try:
        process = subprocess.Popen(args, **kwargs)
    except OSError as exc:
        stderr_file.close()
        raise MediaError(f"Could not start FFmpeg: {exc}", code="executable_error",
                         action="Check the FFmpeg installation and executable permissions.") from exc
    try:
        if owner is not None:
            owner.register(process)
        while process.poll() is None:
            if cancelled and cancelled():
                if owner is not None:
                    owner.cancel()
                else:
                    _stop_process(process)
                raise MediaCancelled()
            _progress(progress, phase=phase, status="running", duration_seconds=duration)
            time.sleep(0.1)
        stderr_file.flush()
        stderr_file.seek(max(0, stderr_file.tell() - 8192))
        stderr = stderr_file.read().decode("utf-8", errors="replace")
        if process.returncode:
            raise MediaError(f"FFmpeg failed: {stderr.strip()[-1800:]}", code="ffmpeg_failed",
                             action="Check that the source uses a codec supported by this FFmpeg build.")
    finally:
        try:
            if process.poll() is None:
                if owner is not None:
                    owner.stop_owned()
                else:
                    _stop_process(process)
        finally:
            try:
                if owner is not None:
                    owner.unregister(process)
            finally:
                stderr_file.close()


def _probe_output(path: Path) -> dict[str, Any]:
    result = _probe(path)
    if result["kind"] not in {"audio", "video"}:
        raise MediaError("The converted file has no playable audio or video stream.", code="validation_failed")
    if not path.is_file() or path.stat().st_size <= 0:
        raise MediaError("FFmpeg produced an empty output file.", code="validation_failed")
    return result


def _stream_offsets(info: dict[str, Any], media_type: str) -> list[float]:
    all_starts = [_number(stream.get("start_time")) for stream in info["streams"]]
    all_starts = [value for value in all_starts if value is not None]
    origin = min(all_starts, default=0.0)
    return [value - origin for value in (_number(stream.get("start_time"))
            for stream in info["streams"] if stream.get("codec_type") == media_type)
            if value is not None]


def _validate_conversion(source_info: dict[str, Any], result: dict[str, Any], *,
                         converted_profile: bool = True) -> None:
    if result["kind"] != source_info["kind"]:
        raise MediaError("The converted file changed media kind.", code="validation_failed")
    source_duration = source_info.get("duration_seconds")
    output_duration = result.get("duration_seconds")
    if source_duration is not None:
        if output_duration is None or abs(source_duration - output_duration) > max(0.3, min(1.0, source_duration * 0.001)):
            raise MediaError("The converted file duration does not match the source.", code="validation_failed")
    source_audio_tracks = sum(1 for stream in source_info["streams"] if stream.get("codec_type") == "audio")
    output_audio_tracks = sum(1 for stream in result["streams"] if stream.get("codec_type") == "audio")
    if source_audio_tracks != output_audio_tracks:
        raise MediaError("The converted file did not preserve all audio tracks.", code="validation_failed")
    for media_type in ("audio", "video"):
        source_offsets = _stream_offsets(source_info, media_type)
        output_offsets = _stream_offsets(result, media_type)
        if len(source_offsets) == len(output_offsets) and any(
                abs(a - b) > 0.15 for a, b in zip(source_offsets, output_offsets)):
            raise MediaError(f"The converted file changed {media_type} stream start alignment.",
                             code="validation_failed")
    if converted_profile and source_info["kind"] == "video":
        width, height = result.get("width") or 0, result.get("height") or 0
        if not width or not height or max(width, height) > 960:
            raise MediaError("The converted video dimensions are invalid or exceed 960 pixels.",
                             code="validation_failed")


def compress_media(source: str | os.PathLike[str], output_dir: str | os.PathLike[str], *,
                   progress: Progress = None, cancelled: Cancelled = None,
                   _encoder: Any = None) -> dict[str, Any]:
    """Create and validate a smaller, playable Matroska artifact."""
    source_path = Path(source).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    info = _probe(source_path)
    if info["kind"] not in {"audio", "video"}:
        raise MediaError("Source contains no audio or video streams.", code="unsupported_media")
    ffmpeg = _tool("ffmpeg")
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    duration = info["duration_seconds"]
    source_size = source_path.stat().st_size
    ext = ".mkv" if info["kind"] == "video" else ".mka"
    stem = source_path.stem[:80] or "recording"
    target = media_dir / f"{stem}.compressed{ext}"
    if target.resolve() == source_path:
        target = media_dir / f"{stem}.{hashlib.sha256(str(source_path).encode()).hexdigest()[:10]}.compressed{ext}"
    staging = media_dir / f".{uuid.uuid4().hex}.partial{ext}"
    profile: dict[str, Any]
    mux_args = None
    if info["kind"] == "video":
        args = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(source_path), "-map", "0:v:0",
                "-map", "0:a?", "-map_metadata", "0", "-map_chapters", "0", "-c:v", "libx264",
                "-copyts", "-start_at_zero", "-preset", "medium", "-crf", "36", "-vf",
                "scale='if(gt(iw,ih),min(960,iw),-2)':'if(gt(iw,ih),-2,min(960,ih))',fps=8",
                "-fps_mode", "cfr", "-c:a", "libopus", "-b:a", "24k", "-ac", "1",
                "-max_muxing_queue_size", "2048",
                "-f", "matroska", str(staging)]
        encoded_path = getattr(_encoder, "path", None) if _encoder is not None else None
        encoder_complete = getattr(_encoder, "completed", True) if _encoder is not None else False
        if encoder_complete and encoded_path is not None and Path(encoded_path).is_file():
            encoder_offset = max(0.0, float(getattr(_encoder, "offset_seconds", 0.0)))
            mux_args = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(source_path),
                        "-itsoffset", str(encoder_offset), "-i", str(encoded_path),
                        "-map", "1:v:0", "-map", "0:a?",
                        "-map_metadata", "0", "-map_chapters", "0", "-c:v", "copy",
                        "-copyts", "-start_at_zero", "-c:a", "libopus", "-b:a", "24k", "-ac", "1",
                        "-max_muxing_queue_size", "2048", "-f", "matroska", str(staging)]
        profile = {"container": "matroska", "video_codec": "h264", "video_encoder": "libx264",
                   "crf": 36, "preset": "medium", "max_long_edge": 960, "fps": 8,
                   "audio_codec": "opus", "audio_bitrate_per_track": "24k", "channels_per_track": 1}
    else:
        args = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(source_path), "-map", "0:a",
                "-map_metadata", "0", "-copyts", "-start_at_zero", "-c:a", "libopus", "-b:a", "24k", "-ac", "1",
                "-f", "matroska", str(staging)]
        profile = {"container": "matroska", "audio_codec": "opus", "audio_bitrate_per_track": "24k",
                   "channels_per_track": 1}
    output_info = None
    try:
        if mux_args is not None:
            mux_callback_failed = False

            def mux_progress(payload: dict[str, Any]) -> None:
                nonlocal mux_callback_failed
                if progress:
                    try:
                        progress(payload)
                    except Exception:
                        mux_callback_failed = True
                        raise

            try:
                _run_ffmpeg(mux_args, progress=mux_progress, cancelled=cancelled, duration=duration)
                _check_cancel(cancelled)
                output_info = _probe_output(staging)
            except MediaError as exc:
                if isinstance(exc, MediaCancelled) or mux_callback_failed:
                    raise
                _check_cancel(cancelled)
                staging.unlink(missing_ok=True)
                _LOGGER.debug("Pre-encoded video mux failed (%s); retrying standard FFmpeg encoding.", exc.code)
                output_info = None
            if output_info is not None:
                try:
                    _validate_conversion(info, output_info,
                                         converted_profile=staging.stat().st_size < source_size)
                except MediaError as exc:
                    if exc.code != "validation_failed":
                        raise
                    _LOGGER.debug("Pre-encoded video mux failed validation (%s); retrying standard FFmpeg encoding.",
                                  exc.code)
                    staging.unlink(missing_ok=True)
                    output_info = None
        conversion_validation_error = None
        if output_info is None:
            _check_cancel(cancelled)
            _run_ffmpeg(args, progress=progress, cancelled=cancelled, duration=duration)
            _check_cancel(cancelled)
            output_info = _probe_output(staging)
            try:
                _validate_conversion(info, output_info, converted_profile=staging.stat().st_size < source_size)
            except MediaError as exc:
                if exc.code != "validation_failed":
                    raise
                conversion_validation_error = str(exc)[:240]
        _check_cancel(cancelled)
        # If conversion violates media invariants or expands, retain the exact
        # original bytes at an unambiguous safe destination path.
        if conversion_validation_error is not None or staging.stat().st_size >= source_size:
            hasher = hashlib.sha256()
            with source_path.open("rb") as source_file:
                for block in iter(lambda: source_file.read(1024 * 1024), b""):
                    hasher.update(block)
            digest = hasher.hexdigest()[:12]
            original = media_dir / f"{stem}.{digest}.original{source_path.suffix.lower()}"
            if original.resolve() == source_path:
                original = media_dir / f"{stem}.{digest}.copy{source_path.suffix.lower()}"
            copy_temp = media_dir / f".{uuid.uuid4().hex}.partial{source_path.suffix.lower()}"
            try:
                shutil.copy2(source_path, copy_temp)
                _check_cancel(cancelled)
                copied_info = _probe_output(copy_temp)
                _validate_conversion(info, copied_info, converted_profile=False)
                os.replace(copy_temp, original)
            finally:
                copy_temp.unlink(missing_ok=True)
            staging.unlink(missing_ok=True)
            published = original
            output_info = info
            status = "original_retained"
            reason = ("conversion_validation_failed" if conversion_validation_error is not None
                      else "encoded_copy_not_smaller")
            profile = {"container": "original", "reason": reason}
            if conversion_validation_error is not None:
                profile["validation_error"] = conversion_validation_error
        else:
            _check_cancel(cancelled)
            os.replace(staging, target)
            published = target
            status = "available"
        _progress(progress, phase="compress_media", status="complete", duration_seconds=output_info["duration_seconds"])
        return {"path": published.relative_to(root).as_posix(), "kind": info["kind"], "status": "available",
                "duration_seconds": output_info["duration_seconds"], "size_bytes": published.stat().st_size,
                "source_size_bytes": source_size, "profile": profile, "result": status,
                "timeline": {"source_media_origin_seconds": info["media_origin_seconds"],
                             "source_audio_start_offsets_seconds": _stream_offsets(info, "audio"),
                             "output_audio_start_offsets_seconds": _stream_offsets(output_info, "audio"),
                             "source_video_start_offsets_seconds": _stream_offsets(info, "video"),
                             "output_video_start_offsets_seconds": _stream_offsets(output_info, "video")}}
    except Exception:
        staging.unlink(missing_ok=True)
        raise
