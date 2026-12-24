"""Meeting-wide speech processing for composite recordings."""

from __future__ import annotations
import json
import math
import wave
from contextlib import ExitStack
from .config import resolve_config
from pathlib import Path
from .archive import _atomic, _read, _sha
from .pipeline import (
    PipelineFailure,
    CPUApprovalRequired,
    _fingerprint,
    _catalog,
    _finish_terminology,
    _terminology_instance,
)


def _project(segments, parts):
    out = [[] for _ in parts]

    def owner(seg, start):
        pid = seg.get("part_id")
        if pid:
            for i, p in enumerate(parts):
                if p["part_id"] == pid:
                    return i
        if isinstance(start, (int, float)):
            for i, p in enumerate(parts):
                if (
                    p["offset_seconds"]
                    <= start
                    < p["offset_seconds"] + p["duration_seconds"]
                ):
                    return i
            if start >= parts[-1]["offset_seconds"] + parts[-1]["duration_seconds"]:
                return len(parts) - 1
        return None

    previous_i = 0
    for raw in segments:
        seg = dict(raw)
        start, end = seg.get("start"), seg.get("end")
        i = owner(seg, start)
        if i is None:
            # Place untimed material near the preceding result, otherwise first.
            i = previous_i
        previous_i = i
        p = parts[i]
        a = p["offset_seconds"]
        b = a + p["duration_seconds"]
        row = dict(seg)
        row.update(part_id=p["part_id"], speaker_scope="meeting")
        if isinstance(start, (int, float)):
            row.update(global_start=start, start=max(0.0, start - a))
        if isinstance(end, (int, float)):
            row.update(global_end=end, end=max(0.0, min(end, b) - a))
        words = seg.get("words")
        if isinstance(words, list):
            mapped = []
            for w in words:
                w = dict(w)
                ws, we = w.get("start"), w.get("end")
                if not isinstance(ws, (int, float)) or not isinstance(we, (int, float)):
                    mapped.append(w)
                    continue
                spans = []
                for part in parts:
                    pa = part["offset_seconds"]
                    pb = pa + part["duration_seconds"]
                    lo, hi = max(ws, pa), min(we, pb)
                    if hi > lo:
                        spans.append(
                            {
                                "part_id": part["part_id"],
                                "local_start": lo - pa,
                                "local_end": hi - pa,
                            }
                        )
                if spans:
                    w.update(global_start=ws, global_end=we, media_spans=spans)
                    if p["part_id"] in [x["part_id"] for x in spans]:
                        w["start"] = max(0.0, ws - a)
                        w["end"] = max(0.0, min(we, b) - a)
                    else:
                        w["start"] = w["end"] = None
                mapped.append(w)
            row["words"] = mapped
        out[i].append(row)
    return out


def _source(folder, manifest):
    media = manifest.get("media", {})
    rel = Path(media.get("path") or "")
    path = folder / rel
    root = folder / "media"
    if (
        not media.get("present")
        or rel.is_absolute()
        or ".." in rel.parts
        or root.is_symlink()
        or path.is_symlink()
        or not path.is_file()
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise PipelineFailure(
            "prepare_audio",
            {
                "code": "part_audio_unavailable",
                "details": "Source audio is missing or outside the part package.",
            },
        )
    return path


def _import_copy(folder, part):
    """Recognize only the private, uncompressed import left by a previous attempt."""
    name = part["source"].get("filename")
    if not name or Path(name).name != name or name in {".", ".."}:
        return None
    root = folder / "media"
    copy = root / name
    current = folder / (part["media"].get("path") or "")
    if (
        not part["media"].get("present")
        or root.is_symlink()
        or copy.is_symlink()
        or copy.resolve() == current.resolve()
        or not copy.is_file()
        or not copy.resolve().is_relative_to(root.resolve())
        or not current.is_file()
        or not current.resolve().is_relative_to(root.resolve())
    ):
        return None
    return copy if _sha(copy) == part["source"]["sha256"] else None


def _timeline(nested, refs):
    offset = 0.0
    parts = []
    for ref in refs:
        part = nested.get(ref["part_id"])
        source = part["source"]
        duration = (source.get("metadata") or {}).get("duration_seconds")
        if (
            not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
        ):
            return []
        parts.append(
            {
                "part_id": ref["part_id"],
                "sha256": source["sha256"],
                "offset_seconds": offset,
                "duration_seconds": duration,
            }
        )
        offset += duration
    return parts


def _assemble(archive, rid, refs, options, fp, execution):
    """Review is scoped to the child recording. A resume keeps accepted edits."""
    nested = archive.part_archive(rid)
    config = resolve_config(
        archive.root, config_values=(options.get("_runtime_config") or {}).get("values")
    )
    glossary_root = options.get("_preparation_cache_root") or archive.root
    engine = _terminology_instance(nested, glossary_root)
    waiting = False
    for ref in refs:
        pid = ref["part_id"]
        if engine:
            state, _ = _finish_terminology(
                nested, config, pid, options, engine, prepare=True
            )
            waiting |= state != "ready"
        child = nested.get(pid)
        ref["stages"] = child["stages"]
        ref["status"] = (
            "awaiting_terminology"
            if child["stages"]["pipeline"]["status"] == "awaiting_terminology"
            else "ready"
        )
    parent = archive.update(rid, parts=refs)
    if not waiting:
        parent = archive.assemble_parts(rid, execution=execution)
    stages = dict(parent["stages"])
    status = "awaiting_terminology" if waiting else "awaiting_summary"
    stages["pipeline"] = {"status": status, "fingerprint": fp}
    stages["job"] = {"status": status}
    if engine:
        stages["terminology"] = {
            "status": "awaiting_terminology" if waiting else "ready",
            "transcript_revision": parent["transcript_revision"],
        }
    if not waiting:
        stages.update(
            media={"status": "ready"},
            composite_assembly={"status": "ready", "fingerprint": fp},
        )
    current = archive.update(rid, stages=stages)
    _catalog(config).rebuild()
    return dict(
        recording_id=rid,
        status=status,
        manifest=current,
        parts=refs,
        execution=execution,
        transcript_revision=current["transcript_revision"],
        summary_status=stages["summary"]["status"],
        next_action="resolve_terminology" if waiting else "publish_summary",
    )


def prepare_composite(
    archive,
    recording_id,
    options,
    progress,
    cancelled,
    *,
    stage_runner=None,
    media_ops=None,
):
    """The meeting owns inference. Only media prep and draft ASR run per source."""
    from . import media
    from .pipeline import prepare_recording
    from .composite_audio import concatenate_pcm
    from .diarization import POLICY_VERSION
    from .speech_pipeline import run_speech

    rid = recording_id
    ops = media_ops or {}
    emit = progress or (lambda event: None)
    cancel = cancelled or (lambda: False)
    parent = archive.get(rid)
    refs = [dict(r) for r in parent.get("parts", [])]
    if len(refs) < 2 or any(not r.get("part_id") for r in refs):
        raise PipelineFailure(
            "parts",
            {
                "code": "invalid_composite",
                "details": "Expected at least two ordered parts.",
            },
        )
    nested = archive.part_archive(rid)
    work = archive.directory(rid) / "work"
    source_ids = [
        (r["part_id"], nested.get(r["part_id"])["source"]["sha256"]) for r in refs
    ]
    fp = _fingerprint(
        json.dumps(source_ids),
        "joint-speech",
        {
            k: v
            for k, v in options.items()
            if k not in {"reprocess", "cpu_approved_stages", "_preparation_cache_root"}
        },
        config_hash=POLICY_VERSION,
    )
    saved = parent["stages"].get("pipeline", {})
    draft = bool(options.get("_preliminary_asr"))

    def check():
        if cancel():
            raise PipelineFailure(
                "cancelled",
                {"code": "cancelled", "details": "Job cancellation requested."},
            )

    check()
    if not draft and saved.get("fingerprint") == fp and not options.get("reprocess"):
        if saved.get("status") == "awaiting_terminology":
            ex = _read(work / "checkpoints" / "joint_execution.json", {})
            return _assemble(archive, rid, refs, options, fp, ex)
        if saved.get("status") in {"ready", "awaiting_summary"} and parent["stages"][
            "transcript"
        ]["status"] in {"ready", "empty"}:
            return dict(
                recording_id=rid,
                status="awaiting_summary",
                manifest=parent,
                parts=refs,
                transcript_revision=parent["transcript_revision"],
                summary_status=parent["stages"]["summary"]["status"],
                reused_completed_pipeline=True,
            )

    def speech_for(parts, path):
        identity = _fingerprint(
            "pcm16k-v1",
            "timeline",
            {"parts": parts, "audio_options": options.get("audio_options")},
        )
        return run_speech(
            archive,
            rid,
            path,
            options,
            source_sha=identity,
            parts=parts,
            stage_runner=stage_runner,
            progress=emit,
            cancelled=cancel,
        )

    def part_failure(index, stage, exc):
        ref = refs[index]
        err = dict(getattr(exc, "error", {}) or {})
        err.setdefault("code", getattr(exc, "code", "part_failed"))
        cause = err.get("details") or str(exc) or type(exc).__name__
        err.update(
            part_id=ref["part_id"],
            part_index=index + 1,
            part_count=len(refs),
            cause=cause,
            details=cause if draft else f"Part {index + 1} of {len(refs)}: {cause}",
        )
        ref.update(
            status="cancelled" if err["code"] == "cancelled" else "failed", error=err
        )
        archive.update(rid, parts=refs)
        raise PipelineFailure(getattr(exc, "stage", stage), err) from exc

    parts = _timeline(nested, refs)
    speech = None
    if not draft and parts and (work / "checkpoints" / "asr.json").is_file():
        try:
            speech = speech_for(parts, None)
        except PipelineFailure as exc:
            if exc.error.get("code") != "checkpoint_unavailable":
                raise

    if speech is None:
        paths = []
        for i, ref in enumerate(refs):
            pid = ref["part_id"]
            folder = nested.directory(pid)
            part = nested.get(pid)

            def report(event, part_id=pid, part_index=i + 1):
                emit(
                    {
                        **event,
                        "part_id": part_id,
                        "part_index": part_index,
                        "part_count": len(refs),
                    }
                )

            stage = "prepare_audio"
            try:
                check()
                if draft:
                    prepare_recording(
                        nested.root,
                        pid,
                        options,
                        report,
                        cancel,
                        stage_runner=stage_runner,
                        media_ops=media_ops,
                    )
                    ref["status"] = "preliminary_ready"
                    archive.update(rid, parts=refs)
                    continue
                source = _source(folder, part)
                source = _import_copy(folder, part) or source
                probe = part["source"].get("metadata") or {}
                if not probe.get("duration_seconds"):
                    probe = ops.get("probe_media", media.probe_media)(source)
                    nested.set_metadata(pid, probe)
                duration = float(probe["duration_seconds"])
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("Invalid source duration")
                audio = ops.get("prepare_audio", media.prepare_audio)(
                    source, folder / "work" / "audio", progress=report, cancelled=cancel
                )
                path = Path(audio["path"])
                with wave.open(str(path), "rb") as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (
                        1,
                        2,
                        16000,
                    ) or not wav.getnframes():
                        raise ValueError("Expected non-empty PCM 16 kHz mono")
                    if wav.getnframes() / 16000 > duration + 0.25:
                        raise ValueError("Audio exceeds part duration")
                paths.append(path)
                stages = dict(part["stages"])
                if stages.get("compression", {}).get("status") != "ready":
                    stage = "extract_frames"
                    frames = {"status": "not_applicable", "frames": []}
                    with ExitStack() as stack:
                        media_kwargs = {"progress": report, "cancelled": cancel}
                        if probe.get("kind") == "video":
                            default_extract = ops.get("extract_frames", media.extract_frames) is media.extract_frames
                            default_compress = ops.get("compress_media", media.compress_media) is media.compress_media
                            if default_extract and default_compress:
                                from .frame_encode import FrameEncoder
                                encoder = stack.enter_context(FrameEncoder(folder))
                                media_kwargs["_encoder"] = encoder
                            frames = ops.get("extract_frames", media.extract_frames)(
                                source, folder, **media_kwargs
                            )
                            if not (folder / "frames.json").exists():
                                _atomic(folder / "frames.json", frames)
                        stage = "compress_media"
                        compressed = ops.get("compress_media", media.compress_media)(
                            source, folder, **media_kwargs
                        )
                    nested.publish_media(pid, compressed)
                    stages.update(
                        frames={"status": frames["status"]},
                        media={"status": "ready"},
                        compression={"status": "ready"},
                    )
                stages["prepare_audio"] = {"status": "ready"}
                nested.update(pid, stages=stages)
                ref.update(status="media_ready", stages=stages)
                ref.pop("error", None)
                archive.update(rid, parts=refs)
                report({"phase": "part_complete", "status": "media_ready"})
            except CPUApprovalRequired:
                raise
            except Exception as exc:
                part_failure(i, stage, exc)
        if draft:
            archive.update(
                rid,
                parts=refs,
                stages={
                    **parent["stages"],
                    "pipeline": {"status": "preliminary_ready"},
                },
            )
            return dict(recording_id=rid, status="preliminary_ready", parts=refs)
        check()
        parts = _timeline(nested, refs)
        if not parts:
            raise PipelineFailure(
                "prepare_audio",
                {"code": "invalid_timeline", "details": "Missing part duration"},
            )
        joint = work / "composite" / "meeting.wav"
        try:
            concatenate_pcm(
                paths, joint, [p["duration_seconds"] for p in parts], cancelled=cancel
            )
            check()
            speech = speech_for(parts, joint)
        except (CPUApprovalRequired, PipelineFailure):
            raise
        except Exception as exc:
            raise PipelineFailure(
                "prepare_audio",
                {
                    "code": "cancelled" if cancel() else "joint_audio_failed",
                    "details": str(exc) or type(exc).__name__,
                },
            ) from exc
        finally:
            joint.unlink(missing_ok=True)
            for ref, path in zip(refs, paths):
                temp = nested.directory(ref["part_id"]) / "work" / "audio"
                if path.resolve().is_relative_to(temp.resolve()):
                    path.unlink(missing_ok=True)
    check()
    execution = speech["execution"]
    _atomic(work / "checkpoints" / "joint_execution.json", execution)
    for ref, rows in zip(refs, _project(speech["segments"], parts)):
        pid = ref["part_id"]
        child = nested.get(pid)
        segs = _read(nested.directory(pid) / "transcript.json", {}).get("segments")
        if child["stages"].get("pipeline", {}).get("fingerprint") != fp or rows != segs:
            nested.write_transcript(
                pid,
                rows,
                execution=execution,
                expected_revision=child["transcript_revision"],
            )
        st = nested.get(pid)["stages"]
        st.update(
            pipeline={"status": "awaiting_summary", "fingerprint": fp},
            job={"status": "awaiting_summary"},
        )
        nested.update(pid, stages=st, language=speech.get("language"))
        ref.pop("error", None)
    result = _assemble(archive, rid, refs, options, fp, execution)
    for ref in refs:
        pid = ref["part_id"]
        copy = _import_copy(nested.directory(pid), nested.get(pid))
        if copy is not None:
            copy.unlink(missing_ok=True)
    return result
