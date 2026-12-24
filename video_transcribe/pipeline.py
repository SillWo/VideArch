"""Checkpointed recording preparation and model-stage orchestration."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import ExitStack
from pathlib import Path
from pathlib import PureWindowsPath
from typing import Any, Callable

from .archive import RecordingArchive, _atomic, _read
from .catalog import Catalog
from .config import resolve_config


def _catalog(config):
    env_model=os.environ.get("MEETING_EMBEDDING_MODEL") or os.environ.get("VT_MODEL_ROOT")
    model_path=None if env_model else config.model_dir/"multilingual-e5-small"/"onnx"
    return Catalog(config.root,embedding_model_path=model_path)


class CPUApprovalRequired(RuntimeError):
    def __init__(self, stage: str, error: dict):
        super().__init__(error.get("details") or "GPU execution is unavailable; explicit CPU approval is required.")
        self.stage, self.error = stage, error


class PipelineFailure(RuntimeError):
    def __init__(self, stage: str, error: dict):
        super().__init__(error.get("details") or f"{stage} failed")
        self.stage, self.error = stage, error


def _fingerprint(source_hash: str, stage: str, options: dict, upstream: str | None = None, config_hash: str = "") -> str:
    payload = json.dumps({"source_sha256": source_hash, "stage": stage, "options": options,
                          "upstream": upstream, "config_hash": config_hash}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _checkpoint(path: Path, fingerprint: str):
    data = _read(path)
    if isinstance(data, dict) and data.get("fingerprint") == fingerprint and isinstance(data.get("result"), dict):
        result = data["result"]
        if isinstance(result.get("segments"), list):
            return result
    return None


def _safe_artifact_file(folder: Path, relative: Any, *, required_prefix: str | None = None,
                        resolved_root: Path | None = None) -> bool:
    """Accept only existing, nonempty regular files contained in the package."""
    if not isinstance(relative, str) or not relative:
        return False
    native = Path(relative)
    windows = PureWindowsPath(relative)
    if (native.is_absolute() or windows.is_absolute() or windows.drive
            or any(part in {"", ".", ".."} for part in windows.parts)
            or "\\" in relative):
        return False
    parts = native.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return False
    if required_prefix is not None and (parts[0] != required_prefix or len(parts) < 2):
        return False
    try:
        root = resolved_root or folder.resolve(strict=True)
        candidate = root
        for part in parts:
            candidate = candidate / part
            if candidate.is_symlink():
                return False
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            return False
        return resolved.stat().st_size > 0
    except (OSError, RuntimeError, ValueError):
        return False


def _valid_frames_result(folder: Path, result: Any, *, default_extractor: bool = False) -> bool:
    """Validate frame paths; verify the native frames manifest for the built-in extractor."""
    if not isinstance(result, dict) or not isinstance(result.get("frames"), list):
        return False
    frames = result["frames"]
    if any(not isinstance(item, dict) for item in frames):
        return False
    coverage = result.get("coverage")
    if coverage is not None and not isinstance(coverage, dict):
        return False
    status = result.get("status")
    if status is not None and not isinstance(status, str):
        return False
    try:
        resolved_root = folder.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return False

    if default_extractor:
        if status != "available" or not frames or not isinstance(coverage, dict):
            return False
        if coverage.get("status") != "available":
            return False
        if any(not _safe_artifact_file(folder, item.get("path"), required_prefix="frames",
                                       resolved_root=resolved_root) for item in frames):
            return False
        if not _safe_artifact_file(folder, "frames.json", resolved_root=resolved_root):
            return False
        on_disk = _read(resolved_root / "frames.json", None)
        if not isinstance(on_disk, dict) or type(on_disk.get("schema_version")) is not int:
            return False
        if (on_disk.get("schema_version") != 1
                or not isinstance(on_disk.get("frames"), list)
                or not all(isinstance(item, dict) for item in on_disk["frames"])
                or not isinstance(on_disk.get("coverage"), dict)):
            return False
        return on_disk["frames"] == frames and on_disk["coverage"] == coverage

    for item in frames:
        if "path" in item and not _safe_artifact_file(
            folder, item["path"], resolved_root=resolved_root
        ):
            return False
    return True


def _set_stage_status(archive: RecordingArchive, recording_id: str, name: str,
                      status: str, **fields: Any) -> None:
    current = archive.get(recording_id)
    stages = dict(current.get("stages", {}))
    stages[name] = {"status": status, **fields}
    archive.update(recording_id, stages=stages)


def _terminology_instance(archive: RecordingArchive, glossary_root):
    """Return the optional terminology engine for this source archive."""
    from .terminology import Terminology
    engine = Terminology(archive.root)
    glossary = Terminology(glossary_root).get_glossary()
    if not glossary:
        return None
    if isinstance(glossary, dict) and int(glossary.get("revision", 0) or 0) <= 0:
        return None
    return engine


def _terminology_status(engine, recording_id):
    if engine is None:
        return "ready"
    value = engine.status(recording_id)
    if isinstance(value, dict):
        return str(value.get("status") or "pending")
    return str(value or "pending")


def _finish_terminology(archive, config, recording_id, options, engine, *, prepare=False):
    """Run or inspect the private stage and publish only its ready boundary."""
    if engine is None:
        return None
    root = options.get("_preparation_cache_root") or config.root
    glossary_root = Path(root).expanduser().resolve()
    state = _terminology_status(engine, recording_id)
    result = None
    if prepare:
        result = engine.prepare(recording_id, glossary_root=glossary_root)
        state = str(result.get("status") if isinstance(result, dict) else result or "pending")
    manifest = archive.get(recording_id)
    stages = dict(manifest.get("stages", {}))
    detail = dict(result) if isinstance(result, dict) else {}
    detail.pop("recording_id", None)
    stages["terminology"] = {**(stages.get("terminology") or {}), **detail, "status": state}
    if state == "ready":
        stages["pipeline"] = {**(stages.get("pipeline") or {}), "status": "awaiting_summary"}
    else:
        stages["pipeline"] = {**(stages.get("pipeline") or {}), "status": "awaiting_terminology"}
        stages["summary"] = {"status": "pending"}
    manifest = archive.update(recording_id, stages=stages)
    return state, manifest


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def prepare_recording(root: str | Path, recording_id: str, options: dict | None = None,
                      progress: Callable[[dict], Any] | None = None,
                      cancelled: Callable[[], bool] | None = None, *,
                      stage_runner=None, media_ops: dict | None = None) -> dict:
    """Prepare one recording; stage_runner/media_ops are explicit test seams."""
    from . import media
    from .diarization import POLICY_VERSION
    options = dict(options or {})
    runtime_config=options.get("_runtime_config") or {}
    frozen_config=bool(runtime_config)
    config_values=(runtime_config.get("values",runtime_config) if isinstance(runtime_config,dict) else {}) if frozen_config else None
    config_file=options.get("config_file") if not frozen_config else None
    config = resolve_config(root, config_file, config_values)
    archive = RecordingArchive(config.root)
    manifest = archive.get(recording_id)
    starting_transcript_revision = int(manifest.get("transcript_revision", 0))
    if isinstance(manifest.get("parts"), list) and not runtime_config:
        # A composite's child archives have their own roots, so freeze the
        # parent archive's effective model/runtime configuration before
        # delegating single-part work to them.
        frozen_values = dict(config.values)
        frozen_values.update(model_dir=str(config.model_dir), cache_dir=str(config.cache_dir),
                             runtime_root=str(frozen_values.get("runtime_root") or config.cache_dir / "runtimes"))
        runtime_config = {"config_file": str(config.config_file) if config.config_file else None,
                          "values": frozen_values, "model_dir": str(config.model_dir),
                          "cache_dir": str(config.cache_dir), "model_config": dict(config.values)}
        options["_runtime_config"] = runtime_config
    options.setdefault("_preparation_cache_root", str(config.root))
    # Composite speech is inferred once on the parent timeline.
    if isinstance(manifest.get("parts"), list):
        from .composite_pipeline import prepare_composite
        return prepare_composite(archive, recording_id, options, progress, cancelled,
                                 stage_runner=stage_runner, media_ops=media_ops)
    glossary_root = Path(options.get("_preparation_cache_root") or config.root).expanduser().resolve()
    terminology_engine = _terminology_instance(archive, glossary_root)
    if terminology_engine is not None:
        from .terminology import Terminology
        current = archive.get(recording_id)
        stages = dict(current.get("stages", {}))
        term_stage = stages.get("terminology", {})
        glossary_revision = int(Terminology(glossary_root).get_glossary().get("revision", 0))
        ready_for_current = (term_stage.get("status") == "ready" and
                             term_stage.get("transcript_revision") == current.get("transcript_revision") and
                             term_stage.get("glossary_revision") == glossary_revision)
        if not ready_for_current and term_stage.get("status") not in {"pending", "awaiting_terminology"}:
            stages["terminology"] = {**term_stage, "status": "pending",
                                      "transcript_revision": current.get("transcript_revision")}
            archive.update(recording_id, stages=stages)
    # A previous private preparation may already hold compatible completed
    # work. Copy its package outputs/checkpoints before deciding what to run.
    from .preparation import reuse_staged_part
    reuse_staged_part(config, manifest.get("source", {}).get("sha256"), archive, recording_id, options)
    manifest = archive.get(recording_id)
    folder = archive.directory(recording_id)
    rel = manifest.get("media", {}).get("path")
    media_present=bool(manifest.get("media", {}).get("present") and rel)
    source = folder.joinpath(*Path(rel).parts).resolve() if media_present else None
    media_present=bool(source and source.is_file() and source.is_relative_to(folder.resolve()))
    source_sha = str(manifest.get("source", {}).get("sha256") or "")
    if not source_sha:
        raise PipelineFailure("source", {"code":"source_identity_missing","details":"Manifest has no immutable source SHA-256 identity."})
    shared = {k:v for k,v in options.items() if k not in {"cpu_approved_stages","test_only","_runtime_config","reprocess","_frozen_model_config","_preparation_cache_root"}}
    config_bytes = b""
    frozen_model_config=options.get("_frozen_model_config") or (runtime_config.get("model_config") if isinstance(runtime_config,dict) else None)
    config_path = None if frozen_model_config else options.get("model_config") or config.config_file
    if isinstance(config_path, dict):
        config_bytes = json.dumps(config_path,sort_keys=True,default=str).encode()
    elif config_path:
        try: config_bytes = Path(config_path).expanduser().resolve().read_bytes()
        except OSError as exc: raise PipelineFailure("configuration", {"code":"configuration_invalid","details":str(exc)}) from exc
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if config_values:
        config_hash = hashlib.sha256((config_hash+json.dumps(config_values,sort_keys=True,ensure_ascii=False,default=str)).encode("utf-8")).hexdigest()
    if frozen_model_config:
        config_hash=hashlib.sha256((config_hash+json.dumps(frozen_model_config,sort_keys=True,ensure_ascii=False,default=str)).encode("utf-8")).hexdigest()
    pipeline_fp = _fingerprint(source_sha,"pipeline",shared,upstream=POLICY_VERSION,config_hash=config_hash)
    ready_stage=manifest.get("stages",{}).get("pipeline",{})
    if not options.get("reprocess") and ready_stage.get("fingerprint")==pipeline_fp and ready_stage.get("status") in {"awaiting_summary", "awaiting_terminology"}:
        engine = terminology_engine
        term_result = _finish_terminology(archive, config, recording_id, options, engine,
                                          prepare=engine is not None)
        if term_result and term_result[0] != "ready":
            return {"recording_id": recording_id, "status": "awaiting_terminology",
                    "manifest": term_result[1], "transcript_revision": term_result[1].get("transcript_revision"),
                    "next_action": "resolve_terminology", "reused_completed_pipeline": True}
        shutil.rmtree(folder/"work"/"audio",ignore_errors=True)
        _catalog(config).rebuild()
        from .preparation import register_prepared_part
        register_prepared_part(options.get("_preparation_cache_root") or config.root,
                               archive.root, recording_id, options)
        current=archive.get(recording_id)
        return {"recording_id":recording_id,"status":"awaiting_summary","manifest":current,
                "transcript_revision":current.get("transcript_revision"),"summary_status":current.get("stages",{}).get("summary",{}).get("status"),
                "reused_completed_pipeline":True}
    work = folder / "work"
    checkpoints = work / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    media_ops = media_ops or {}
    probe_media = media_ops.get("probe_media", media.probe_media)
    prepare_audio = media_ops.get("prepare_audio", getattr(media, "prepare_audio", None))
    extract_frames = media_ops.get("extract_frames", media.extract_frames)
    compress_media = media_ops.get("compress_media", media.compress_media)
    if prepare_audio is None:
        raise PipelineFailure("prepare_audio", {"code": "media_api_unavailable", "details": "video_transcribe.media.prepare_audio is unavailable; update the media module."})
    emit = progress or (lambda _event: None)
    check_cancel = cancelled or (lambda: False)
    if check_cancel():
        raise PipelineFailure("cancelled", {"code": "cancelled", "details": "Job cancellation requested."})
    if not media_present or manifest.get("stages",{}).get("compression",{}).get("status")=="ready":
        from .speech_pipeline import run_speech
        try:
            speech=run_speech(archive,recording_id,None,options,source_sha=source_sha,stage_runner=stage_runner,progress=emit,cancelled=check_cancel,preliminary=bool(options.get("_preliminary_asr")))
        except PipelineFailure as exc:
            if exc.error.get("code")!="checkpoint_unavailable": raise
            if not media_present:
                raise PipelineFailure("source",{"code":"source_unavailable","details":exc.error["details"],"required_stage":exc.stage}) from exc
        else:
            if options.get("_preliminary_asr"):
                return {"recording_id":recording_id,"status":"preliminary_ready","manifest":archive.get(recording_id),"execution":speech["execution"]}
            archive.write_transcript(recording_id,speech["segments"],execution=speech["execution"],expected_revision=starting_transcript_revision)
            stages=archive.get(recording_id)["stages"]
            stages["pipeline"]={"status":"awaiting_summary","fingerprint":pipeline_fp}
            if stages.get("summary",{}).get("status")!="stale":
                stages["summary"]={"status":"pending"}
            current=archive.update(recording_id,stages=stages)
            term=_finish_terminology(archive,config,recording_id,options,terminology_engine,prepare=True)
            if term:
                current=term[1]
            _catalog(config).rebuild()
            status=current["stages"]["pipeline"]["status"]
            return {"recording_id":recording_id,"status":status,"manifest":current,"execution":speech["execution"],
                    "transcript_revision":current["transcript_revision"],"summary_status":current["stages"]["summary"]["status"],
                    "reused_speech_checkpoints":True,
                    "next_action":"resolve_terminology" if status=="awaiting_terminology" else "publish_summary"}
    probe = probe_media(source)
    archive.set_metadata(recording_id, probe)
    normalize_fp = _fingerprint(source_sha,"prepare_audio",{k:v for k,v in shared.items() if k in {"language","threads","audio_options"}},config_hash=config_hash)
    normalized_checkpoint=checkpoints/"prepare_audio.json"
    prepared=_read(normalized_checkpoint,{})
    if prepared.get("fingerprint")==normalize_fp and isinstance(prepared.get("result"),dict) and Path(prepared["result"].get("path","-")).is_file():
        audio=prepared["result"]
        emit({"phase":"prepare_audio","status":"checkpoint_reused"})
    else:
        emit({"phase":"prepare_audio","status":"active"})
        active_manifest=archive.get(recording_id); active_stages=dict(active_manifest.get("stages",{})); active_stages["prepare_audio"]={"status":"active"}; archive.update(recording_id,stages=active_stages)
        try: audio=prepare_audio(source,work/"audio",progress=emit,cancelled=check_cancel)
        except Exception:
            failed_manifest=archive.get(recording_id); failed_stages=dict(failed_manifest.get("stages",{})); failed_stages["prepare_audio"]={"status":"failed"}; archive.update(recording_id,stages=failed_stages)
            raise
        _atomic(normalized_checkpoint,{"fingerprint":normalize_fp,"result":audio})
        active_manifest=archive.get(recording_id); active_stages=dict(active_manifest.get("stages",{})); active_stages["prepare_audio"]={"status":"ready","fingerprint":normalize_fp}; archive.update(recording_id,stages=active_stages)
        emit({"phase":"prepare_audio","status":"checkpoint_saved","checkpoint_path":str(normalized_checkpoint)})
    audio_path = Path(audio["path"]).expanduser().resolve()
    if not audio_path.is_file():
        raise PipelineFailure("prepare_audio", {"code": "invalid_audio_output", "details": "Audio preparation did not produce its declared WAV file."})
    from .speech_pipeline import run_speech
    speech = run_speech(archive, recording_id, audio_path, options, source_sha=source_sha,
                        stage_runner=stage_runner, progress=emit, cancelled=check_cancel,
                        preliminary=bool(options.get("_preliminary_asr")))
    segments = [dict(segment) for segment in speech["segments"]]
    execution = speech["execution"]
    final_language = speech.get("language")
    final_duration = speech.get("duration_seconds")
    if options.get("_preliminary_asr"):
        return {"recording_id": recording_id, "status": "preliminary_ready", "manifest": archive.get(recording_id),
                "execution": execution, "transcript_revision": archive.get(recording_id).get("transcript_revision")}
    archive.write_transcript(recording_id, segments, execution=execution,
                             expected_revision=starting_transcript_revision)
    frames_result = {"status": "not_applicable", "frames": []}
    video = probe.get("kind") == "video"
    frames_fp = _fingerprint(source_sha, "extract_frames", shared.get("frame_options", {}))
    default_extractor = extract_frames is media.extract_frames
    frame_cp = _read(checkpoints / "frames.json", None) if video else None
    frame_cp_matches = isinstance(frame_cp, dict) and frame_cp.get("fingerprint") == frames_fp
    valid_cp = (
        video
        and frame_cp_matches
        and _valid_frames_result(folder, frame_cp.get("result"), default_extractor=default_extractor)
    )
    if valid_cp:
        frames_result = frame_cp["result"]
    compression_fp = _fingerprint(source_sha, "compress_media", shared.get("compression_options", {}))
    compression_cp = _read(checkpoints / "compress_media.json", None)
    published_media = manifest.get("media") if isinstance(manifest.get("media"), dict) else {}
    published_profile = published_media.get("profile")
    published_container = published_profile.get("container") if isinstance(published_profile, dict) else None
    published_path_is_valid = _safe_artifact_file(
        folder, published_media.get("path"), required_prefix="media"
    )
    compression_stage = manifest.get("stages", {}).get("compression", {})
    compression_stage_status = (
        compression_stage.get("status") if isinstance(compression_stage, dict) else None
    )
    published_media_reusable = bool(
        isinstance(published_profile, dict)
        and published_profile
        and compression_stage_status in {"active", "ready"}
        and published_path_is_valid
    )
    compressed_published = bool(
        isinstance(published_profile, dict)
        and published_profile
        and published_container != "original"
        and published_media_reusable
    )
    if video and default_extractor and compressed_published and not valid_cp:
        raise PipelineFailure(
            "frames",
            {
                "code": "native_frames_checkpoint_unavailable",
                "details": (
                    "The native frame checkpoint is missing or invalid, and the original video has already "
                    "been replaced by compressed media. Restore the original recording or its valid native "
                    "frames checkpoint before resuming."
                ),
            },
        )
    checkpoint_result = compression_cp.get("result") if isinstance(compression_cp, dict) else None
    checkpoint_path = checkpoint_result.get("path") if isinstance(checkpoint_result, dict) else None
    valid_compression_cp = (
        isinstance(compression_cp, dict)
        and compression_cp.get("fingerprint") == compression_fp
        and isinstance(checkpoint_result, dict)
        and isinstance(published_profile, dict)
        and bool(published_profile)
        and isinstance(published_media.get("path"), str)
        and checkpoint_path == published_media.get("path")
        and published_path_is_valid
    )
    with ExitStack() as stack:
        media_kwargs = {"progress": emit, "cancelled": check_cancel}
        if (video and not valid_cp and not valid_compression_cp
                and not published_media_reusable and default_extractor
                and compress_media is media.compress_media):
            from .frame_encode import FrameEncoder
            encoder = stack.enter_context(FrameEncoder(folder))
            media_kwargs["_encoder"] = encoder
        if video:
            if not valid_cp:
                _set_stage_status(archive, recording_id, "frames", "active")
                try:
                    frames_result = extract_frames(source, folder, **media_kwargs)
                except Exception:
                    _set_stage_status(archive, recording_id, "frames", "failed")
                    raise
                _atomic(checkpoints / "frames.json", {"fingerprint": frames_fp, "result": frames_result})
                emit({"phase": "frames", "status": "checkpoint_saved", "checkpoint_path": str(checkpoints / "frames.json")})
            _set_stage_status(
                archive, recording_id, "frames", frames_result.get("status", "ready"),
                fingerprint=frames_fp,
            )
        if valid_compression_cp:
            compressed = checkpoint_result
        elif published_media_reusable:
            compressed = dict(published_media)
            _atomic(checkpoints / "compress_media.json", {"fingerprint": compression_fp, "result": compressed})
        else:
            _set_stage_status(archive, recording_id, "compression", "active")
            try:
                compressed = compress_media(source, folder, **media_kwargs)
            except Exception:
                _set_stage_status(archive, recording_id, "compression", "failed")
                raise
            archive.publish_media(recording_id, compressed)
            new_media = folder.joinpath(*Path(compressed["path"]).parts)
            _atomic(checkpoints / "compress_media.json", {"fingerprint": compression_fp, "result": compressed})
            old_media = folder.joinpath(*Path(rel).parts)
            if old_media != new_media and old_media.is_file() and old_media.is_relative_to((folder / "media").resolve()):
                old_media.unlink()
    current = archive.get(recording_id)
    stages = dict(current.get("stages", {}))
    stages.update({
        "transcript": {"status": "ready"},
        "media": {"status": "ready"},
        "compression": {"status": "ready", "fingerprint": compression_fp},
        "summary": {"status": "pending"},
        "pipeline": {"status": "awaiting_summary", "fingerprint": pipeline_fp},
    })
    archive.update(
        recording_id, stages=stages, language=final_language, duration_seconds=final_duration
    )
    if audio_path.is_file() and audio_path != source and audio_path.is_relative_to(work.resolve()):
        audio_path.unlink()
    engine = terminology_engine
    term_result = _finish_terminology(archive, config, recording_id, options, engine, prepare=engine is not None)
    if term_result and term_result[0] != "ready":
        current = term_result[1]
        _catalog(config).rebuild()
        return {"recording_id": recording_id, "status": "awaiting_terminology", "manifest": current,
                "execution": execution, "frames": frames_result, "media": compressed,
                "transcript_revision": current.get("transcript_revision"), "summary_status": "pending",
                "next_action": "resolve_terminology"}
    catalog = _catalog(config)
    catalog.rebuild()
    from .preparation import register_prepared_part
    register_prepared_part(options.get("_preparation_cache_root") or config.root,
                           archive.root, recording_id, options)
    current = archive.get(recording_id)
    return {"recording_id": recording_id, "status": "awaiting_summary", "manifest": current,
            "execution": execution, "frames": frames_result, "media": compressed,
            "transcript_revision": current.get("transcript_revision"), "summary_status": "pending"}
