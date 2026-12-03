"""Checkpointed recording preparation and model-stage orchestration."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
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
    from .models import StageUnavailable, run_stage
    options = dict(options or {})
    runtime_config=options.get("_runtime_config") or {}
    frozen_config=bool(runtime_config)
    config_values=(runtime_config.get("values",runtime_config) if isinstance(runtime_config,dict) else {}) if frozen_config else None
    config_file=options.get("config_file") if not frozen_config else None
    config = resolve_config(root, config_file, config_values)
    archive = RecordingArchive(config.root)
    manifest = archive.get(recording_id)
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
    # Composite recordings keep each source in a nested archive. Running the
    # normal single-recording pipeline there gives every part its own durable
    # checkpoints and preserves the existing cancellation/CPU-consent rules.
    if isinstance(manifest.get("parts"), list):
        return _prepare_composite(archive, recording_id, options, progress, cancelled,
                                  stage_runner=stage_runner, media_ops=media_ops)
    # A previous private preparation may already hold compatible completed
    # work. Copy its package outputs/checkpoints before deciding what to run.
    from .preparation import reuse_staged_part
    reuse_staged_part(config, manifest.get("source", {}).get("sha256"), archive, recording_id, options)
    manifest = archive.get(recording_id)
    folder = archive.directory(recording_id)
    rel = manifest.get("media", {}).get("path")
    if not manifest.get("media", {}).get("present") or not rel:
        raise PipelineFailure("source", {"code": "source_unavailable", "details": "Recording media is unavailable; re-import the source file."})
    source = folder.joinpath(*Path(rel).parts).resolve(strict=True)
    if not source.is_file() or not source.is_relative_to(folder.resolve()):
        raise PipelineFailure("source", {"code": "source_unavailable", "details": "The package media path is invalid or missing."})
    source_sha = str(manifest.get("source", {}).get("sha256") or "")
    if not source_sha:
        raise PipelineFailure("source", {"code":"source_identity_missing","details":"Manifest has no immutable source SHA-256 identity."})
    shared = {k:v for k,v in options.items() if k not in {"cpu_approved_stages","test_only","_runtime_config","reprocess","_frozen_model_config","_preparation_cache_root"}}
    config_bytes = b""
    frozen_model_config=options.get("_frozen_model_config") or (runtime_config.get("model_config") if isinstance(runtime_config,dict) else None)
    config_path = None if frozen_model_config else options.get("model_config") or config.config_file
    if config_path:
        try: config_bytes = Path(config_path).expanduser().resolve().read_bytes()
        except OSError as exc: raise PipelineFailure("configuration", {"code":"configuration_invalid","details":str(exc)}) from exc
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    if config_values:
        config_hash = hashlib.sha256((config_hash+json.dumps(config_values,sort_keys=True,ensure_ascii=False,default=str)).encode("utf-8")).hexdigest()
    if frozen_model_config:
        config_hash=hashlib.sha256((config_hash+json.dumps(frozen_model_config,sort_keys=True,ensure_ascii=False,default=str)).encode("utf-8")).hexdigest()
    pipeline_fp = _fingerprint(source_sha,"pipeline",shared,config_hash=config_hash)
    ready_stage=manifest.get("stages",{}).get("pipeline",{})
    if ready_stage.get("fingerprint")==pipeline_fp and ready_stage.get("status")=="awaiting_summary":
        shutil.rmtree(folder/"work"/"audio",ignore_errors=True)
        _catalog(config).rebuild()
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
    defaults = {"asr": "parakeet", "diarization": "nemotron", "punctuation": "kontur_punctuation"}
    roles = options.get("roles") or config.values.get("roles") or {}
    allow_cpu = set(options.get("cpu_approved_stages", []))
    runner = stage_runner or run_stage
    previous = None
    previous_fp = normalize_fp
    execution = {}
    stage_results={}
    asr_result=None
    for stage in ("asr", "diarization", "punctuation"):
        if check_cancel():
            raise PipelineFailure("cancelled", {"code": "cancelled", "details": "Job cancellation requested."})
        role = dict(roles.get(stage, {})) if isinstance(roles.get(stage, {}), dict) else {}
        profile_overrides=dict(role.get("profile_overrides") or {})
        for key in ("model_id","weights","executable","executable_path","model_path","language_model","aligner_dir","adapter_import"):
            if key in role: profile_overrides[key]=role[key]
        stage_options = {"device": "cpu" if stage in allow_cpu else "gpu", "profile": role.get("profile", defaults[stage]),
                         "model_root": str(config.model_dir), "cache_dir": str(config.cache_dir),
                         "runtime_root": str(shared.get("runtime_root") or config.values.get("runtime_root") or config.cache_dir/"runtimes"),
                         "model_config": frozen_model_config or options.get("model_config") or (str(config.config_file) if config.config_file else None),
                         "word_timestamps": stage=="asr" and bool(shared.get("diarization",True)),
                         **{k:v for k,v in shared.items() if k in {"language","threads","batch_size","compute_type","backend"}},
                         **{k: v for k, v in role.items() if k != "profile"}}
        if profile_overrides: stage_options["profile_overrides"]=profile_overrides
        stage_fp = _fingerprint(source_sha, stage, stage_options, previous_fp, config_hash)
        checkpoint_path = checkpoints / f"{stage}.json"
        result = _checkpoint(checkpoint_path, stage_fp)
        active_manifest=archive.get(recording_id)
        active_stages=dict(active_manifest.get("stages",{})); active_stages[stage]={"status":"active"}
        archive.update(recording_id,stages=active_stages)
        if result is None:
            emit({"phase": stage, "status": "started"})
            try:
                result = runner(stage, str(audio_path), str(work / stage), stage_options,
                                input_data=previous, progress=emit, cancelled=check_cancel)
            except StageUnavailable as exc:
                error = exc.as_dict()
                active_stages=dict(archive.get(recording_id).get("stages",{})); active_stages[stage]={"status":"awaiting_cpu_approval" if error.get("cpu_approval_required") else "failed","error":error}
                archive.update(recording_id,stages=active_stages)
                if error.get("cpu_approval_required") and stage not in allow_cpu:
                    raise CPUApprovalRequired(stage, error) from exc
                raise PipelineFailure(stage, error) from exc
            except Exception as exc:
                error = {"code": getattr(exc, "code", "stage_failed"), "details": str(exc),
                         "cpu_approval_required": bool(getattr(exc, "cpu_approval_required", False))}
                active_stages=dict(archive.get(recording_id).get("stages",{})); active_stages[stage]={"status":"awaiting_cpu_approval" if error.get("cpu_approval_required") else "failed","error":error}
                archive.update(recording_id,stages=active_stages)
                if error["cpu_approval_required"] and stage not in allow_cpu:
                    raise CPUApprovalRequired(stage, error) from exc
                raise PipelineFailure(stage, error) from exc
            if not isinstance(result, dict) or not isinstance(result.get("segments"), list):
                raise PipelineFailure(stage, {"code": "invalid_stage_output", "details": f"{stage} did not return a segments list."})
            _atomic(checkpoint_path, {"fingerprint": stage_fp, "result": result})
            emit({"phase": stage, "status": "checkpoint_saved", "checkpoint_path": str(checkpoint_path)})
        else:
            emit({"phase": stage, "status": "checkpoint_reused"})
        active_stages=dict(archive.get(recording_id).get("stages",{})); active_stages[stage]={"status":"ready","fingerprint":stage_fp}
        archive.update(recording_id,stages=active_stages)
        execution[stage] = result.get("execution", {})
        stage_results[stage]=result
        if stage=="asr": asr_result=result
        previous = {"segments": result["segments"], "language": result.get("language") or (previous or {}).get("language"),
                    "duration_seconds": result.get("duration_seconds") or (previous or {}).get("duration_seconds")}
        previous_fp=stage_fp
    segments = [dict(segment) for segment in stage_results["punctuation"].get("segments", [])]
    final_language=previous.get("language") or (asr_result or {}).get("language")
    final_duration=previous.get("duration_seconds") or (asr_result or {}).get("duration_seconds")
    archive.write_transcript(recording_id, segments, execution=execution)
    frames_result = {"status": "not_applicable", "frames": []}
    if probe.get("kind") == "video":
        frames_fp=_fingerprint(source_sha,"extract_frames",shared,config_hash=config_hash)
        frame_cp=_read(checkpoints/"frames.json",{})
        valid_cp=frame_cp.get("fingerprint")==frames_fp and isinstance(frame_cp.get("result"),dict)
        if valid_cp:
            frames_result=frame_cp["result"]
            if any(item.get("path") and not folder.joinpath(*Path(item["path"]).parts).is_file() for item in frames_result.get("frames",[])):
                valid_cp=False
        if not valid_cp:
            current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages["frames"]={"status":"active"}; archive.update(recording_id,stages=stages)
            try: frames_result = extract_frames(source, folder, progress=emit, cancelled=check_cancel)
            except Exception:
                current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages["frames"]={"status":"failed"}; archive.update(recording_id,stages=stages)
                raise
            _atomic(checkpoints/"frames.json",{"fingerprint":frames_fp,"result":frames_result})
            emit({"phase":"frames","status":"checkpoint_saved","checkpoint_path":str(checkpoints/"frames.json")})
        current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages["frames"]={"status":frames_result.get("status","ready"),"fingerprint":frames_fp}; archive.update(recording_id,stages=stages)
    # Screenshots are now durable; compression always reads the archival package copy.
    compression_fp=_fingerprint(source_sha,"compress_media",shared,config_hash=config_hash)
    compression_cp=_read(checkpoints/"compress_media.json",{})
    if compression_cp.get("fingerprint")==compression_fp:
        compressed=compression_cp["result"]
    elif manifest.get("media",{}).get("profile") and manifest.get("media",{}).get("path") != rel:
        compressed={**manifest["media"],"path":manifest["media"]["path"]}
        _atomic(checkpoints/"compress_media.json",{"fingerprint":compression_fp,"result":compressed})
    else:
        current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages["compression"]={"status":"active"}; archive.update(recording_id,stages=stages)
        try: compressed = compress_media(source, folder, progress=emit, cancelled=check_cancel)
        except Exception:
            current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages["compression"]={"status":"failed"}; archive.update(recording_id,stages=stages)
            raise
        archive.publish_media(recording_id, compressed)
        new_media = folder.joinpath(*Path(compressed["path"]).parts)
        _atomic(checkpoints/"compress_media.json",{"fingerprint":compression_fp,"result":compressed})
        old_media = folder.joinpath(*Path(rel).parts)
        if old_media != new_media and old_media.is_file() and old_media.is_relative_to((folder / "media").resolve()):
            old_media.unlink()
    current=archive.get(recording_id); stages=dict(current.get("stages",{})); stages.update({"transcript":{"status":"ready"},"media":{"status":"ready"},"compression":{"status":"ready","fingerprint":compression_fp},"summary":{"status":"pending"},"pipeline":{"status":"awaiting_summary","fingerprint":pipeline_fp}})
    archive.update(recording_id, stages=stages, language=final_language, duration_seconds=final_duration)
    if audio_path.is_file() and audio_path != source and audio_path.is_relative_to(work.resolve()):
        audio_path.unlink()
    catalog = _catalog(config)
    catalog.rebuild()
    from .preparation import register_prepared_part
    register_prepared_part(options.get("_preparation_cache_root") or config.root,
                           archive.root, recording_id, options)
    current = archive.get(recording_id)
    return {"recording_id": recording_id, "status": "awaiting_summary", "manifest": current,
            "execution": execution, "frames": frames_result, "media": compressed,
            "transcript_revision": current.get("transcript_revision"), "summary_status": "pending"}


def _prepare_composite(archive, recording_id, options, progress, cancelled, *, stage_runner=None, media_ops=None):
    """Prepare composite parts in order, persisting progress on the parent."""
    from . import media
    from .models import StageUnavailable, run_stage
    manifest = archive.get(recording_id)
    parts = [dict(part) for part in manifest.get("parts", [])]
    if len(parts) < 2:
        raise PipelineFailure("parts", {"code": "invalid_composite", "details": "A composite requires at least two parts."})
    emit = progress or (lambda _event: None)
    check_cancel = cancelled or (lambda: False)
    nested = archive.part_archive(recording_id)
    def save_parts(updated):
        archive.update(recording_id, parts=updated)
    # Keep one options fingerprint across all parts; existing part checkpoints
    # decide whether a compatible stage can be reused.
    for index, part in enumerate(parts):
        parts = [dict(item) for item in archive.get(recording_id).get("parts", [])]
        part = dict(parts[index])
        part_id = part.get("part_id")
        if not part_id:
            raise PipelineFailure("parts", {"code": "invalid_composite", "details": "A composite part has no part_id."})
        if check_cancel():
            part["status"] = "cancelled"
            parts[index] = part
            save_parts(parts)
            raise PipelineFailure("cancelled", {"code": "cancelled", "details": "Job cancellation requested.", "part_id": part_id})
        part_manifest = nested.get(part_id)
        from .preparation import reuse_staged_part
        reuse_staged_part(options.get("_preparation_cache_root") or nested.root,
                          part_manifest.get("source", {}).get("sha256"), nested,
                          part_id, options)
        # A part already processed with these options is recognized by the
        # normal pipeline fingerprint and returns without rerunning stages.
        part["status"] = "active"
        parts[index] = part
        save_parts(parts)
        def part_progress(event, *, _part_id=part_id):
            emit({**event, "part_id": _part_id, "part_index": index + 1, "part_count": len(parts)})
            current_parts = [dict(item) for item in archive.get(recording_id).get("parts", [])]
            for item in current_parts:
                if item.get("part_id") == _part_id:
                    item["stages"] = dict(nested.get(_part_id).get("stages", {}))
                    item["status"] = "active"
            save_parts(current_parts)
        try:
            result = prepare_recording(nested.root, part_id, options, part_progress, check_cancel,
                                       stage_runner=stage_runner, media_ops=media_ops)
        except Exception as exc:
            current_parts = [dict(item) for item in archive.get(recording_id).get("parts", [])]
            for item in current_parts:
                if item.get("part_id") == part_id:
                    item["stages"] = dict(nested.get(part_id).get("stages", {}))
                    item["status"] = "cancelled" if isinstance(exc, PipelineFailure) and exc.error.get("code") == "cancelled" else "failed"
                    item["error"] = ({"code": exc.error.get("code"), "details": str(exc)}
                                      if isinstance(exc, PipelineFailure) else {"code": "part_failed", "details": str(exc)})
            archive.update(recording_id, parts=current_parts)
            raise
        current_parts = [dict(item) for item in archive.get(recording_id).get("parts", [])]
        for item in current_parts:
            if item.get("part_id") == part_id:
                item["stages"] = dict(result.get("manifest", {}).get("stages", nested.get(part_id).get("stages", {})))
                item["status"] = "ready"
                item.pop("error", None)
        save_parts(current_parts)
        emit({"phase": "part_complete", "status": "ready", "part_id": part_id,
              "part_index": index + 1, "part_count": len(parts)})
    if check_cancel():
        raise PipelineFailure("cancelled", {"code": "cancelled", "details": "Job cancellation requested."})
    signature_data = []
    for part in archive.get(recording_id).get("parts", []):
        part_manifest = nested.get(part["part_id"])
        signature_data.append({"part_id": part["part_id"],
                               "source_sha256": part_manifest.get("source", {}).get("sha256"),
                               "pipeline": part_manifest.get("stages", {}).get("pipeline", {}).get("fingerprint"),
                               "transcript_revision": part_manifest.get("transcript_revision"),
                               "duration_seconds": part_manifest.get("media", {}).get("duration_seconds")})
    assembly_signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True, default=str).encode()).hexdigest()
    current = archive.get(recording_id)
    saved_assembly = current.get("stages", {}).get("composite_assembly", {})
    if (saved_assembly.get("fingerprint") == assembly_signature and
            current.get("stages", {}).get("transcript", {}).get("status") in {"ready", "empty"}):
        return {"recording_id": recording_id, "status": "awaiting_summary", "manifest": current,
                "transcript_revision": current.get("transcript_revision"),
                "summary_status": current.get("stages", {}).get("summary", {}).get("status", "pending"),
                "parts": [{"part_id": item.get("part_id"), "status": item.get("status")} for item in parts],
                "reused_completed_pipeline": True}
    assembled = archive.assemble_parts(recording_id)
    stages = dict(assembled.get("stages", {}))
    stages.update({"summary": {"status": "pending"}, "pipeline": {"status": "awaiting_summary"},
                   "media": {"status": "ready"}, "job": {"status": "awaiting_summary"},
                   "composite_assembly": {"status": "ready", "fingerprint": assembly_signature}})
    assembled = archive.update(recording_id, stages=stages)
    _catalog(resolve_config(archive.root)).rebuild()
    return {"recording_id": recording_id, "status": "awaiting_summary", "manifest": assembled,
            "transcript_revision": assembled.get("transcript_revision"), "summary_status": "pending",
            "parts": [{"part_id": item.get("part_id"), "status": item.get("status")} for item in parts]}
