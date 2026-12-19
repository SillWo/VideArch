"""Private, durable media preparation outside the meeting catalog."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .archive import RecordingArchive, _atomic, _read
from .config import resolve_config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _effective_options(options: dict[str, Any] | None, config) -> dict[str, Any]:
    clean = dict(options or {})
    runtime_input = clean.pop("_runtime_config", None)
    clean.pop("cpu_approved_stages", None)
    clean.pop("_preparation_cache_root", None)
    # Freeze effective processing choices so the preparation ID and worker
    # agree even if environment settings change after submission.
    runtime_input = runtime_input if isinstance(runtime_input, dict) else {}
    values = dict(runtime_input.get("values", config.values))
    model_dir = runtime_input.get("model_dir") or values.get("model_dir") or config.model_dir
    cache_dir = runtime_input.get("cache_dir") or values.get("cache_dir") or config.cache_dir
    values.update(model_dir=str(config.model_dir), cache_dir=str(config.cache_dir),
                  runtime_root=str(values.get("runtime_root") or Path(cache_dir) / "runtimes"))
    values["model_dir"] = str(model_dir)
    values["cache_dir"] = str(cache_dir)
    clean["_runtime_config"] = {"config_file": runtime_input.get("config_file") or (str(config.config_file) if config.config_file else None),
                                "values": values, "model_dir": str(model_dir),
                                "cache_dir": str(cache_dir)}
    return clean


def _config_for(root):
    return root if hasattr(root, "root") and hasattr(root, "model_dir") else resolve_config(root)


def _config_for_options(root, options):
    if hasattr(root, "root") and hasattr(root, "model_dir"):
        return root
    runtime = (options or {}).get("_runtime_config")
    if isinstance(runtime, dict):
        values = runtime.get("values", runtime)
        if isinstance(values, dict):
            return resolve_config(root, config_values=values)
    return _config_for(root)


def inspect_media_files(root, paths, *, probe=None):
    """Read-only inspection entry point; it never creates archive packages."""
    from .inspection import inspect_media_files as inspect
    return inspect(_config_for(root).root, paths, probe=probe)


def prepare_media_files(root, paths, options=None, *, start_worker=True):
    """Copy explicit sources into a private staging archive and queue preparation."""
    from .jobs import JobManager
    config = _config_for_options(root, options)
    values = [Path(path).expanduser().resolve(strict=True) for path in paths]
    if not values:
        raise ValueError("Provide at least one media path")
    if any(not path.is_file() for path in values):
        raise ValueError("Every media path must name a local file")
    hashes = [_sha256(path) for path in values]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate source content is not allowed in one preparation request")
    effective = _effective_options(options, config)
    encoded = json.dumps({"sources": hashes, "options": effective}, sort_keys=True,
                         ensure_ascii=False, default=str, separators=(",", ":"))
    preparation_id = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    manager = JobManager(config.root, config)
    active = find_active_preparation(config, hashes, options, jobs=manager)
    if active:
        awaiting_terms = active["job"].get("state") == "awaiting_terminology"
        return {"preparation_id": active["preparation_id"], "job": active["job"],
                "recording_id": active["recording_id"], "recording_ids": active["recording_ids"], "status": active["job"]["state"],
                "publication_pending": True, "requested_paths": [str(path) for path in values],
                "requested_source_hashes": hashes,
                "next_actions": ["resolve_terminology", "resume_job"] if awaiting_terms else ["prepare_media_files"]}
    preparation_root = config.root / ".preparations" / preparation_id
    private_archive_root = preparation_root / "archive"
    private_archive = RecordingArchive(private_archive_root)
    state_path = preparation_root / "preparation.json"
    state = _read(state_path, {})
    if not state:
        if len(values) >= 2:
            manifest = private_archive.import_files(values)
            recording_ids = [part["part_id"] for part in manifest["parts"]]
            composite_id = manifest["recording_id"]
        else:
            manifest = private_archive.import_file(values[0])
            recording_ids = [manifest["recording_id"]]
            composite_id = manifest["recording_id"]
        state = {"preparation_id": preparation_id, "source_hashes": hashes,
                 "sources": [str(path) for path in values], "options": effective,
                 "recording_id": composite_id, "recording_ids": recording_ids,
                 "status": "queued"}
        _atomic(state_path, state)
    if state.get("status") == "completed" and state.get("job_id"):
        try:
            job = manager.get(state["job_id"])
            return {"preparation_id": preparation_id, "job": job, "recording_id": state["recording_id"],
                    "recording_ids": state["recording_ids"], "status": "completed",
                    "archive_root": str(private_archive_root)}
        except KeyError:
            pass
    job = manager.submit(f"preparation:{preparation_id}",
                         {"kind": "media_preparation", "preparation_id": preparation_id,
                          "staging_root": str(private_archive_root), "recording_id": state["recording_id"],
                          "pipeline_options": effective}, start_worker=start_worker)
    state.update(status=job["state"], job_id=job["job_id"])
    _atomic(state_path, state)
    return {"preparation_id": preparation_id, "job": job, "recording_id": state["recording_id"],
            "recording_ids": state["recording_ids"], "status": state["status"],
            "archive_root": str(private_archive_root)}


def read_prepared_transcript(root, preparation_id, part_id=None, start=None, end=None, limit=100, offset=0,
                             *, view="legacy", evidence_id=None, context=0, expected_revision=None):
    """Read staged speech without model readiness or catalog publication."""
    from .cli import _read_transcript
    config = _config_for(root)
    if not isinstance(preparation_id, str) or len(preparation_id) != 64 or any(c not in "0123456789abcdef" for c in preparation_id.lower()):
        raise ValueError("Invalid preparation_id")
    directory = (config.root / ".preparations" / preparation_id).resolve()
    if not directory.is_relative_to((config.root / ".preparations").resolve()):
        raise ValueError("Preparation is outside the archive preparation store")
    state = _read(directory / "preparation.json", {})
    if state.get("preparation_id") != preparation_id:
        raise KeyError(preparation_id)
    archive = RecordingArchive(directory / "archive")
    rid = part_id or state.get("recording_id")
    if part_id and state.get("recording_ids") and part_id not in state["recording_ids"]:
        raise KeyError(part_id)
    if part_id and len(state.get("recording_ids", [])) > 1:
        archive = archive.part_archive(state["recording_id"])
    if part_id is None and len(state.get("recording_ids", [])) > 1:
        manifest = archive.get(rid)
        if manifest.get("stages", {}).get("transcript", {}).get("status") != "ready":
            raise ValueError("Composite staged transcript is not assembled; provide part_id to read a prepared part.")
    result = _read_transcript(archive, rid, start, end, limit, offset, view=view,
                              evidence_id=evidence_id, context=context,
                              expected_revision=expected_revision)
    stages = archive.get(rid).get("stages", {})
    preliminary = stages.get("pipeline", {}).get("status") == "preliminary_ready"
    if preliminary:
        result["preliminary"] = True
        result["status"] = "preliminary_ready"
        result["speaker_attribution"] = "unavailable"
        result["speaker_attribution_available"] = False
        for segment in result.get("segments", []):
            segment.setdefault("speaker", None)
    return result


def find_active_preparation(root, source_hashes, options=None, *, jobs=None):
    """Find an active staged job sharing a source and effective options."""
    from .jobs import JobManager
    config = _config_for(root)
    expected = _effective_options(options, config)
    root_path = config.root / ".preparations"
    if not root_path.is_dir():
        return None
    manager = jobs or JobManager(config.root, config)
    requested = set(source_hashes)
    for path in root_path.glob("*/preparation.json"):
        state = _read(path, {})
        if not requested.intersection(state.get("source_hashes", [])):
            continue
        if state.get("options") != expected or not state.get("job_id"):
            continue
        try:
            job = manager.get(state["job_id"])
        except KeyError:
            continue
        if job.get("state") in {"queued", "running", "awaiting_cpu_approval", "awaiting_terminology"}:
            return {"preparation_id": state.get("preparation_id"), "job": job,
                    "recording_id": state.get("recording_id"),
                    "recording_ids": state.get("recording_ids", []),
                    "matching_source_hashes": sorted(requested.intersection(state.get("source_hashes", [])))}
    return None


def _copy_cached_package(source_archive: RecordingArchive, source_id: str,
                         target_archive: RecordingArchive, target_id: str) -> None:
    """Copy durable stage checkpoints into an independently owned package."""
    source = source_archive.directory(source_id)
    target = target_archive.directory(target_id)
    if source_archive.root.resolve() == target_archive.root.resolve() and source_id == target_id:
        return
    source_manifest = source_archive.get(source_id)
    target_manifest = target_archive.get(target_id)
    source_pipeline = source_manifest.get("stages", {}).get("pipeline", {})
    target_pipeline = target_manifest.get("stages", {}).get("pipeline", {})
    transcript = _read(target / "transcript.json", {})
    rel_media = target_manifest.get("media", {}).get("path")
    valid_media = False
    if rel_media and target_manifest.get("media", {}).get("present"):
        candidate = target.joinpath(*Path(rel_media).parts)
        valid_media = candidate.is_file() and candidate.resolve().is_relative_to((target / "media").resolve())
    frames_data = _read(target / "frames.json", {"frames": []})
    valid_frames = all(not frame.get("path") or
                       target.joinpath(*Path(frame["path"]).parts).is_file()
                       for frame in frames_data.get("frames", []))
    if (source_pipeline.get("fingerprint") and
            target_pipeline.get("fingerprint") == source_pipeline.get("fingerprint") and
            target_pipeline.get("status") == "awaiting_summary" and
            isinstance(transcript.get("segments"), list) and valid_media and valid_frames):
        return
    # Copy prepared artifacts while leaving the imported source identity and
    # metadata from the destination package authoritative.
    for name in ("frames.json",):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    for name in ("frames", "media", "work", "terminology"):
        if (source / name).is_dir():
            shutil.copytree(source / name, target / name, dirs_exist_ok=True)
    transcript = _read(source / "transcript.json", {})
    if not isinstance(transcript.get("segments"), list):
        return
    target_revision = int(target_manifest.get("transcript_revision", 0))
    copied_manifest = target_archive.write_transcript(target_id, transcript["segments"],
                                     execution=transcript.get("execution"),
                                     expected_revision=target_revision)
    source_metadata = source_manifest.get("source", {}).get("metadata")
    if isinstance(source_metadata, dict):
        target_archive.set_metadata(target_id, source_metadata)
    source_media = source_manifest.get("media", {})
    if source_media.get("path") and source_media.get("profile"):
        target_archive.publish_media(target_id, source_media)
        original_rel = target_manifest.get("media", {}).get("path")
        if original_rel and original_rel != source_media["path"]:
            original = target.joinpath(*Path(original_rel).parts)
            media_root = target / "media"
            if original.is_file() and original.resolve().is_relative_to(media_root.resolve()):
                original.unlink()
    stages = dict(source_manifest.get("stages", {}))
    stages["summary"] = {"status": "pending"}
    source_terminology = stages.get("terminology")
    if isinstance(source_terminology, dict):
        # The target write advances its own revision. Keep the reusable term
        # provenance attached to that revision so the engine can validate it.
        new_revision = copied_manifest.get("transcript_revision")
        stages["terminology"] = {**source_terminology, "transcript_revision": new_revision}
        term_root = target / "terminology"
        for path in (term_root.rglob("*.json") if term_root.is_dir() else ()):
            value = _read(path)
            if isinstance(value, dict):
                changed = _rebase_transcript_revision(value, new_revision)
                _atomic(path, changed)
    target_archive.update(target_id, stages=stages,
                          language=source_manifest.get("language"),
                          duration_seconds=source_manifest.get("duration_seconds"))


def _rebase_transcript_revision(value, revision):
    if isinstance(value, dict):
        return {key: revision if key == "transcript_revision" else _rebase_transcript_revision(item, revision)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase_transcript_revision(item, revision) for item in value]
    return value


def reuse_staged_part(root, source_hash, target_archive, target_id, options=None):
    """Copy compatible completed cached stages for matching source identity."""
    config = _config_for_options(root, options)
    cache = config.root / ".prepared_media"
    expected = _effective_options(options, config)
    fingerprint = hashlib.sha256(json.dumps(expected, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    if not cache.is_dir():
        return False
    for metadata_path in cache.glob("*/part.json"):
        metadata = _read(metadata_path, {})
        if metadata.get("source_sha256") != source_hash or metadata.get("options_fingerprint") != fingerprint or metadata.get("status") != "ready":
            continue
        candidate = Path(metadata.get("archive_root", ""))
        candidate_id = metadata.get("recording_id")
        candidate_manifest = candidate / "meetings" / str(candidate_id) / "manifest.json"
        if (not candidate.is_dir() or candidate.is_symlink() or not candidate_id or
                Path(str(candidate_id)).name != str(candidate_id) or
                not candidate_manifest.is_file() or candidate_manifest.is_symlink()):
            continue
        try:
            source_archive = RecordingArchive(candidate)
            source_manifest = source_archive.get(metadata["recording_id"])
            target_manifest = target_archive.get(target_id)
        except (KeyError, ValueError, OSError):
            continue
        if source_manifest.get("stages", {}).get("pipeline", {}).get("status") != "awaiting_summary":
            continue
        if source_manifest.get("stages", {}).get("pipeline", {}).get("fingerprint") != metadata.get("pipeline_fingerprint"):
            continue
        if source_manifest.get("source", {}).get("sha256") != target_manifest.get("source", {}).get("sha256"):
            continue
        _copy_cached_package(source_archive, metadata["recording_id"], target_archive, target_id)
        return True
    return False


def register_prepared_part(cache_root, archive_root, recording_id, options=None):
    """Publish one completed source package into the per-file checkpoint cache."""
    package_root = Path(archive_root)
    package_manifest = package_root / "meetings" / str(recording_id) / "manifest.json"
    if (not package_root.is_dir() or package_root.is_symlink() or
            Path(str(recording_id)).name != str(recording_id) or
            not package_manifest.is_file() or package_manifest.is_symlink()):
        return False
    archive = RecordingArchive(archive_root)
    try:
        manifest = archive.get(recording_id)
    except (KeyError, ValueError, OSError):
        return False
    pipeline = manifest.get("stages", {}).get("pipeline", {})
    source_hash = manifest.get("source", {}).get("sha256")
    terminology = manifest.get("stages", {}).get("terminology")
    if (pipeline.get("status") != "awaiting_summary" or not pipeline.get("fingerprint") or not source_hash or
            (isinstance(terminology, dict) and terminology.get("status") != "ready")):
        return False
    config = _config_for_options(cache_root, options)
    effective = _effective_options(options, config)
    options_fingerprint = hashlib.sha256(json.dumps(
        effective, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    key = hashlib.sha256(f"{source_hash}:{options_fingerprint}".encode()).hexdigest()
    entry = config.root / ".prepared_media" / key
    entry.mkdir(parents=True, exist_ok=True)
    _atomic(entry / "part.json", {"source_sha256": source_hash,
                                   "options_fingerprint": options_fingerprint,
                                   "archive_root": str(archive.root), "recording_id": recording_id,
                                   "pipeline_fingerprint": pipeline["fingerprint"], "status": "ready"})
    return True
