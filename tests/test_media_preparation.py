import json
import shutil
import wave
from pathlib import Path

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.jobs import JobManager, _run_job
from video_transcribe.pipeline import CPUApprovalRequired
from video_transcribe.preparation import (inspect_media_files, prepare_media_files,
                                          read_prepared_transcript, register_prepared_part,
                                          reuse_staged_part)


def test_inspection_is_read_only_and_reports_requested_files(tmp_path):
    root = tmp_path / "archive"
    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    result = inspect_media_files(root, [source], probe=lambda _: {"kind": "audio", "duration_seconds": 4})
    assert result["files"][0]["filename"] == source.name
    assert not (root / "meetings").exists()
    assert not (root / "jobs.sqlite3").exists()


def test_staging_is_private_dedupes_active_overlap_and_rejects_duplicate_hash(tmp_path):
    root = tmp_path / "archive"
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"
    first.write_bytes(b"a"); second.write_bytes(b"b")
    staged = prepare_media_files(root, [first, second], start_worker=False)
    assert staged["job"]["state"] == "queued"
    assert not (root / "meetings").exists()
    assert staged["archive_root"].startswith(str(root / ".preparations"))
    overlap = prepare_media_files(root, [second, first], start_worker=False)
    assert overlap["preparation_id"] == staged["preparation_id"]
    assert overlap["publication_pending"] is True
    assert overlap["requested_paths"] == [str(second.resolve()), str(first.resolve())]
    duplicate = tmp_path / "renamed.wav"; duplicate.write_bytes(b"a")
    with pytest.raises(ValueError, match="Duplicate source"):
        prepare_media_files(root, [first, duplicate], start_worker=False)


def test_staging_job_dispatch_and_prepared_transcript_read_without_model_assets(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    source = tmp_path / "meeting.wav"; source.write_bytes(b"audio")
    staged = prepare_media_files(root, [source], start_worker=False)
    manager = JobManager(root)

    def fake_prepare(staging_root, recording_id, options, progress, cancelled):
        archive = RecordingArchive(staging_root)
        archive.write_transcript(recording_id, [{"id": "s1", "start": 1.0, "end": 2.0,
                                                 "text": "retained words", "speaker": None}])
        archive.update(recording_id, stages={"pipeline": {"status": "awaiting_summary",
                                                             "fingerprint": "fixture"},
                                              "transcript": {"status": "ready"},
                                              "summary": {"status": "pending"}})
        return {"recording_id": recording_id, "status": "awaiting_summary", "execution": {}}

    import video_transcribe.pipeline as pipeline
    monkeypatch.setattr(pipeline, "prepare_recording", fake_prepare)
    _run_job(manager, staged["job"]["job_id"])
    assert manager.get(staged["job"]["job_id"])["state"] == "completed"
    assert not (root / "meetings").exists()
    transcript = read_prepared_transcript(root, staged["preparation_id"], limit=1)
    assert transcript["segments"][0]["text"] == "retained words"
    assert transcript["complete"] is True


def test_repeated_preparation_returns_completed_job_without_resubmitting(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    source = tmp_path / "meeting.wav"; source.write_bytes(b"audio")
    staged = prepare_media_files(root, [source], start_worker=False)
    manager = JobManager(root)
    with manager._db() as db:
        db.execute("UPDATE jobs SET state='completed' WHERE job_id=?", (staged["job"]["job_id"],))
    state_path = root / ".preparations" / staged["preparation_id"] / "preparation.json"
    state = json.loads(state_path.read_text(encoding="utf-8")); state["status"] = "completed"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    repeated = prepare_media_files(root, [source], start_worker=False)
    assert repeated["job"]["job_id"] == staged["job"]["job_id"]
    assert repeated["job"]["state"] == "completed"


def test_missing_cached_package_is_skipped_without_recreating_deleted_source(tmp_path):
    root = tmp_path / "archive"
    source = tmp_path / "source.wav"; source.write_bytes(b"source")
    cached_root = root / ".preparations" / "cache-fixture" / "archive"
    cached = RecordingArchive(cached_root)
    cached_manifest = cached.import_file(source)
    cached.write_transcript(cached_manifest["recording_id"], [{"id": "s", "start": 0, "end": 1, "text": "cached"}])
    stages = {"transcript": {"status": "ready"}, "summary": {"status": "pending"},
              "pipeline": {"status": "awaiting_summary", "fingerprint": "one"}}
    cached.update(cached_manifest["recording_id"], stages=stages)
    assert register_prepared_part(root, cached.root, cached_manifest["recording_id"], {}) is True
    target_archive = RecordingArchive(root / "target")
    target_manifest = target_archive.import_file(source)
    shutil.rmtree(cached_root)
    assert reuse_staged_part(root, target_manifest["source"]["sha256"], target_archive,
                             target_manifest["recording_id"], {}) is False
    assert not cached_root.exists()


def test_job_submit_and_resume_reject_recording_deletion_tombstone(tmp_path):
    root = tmp_path / "archive"
    source = tmp_path / "source.wav"; source.write_bytes(b"source")
    archive = RecordingArchive(root)
    manifest = archive.import_file(source)
    manager = JobManager(root)
    job = manager.submit(manifest["recording_id"], start_worker=False)
    manager.cancel(job["job_id"])
    marker = root / ".deletions" / f"{manifest['recording_id']}.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="deletion is in progress"):
        manager.submit(manifest["recording_id"], {"new": True}, start_worker=False)
    with pytest.raises(RuntimeError, match="deletion is in progress"):
        manager.resume(job["job_id"])


def test_staging_worker_reuses_job_for_cpu_approval_cancel_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    source = tmp_path / "meeting.wav"; source.write_bytes(b"audio")
    staged = prepare_media_files(root, [source], start_worker=False)
    manager = JobManager(root)
    job_id = staged["job"]["job_id"]

    def fake_prepare(staging_root, recording_id, options, progress, cancelled):
        if "asr" not in options.get("cpu_approved_stages", []):
            raise CPUApprovalRequired("asr", {"code": "gpu_unavailable", "details": "fixture", "cpu_approval_required": True})
        archive = RecordingArchive(staging_root)
        archive.write_transcript(recording_id, [{"id": "s", "start": 0, "end": 1, "text": "ok"}])
        archive.update(recording_id, stages={"pipeline": {"status": "awaiting_summary", "fingerprint": "fixture"},
                                              "transcript": {"status": "ready"}, "summary": {"status": "pending"}})
        return {"recording_id": recording_id, "status": "awaiting_summary", "execution": {}}

    import video_transcribe.pipeline as pipeline
    monkeypatch.setattr(pipeline, "prepare_recording", fake_prepare)
    _run_job(manager, job_id)
    assert manager.get(job_id)["state"] == "awaiting_cpu_approval"
    monkeypatch.setattr(manager, "_ensure_worker", lambda: None)
    approved = manager.approve_cpu(job_id, "asr", True)
    assert approved["state"] == "queued" and approved["cpu_approved"] == ["asr"]
    _run_job(manager, job_id)
    assert manager.get(job_id)["state"] == "completed"

    # A second queued staging request exercises the existing cancel/resume
    # controls against the same preparation job record.
    second_source = tmp_path / "next.wav"; second_source.write_bytes(b"next")
    second = prepare_media_files(root, [second_source], start_worker=False)
    second_id = second["job"]["job_id"]
    assert manager.cancel(second_id)["state"] == "cancelled"
    assert manager.resume(second_id)["state"] == "queued"
    _run_job(manager, second_id)
    assert manager.get(second_id)["state"] == "awaiting_cpu_approval"


def test_failed_staging_group_caches_completed_part_for_later_composite(tmp_path, monkeypatch):
    from video_transcribe.pipeline import prepare_recording

    root = tmp_path / "archive"
    sources = [tmp_path / f"part-{i}.wav" for i in range(3)]
    for i, source in enumerate(sources):
        with wave.open(str(source), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(bytes([i, 0]) * 16000)
    staged = prepare_media_files(root, sources, start_worker=False)
    (root / "settings.json").write_text(
        json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    manager = JobManager(root)
    part_ids = staged["recording_ids"]
    calls = []
    fail = {"once": True}

    def media_ops():
        def probe(_): return {"kind": "audio", "duration_seconds": 10.0, "streams": []}
        def audio(_, workdir, **kwargs):
            path = Path(workdir) / "normalized.wav"; path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * 16000)
            return {"path": str(path), "duration_seconds": 10.0}
        def frames(*args, **kwargs): return {"status": "not_applicable", "frames": []}
        def compress(_, outdir, **kwargs):
            path = Path(outdir) / "media" / "compact.mkv"; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"compact")
            return {"path": "media/compact.mkv", "kind": "audio", "duration_seconds": 10.0, "size_bytes": 7, "profile": {"name": "fixture"}}
        return {"probe_media": probe, "prepare_audio": audio, "extract_frames": frames, "compress_media": compress}

    def runner(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        part_id = Path(source).parents[2].name
        calls.append((part_id, stage))
        if part_id == part_ids[1] and stage == "asr" and fail["once"]:
            fail["once"] = False
            raise RuntimeError("staged middle part failure")
        if stage == "asr":
            return {"segments": [{"id": "s", "start": 1, "end": 2, "text": "words", "speaker": None}],
                    "language": "en", "duration_seconds": 10.0, "execution": {}}
        return {"segments": input_data["segments"], "execution": {}}

    def run_staged(*args, **kwargs):
        kwargs.setdefault("stage_runner", runner)
        kwargs.setdefault("media_ops", media_ops())
        return prepare_recording(*args, **kwargs)

    import video_transcribe.pipeline as pipeline
    monkeypatch.setattr(pipeline, "prepare_recording", run_staged)
    _run_job(manager, staged["job"]["job_id"])
    assert manager.get(staged["job"]["job_id"])["state"] == "failed"
    assert manager.get(staged["job"]["job_id"])["error"]["details"] == "staged middle part failure", manager.get(staged["job"]["job_id"])["error"].get("traceback")
    assert len(list((root / ".prepared_media").glob("*/part.json"))) == 0

    target = RecordingArchive(root).import_files([sources[0], sources[2]])
    before_final_asr = [stage for _, stage in calls].count("asr")
    direct_options = {"_runtime_config": manager.config}
    result = prepare_recording(root, target["recording_id"], direct_options,
                               stage_runner=runner, media_ops=media_ops())
    assert result["status"] == "awaiting_summary"
    # One shared ASR pass handles the entire composite after its parts are assembled.
    assert [stage for _, stage in calls].count("asr") == before_final_asr + 1
    prepared = RecordingArchive(root).get(target["recording_id"])
    RecordingArchive(root).write_summary(target["recording_id"], "Whole call", prepared["transcript_revision"], True)
    saved_revision = RecordingArchive(root).get(target["recording_id"])["transcript_revision"]
    repeated = prepare_recording(root, target["recording_id"], direct_options,
                                 stage_runner=runner, media_ops=media_ops())
    assert repeated["transcript_revision"] == saved_revision
    assert repeated["manifest"]["stages"]["summary"]["status"] == "ready"
    assert [stage for _, stage in calls].count("asr") == before_final_asr + 1
