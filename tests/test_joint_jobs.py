import pytest
from video_transcribe.archive import RecordingArchive
from video_transcribe.jobs import JobManager, _run_job
from video_transcribe.pipeline import CPUApprovalRequired
from video_transcribe.preparation import prepare_media_files, read_prepared_transcript


def test_staging_job_runs_preliminary_only_and_does_not_publish_cache(tmp_path, monkeypatch):
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"fixture")
    root = tmp_path / "archive"
    staged = prepare_media_files(root, [source], start_worker=False)
    manager = JobManager(root)
    observed = {}

    def fake_prepare(archive_root, rid, options, progress, cancelled):
        observed.update(options)
        archive = RecordingArchive(archive_root)
        archive.write_transcript(rid, [{"id": "s", "start": 0, "end": 1, "text": "draft"}])
        archive.update(rid, stages={"pipeline": {"status": "preliminary_ready"},
                                    "transcript": {"status": "ready"}})
        return {"recording_id": rid, "status": "preliminary_ready"}

    import video_transcribe.pipeline as pipeline
    monkeypatch.setattr(pipeline, "prepare_recording", fake_prepare)
    _run_job(manager, staged["job"]["job_id"])
    assert observed["_preliminary_asr"] is True
    assert manager.get(staged["job"]["job_id"])["state"] == "completed"
    assert not list((root / ".prepared_media").glob("*/part.json"))
    draft = read_prepared_transcript(root, staged["preparation_id"])
    assert draft["preliminary"] is True
    assert draft["speaker_attribution_available"] is False
    assert draft["segments"][0]["speaker"] is None


@pytest.mark.parametrize("code,part_id,next_action", [
    ("device_unavailable", "part-1", True),
    ("unknown_failure", None, False),
])
def test_job_failure_reason_and_cpu_denial_are_structured(tmp_path, monkeypatch, code, part_id, next_action):
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"fixture")
    root = tmp_path / "archive"
    staged = prepare_media_files(root, [source], start_worker=False)
    manager = JobManager(root)

    def fake_prepare(*args, **kwargs):
        raise CPUApprovalRequired("asr", {"code": code, "details": "GPU execution failed",
                                           **({"part_id": part_id} if part_id else {})})

    import video_transcribe.pipeline as pipeline
    monkeypatch.setattr(pipeline, "prepare_recording", fake_prepare)
    job_id = staged["job"]["job_id"]
    _run_job(manager, job_id)
    waiting = manager.get(job_id)
    assert waiting["state"] == "awaiting_cpu_approval"
    assert waiting["error"]["recording_id"] == staged["recording_id"]
    assert waiting["error"]["stage"] == "asr"
    assert bool(waiting["error"].get("next_action")) is next_action
    if part_id:
        assert waiting["error"]["part_id"] == part_id
    denied = manager.approve_cpu(job_id, "asr", False)
    error = denied["error"]
    assert denied["state"] == "failed"
    assert error["code"] == "cpu_fallback_denied"
    assert error["cause"]["code"] == code
    assert error["stage"] == "asr" and error["recording_id"] == staged["recording_id"]
    assert error["retryable"] is True
    assert bool(error.get("next_action")) is next_action
