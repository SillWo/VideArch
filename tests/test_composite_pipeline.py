import json
from pathlib import Path

import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.pipeline import PipelineFailure, prepare_recording


def _media_ops():
    calls = []

    def probe(path):
        return {"kind": "audio", "duration_seconds": 10.0, "streams": [], "date_candidates": []}

    def prepare_audio(path, workdir, **kwargs):
        target = Path(workdir) / "normalized.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"normalized")
        return {"path": str(target), "duration_seconds": 10.0, "timeline_origin_seconds": 0}

    def frames(*args, **kwargs):
        return {"status": "not_applicable", "frames": []}

    def compress(path, outdir, **kwargs):
        target = Path(outdir) / "media" / "compact.mkv"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"compact")
        return {"path": "media/compact.mkv", "kind": "audio", "duration_seconds": 10.0,
                "size_bytes": 7, "profile": {"name": "fixture"}}

    return {"probe_media": probe, "prepare_audio": prepare_audio,
            "extract_frames": frames, "compress_media": compress}, calls


def _composite(tmp_path, count=2):
    root = tmp_path / "archive"
    sources = [tmp_path / f"part-{i}.wav" for i in range(count)]
    for i, source in enumerate(sources): source.write_bytes(f"source-{i}".encode())
    archive = RecordingArchive(root)
    manifest = archive.import_files(sources)
    return archive, manifest


def test_composite_failure_resume_reuses_completed_part_and_emits_part_ids(tmp_path):
    archive, composite = _composite(tmp_path, count=3)
    media_ops, _ = _media_ops()
    second_part = composite["parts"][1]["part_id"]
    third_part = composite["parts"][2]["part_id"]
    calls = []
    fail = {"once": True}

    def runner(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        part_id = Path(source).parents[2].name
        calls.append((part_id, stage))
        if part_id == second_part and stage == "asr" and fail["once"]:
            fail["once"] = False
            raise RuntimeError("middle part failed")
        if stage == "asr":
            return {"segments": [{"id": "1", "start": 1.0, "end": 2.0,
                                  "text": part_id, "speaker": None}],
                    "language": "en", "duration_seconds": 10.0, "execution": {}}
        segments = [dict(item) for item in input_data["segments"]]
        if stage == "diarization":
            segments[0]["speaker"] = "speaker_1"
        return {"segments": segments, "execution": {}}

    events = []
    with pytest.raises(Exception, match="middle part failed"):
        prepare_recording(archive.root, composite["recording_id"], {}, events.append,
                          stage_runner=runner, media_ops=media_ops)
    assert archive.get(composite["recording_id"])["parts"][0]["status"] == "ready", (calls, archive.get(composite["recording_id"])["parts"])
    assert not any(part_id == third_part for part_id, _ in calls)
    before_resume = list(calls)
    result = prepare_recording(archive.root, composite["recording_id"], {}, events.append,
                               stage_runner=runner, media_ops=media_ops)
    assert result["status"] == "awaiting_summary"
    assert calls[:len(before_resume)] == before_resume
    assert calls.count((composite["parts"][0]["part_id"], "asr")) == 1
    assert calls.count((second_part, "asr")) == 2
    assert calls.count((third_part, "asr")) == 1
    assert any(event.get("part_id") == second_part for event in events)
    data = json.loads((archive.directory(composite["recording_id"]) / "transcript.json").read_text())
    assert [segment["start"] for segment in data["segments"]] == [1.0, 11.0, 21.0]
    assert [segment["local_start"] for segment in data["segments"]] == [1.0, 1.0, 1.0]
    assert [segment["part_id"] for segment in data["segments"]] == [p["part_id"] for p in composite["parts"]]


def test_composite_cancellation_persists_part_progress(tmp_path):
    archive, composite = _composite(tmp_path)
    media_ops, _ = _media_ops()
    calls = []

    def runner(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        calls.append(stage)
        if stage == "asr":
            return {"segments": [{"id": "1", "start": 0.0, "end": 1.0,
                                  "text": "words", "speaker": None}],
                    "language": "en", "duration_seconds": 10.0, "execution": {}}
        return {"segments": input_data["segments"], "execution": {}}

    events = []
    cancelled = {"value": False}

    def report(event):
        events.append(event)
        if event.get("phase") == "part_complete":
            cancelled["value"] = True

    with pytest.raises(PipelineFailure, match="cancellation"):
        prepare_recording(archive.root, composite["recording_id"], {}, report,
                          lambda: cancelled["value"], stage_runner=runner, media_ops=media_ops)
    current = archive.get(composite["recording_id"])
    assert current["parts"][0]["status"] == "ready"
    assert current["parts"][1]["status"] == "cancelled"
    assert all(event.get("part_id") for event in events)
    assert len(calls) == 3


def test_repeated_completed_composite_preserves_revision_and_published_summary(tmp_path):
    archive, composite = _composite(tmp_path)
    media_ops, _ = _media_ops()

    def runner(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        if stage == "asr":
            return {"segments": [{"id": "1", "start": 1, "end": 2, "text": "words", "speaker": None}],
                    "language": "en", "duration_seconds": 10.0, "execution": {}}
        return {"segments": input_data["segments"], "execution": {}}

    first = prepare_recording(archive.root, composite["recording_id"], {}, stage_runner=runner,
                              media_ops=media_ops)
    archive.write_summary(composite["recording_id"], "Whole call", first["transcript_revision"], True)
    revision = archive.get(composite["recording_id"])["transcript_revision"]
    second = prepare_recording(archive.root, composite["recording_id"], {}, stage_runner=runner,
                               media_ops=media_ops)
    assert second["reused_completed_pipeline"] is True
    assert second["transcript_revision"] == revision
    assert second["manifest"]["stages"]["summary"]["status"] == "ready"


def test_direct_composite_uses_parent_settings_and_reuses_shared_part(tmp_path):
    root = tmp_path / "archive"
    sources = [tmp_path / f"source-{i}.wav" for i in range(3)]
    for i, source in enumerate(sources): source.write_bytes(f"source-{i}".encode())
    archive = RecordingArchive(root)
    first_group = archive.import_files(sources[:2])
    (root / "settings.json").write_text(json.dumps({
        "model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
        "roles": {"asr": {"profile": "qwen", "model_id": "fixture-model"}},
    }), encoding="utf-8")
    media_ops, _ = _media_ops()
    calls = []
    observed_options = []

    def runner(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        part_id = Path(source).parents[2].name
        calls.append((part_id, stage))
        observed_options.append((stage, options))
        if stage == "asr":
            return {"segments": [{"id": "1", "start": 1, "end": 2, "text": "words", "speaker": None}],
                    "language": "en", "duration_seconds": 10.0, "execution": {}}
        return {"segments": input_data["segments"], "execution": {}}

    prepare_recording(root, first_group["recording_id"], {}, stage_runner=runner, media_ops=media_ops)
    asr_call = next(call for call in calls if call[1] == "asr")
    assert asr_call[0] == first_group["parts"][0]["part_id"]
    assert calls
    asr_options = next(options for stage, options in observed_options if stage == "asr")
    assert asr_options["profile"] == "qwen"
    assert asr_options["model_root"] == str(tmp_path / "models")

    second_group = archive.import_files([sources[0], sources[2]])
    before = len(calls)
    prepare_recording(root, second_group["recording_id"], {}, stage_runner=runner, media_ops=media_ops)
    assert len(calls) - before == 3
    assert calls.count((asr_call[0], "asr")) == 1
