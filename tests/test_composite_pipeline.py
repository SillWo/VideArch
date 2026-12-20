"""Focused contract checks for composite PCM assembly."""

import json
import wave
from pathlib import Path
from video_transcribe.archive import RecordingArchive
from video_transcribe.composite_pipeline import prepare_composite
from video_transcribe.pipeline import PipelineFailure
import pytest

from video_transcribe.composite_audio import concatenate_pcm


def test_composite_joint_pcm_has_no_synthetic_gap(tmp_path):
    paths = []
    for i, sample in enumerate((111, 222)):
        path = tmp_path / f"{i}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(sample.to_bytes(2, "little", signed=True) * 160)
        paths.append(path)
    result = concatenate_pcm(paths, tmp_path / "all.wav")
    with wave.open(result["path"], "rb") as wav:
        samples = wav.readframes(320)
    assert samples[:2] == (111).to_bytes(2, "little", signed=True)
    assert samples[320:322] == (222).to_bytes(2, "little", signed=True)
    assert result["duration_seconds"] == 0.02


def test_composite_e2e_runs_joint_speech_once_and_projects_word_spans(
    tmp_path, monkeypatch
):
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    files = [tmp_path / f"p{i}.wav" for i in range(3)]
    for i, path in enumerate(files):
        path.write_bytes(f"source{i}".encode())
    parent = archive.import_files(files)
    calls = []

    def probe(_):
        return {
            "kind": "audio",
            "duration_seconds": 1.0,
            "streams": [],
            "date_candidates": [],
        }

    def audio(_, workdir, **_kw):
        path = Path(workdir) / "normalized.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\1\0" * 16000)
        return {"path": str(path), "duration_seconds": 1.0}

    def compress(_, outdir, **_kw):
        d = Path(outdir) / "media"
        d.mkdir(parents=True, exist_ok=True)
        p = d / "small.mkv"
        p.write_bytes(b"media")
        return {
            "path": "media/small.mkv",
            "kind": "audio",
            "duration_seconds": 1.0,
            "size_bytes": 5,
        }

    def speech(*args, **kwargs):
        calls.append(kwargs["parts"])
        return {
            "segments": [
                {
                    "id": "s1",
                    "start": 0.8,
                    "end": 1.2,
                    "text": "bridge",
                    "speaker": "voice-a",
                    "words": [{"text": "bridge", "start": 0.8, "end": 1.2}],
                }
            ],
            "execution": {"profile": "joint"},
            "language": "en",
            "duration_seconds": 3.0,
        }

    monkeypatch.setattr("video_transcribe.speech_pipeline.run_speech", speech)
    ops = {"probe_media": probe, "prepare_audio": audio, "compress_media": compress}
    result = prepare_composite(
        archive, parent["recording_id"], {}, None, None, media_ops=ops
    )
    assert len(calls) == 1 and [p["offset_seconds"] for p in calls[0]] == [
        0.0,
        1.0,
        2.0,
    ]
    assert result["transcript_revision"] == 1
    trans = archive.get(parent["recording_id"])
    assert len(trans["parts"]) == 3
    pa = archive.part_archive(parent["recording_id"])
    first = __import__("json").loads(
        (pa.directory(trans["parts"][0]["part_id"]) / "transcript.json").read_text()
    )["segments"]
    assert first[0]["speaker_scope"] == "meeting"
    spans = first[0]["words"][0]["media_spans"]
    assert [s["part_id"] for s in spans] == [p["part_id"] for p in trans["parts"][:2]]
    assert spans[0]["local_start"] == pytest.approx(0.8)
    assert spans[0]["local_end"] == pytest.approx(1.0)
    assert spans[1]["local_start"] == pytest.approx(0.0)
    assert spans[1]["local_end"] == pytest.approx(0.2)


def test_composite_resume_reuses_published_revision(tmp_path, monkeypatch):
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    files = [tmp_path / f"r{i}.wav" for i in range(2)]
    for i, path in enumerate(files):
        path.write_bytes(f"resume{i}".encode())
    manifest = archive.import_files(files)
    calls = []

    def probe(_):
        return {
            "kind": "audio",
            "duration_seconds": 1.0,
            "streams": [],
            "date_candidates": [],
        }

    def audio(_, workdir, **_kw):
        path = Path(workdir) / "audio.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * 16000)
        return {"path": str(path), "duration_seconds": 1.0}

    def compress(_, outdir, **_kw):
        path = Path(outdir) / "media" / "c.mkv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return {"path": "media/c.mkv", "kind": "audio", "duration_seconds": 1.0}

    def speech(*_args, **_kwargs):
        calls.append(1)
        return {
            "segments": [
                {"id": "a", "start": 0.1, "end": 0.3, "text": "hi", "speaker": "v"}
            ],
            "execution": {},
            "duration_seconds": 2.0,
        }

    monkeypatch.setattr("video_transcribe.speech_pipeline.run_speech", speech)
    ops = {"probe_media": probe, "prepare_audio": audio, "compress_media": compress}
    first = prepare_composite(
        archive, manifest["recording_id"], {}, None, None, media_ops=ops
    )
    revision = first["transcript_revision"]
    second = prepare_composite(
        archive, manifest["recording_id"], {}, None, None, media_ops=ops
    )
    assert calls == [1]
    assert second["transcript_revision"] == revision
    assert second["reused_completed_pipeline"] is True


def test_joint_gpu_failure_resume_replay_and_cancellation(tmp_path):
    import json
    from video_transcribe.models import StageUnavailable
    from video_transcribe.pipeline import CPUApprovalRequired, prepare_recording
    from video_transcribe.cli import _read_transcript

    archive = RecordingArchive(tmp_path / "archive")

    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    paths = [tmp_path / "a.wav", tmp_path / "b.wav"]
    for i, path in enumerate(paths):
        with wave.open(str(path), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", ""))
            w.writeframes(bytes([i, 0]) * 16000)
    item = archive.import_files(paths)
    rid = item["recording_id"]
    folder = archive.directory(rid)
    calls = []
    events = []
    seen = []

    def runner(stage, audio, workdir, options, *, input_data, **kwargs):
        calls.append((stage, options["device"]))
        if stage == "asr":
            assert options["profile"] == "gigaam"
            with wave.open(audio, "rb") as wav:
                assert wav.getnframes() == 32000
            return {
                "segments": [
                    {
                        "id": "s",
                        "text": "abc xyz",
                        "words": [
                            {"text": "abc", "start": 0.75, "end": 1.1},
                            {"text": "xyz", "start": 1.15, "end": 1.5},
                        ],
                    }
                ]
            }
        if stage == "diarization":
            assert options["output_kind"] == "intervals"
            if options["device"] == "gpu":
                raise StageUnavailable(stage, "device_unavailable", "GPU lost")
            return {"intervals": [{"speaker": "arbitrary", "start": 0, "end": 2}]}
        assert stage == "punctuation"
        return input_data

    def compress(source, folder, **kwargs):
        seen.append(source)
        return {
            "path": "media/" + Path(source).name,
            "kind": "audio",
            "duration_seconds": 1.0,
        }

    ops = {
        "probe_media": lambda path: {
            "kind": "audio",
            "duration_seconds": 1.0,
            "streams": [],
            "date_candidates": [],
        },
        "prepare_audio": lambda path, *a, **kw: {"path": str(path)},
        "compress_media": compress,
    }
    options = {"roles": {"asr": {"profile": "gigaam"}}}

    def run(**kwargs):
        return prepare_recording(
            archive.root,
            rid,
            dict(options),
            stage_runner=runner,
            media_ops=ops,
            progress=events.append,
            **kwargs,
        )

    with pytest.raises(PipelineFailure) as cancelled:
        run(cancelled=lambda: len(seen) == 1)
    assert cancelled.value.error["code"] == "cancelled"
    assert archive.get(rid)["parts"][1]["status"] == "cancelled"
    assert not calls
    with pytest.raises(CPUApprovalRequired, match="GPU lost"):
        run()
    assert not json.loads((folder / "transcript.json").read_text())["segments"]
    assert archive.get(rid)["transcript_revision"] == 0
    assert calls == [("asr", "gpu"), ("diarization", "gpu")]
    assert len(seen) == 2 and any(
        e.get("part_id") == item["parts"][1]["part_id"] for e in events
    )
    options["cpu_approved_stages"] = ["diarization"]
    result = run()
    assert result["status"] == "awaiting_summary"
    assert calls[2:] == [("diarization", "cpu"), ("punctuation", "gpu")]
    doc = _read_transcript(archive, rid, view="detailed")
    assert doc["decisions_available"]
    assert doc["segments"][0]["global_end"] == pytest.approx(1.1)
    assert doc["segments"][0]["local_end"] == 1
    assert doc["segments"][1]["local_start"] == pytest.approx(0.15)
    assert [s["speaker"] for s in doc["segments"]] == ["speaker_1", "speaker_1"]
    assert [s["words"][0]["decision"]["speaker"] for s in doc["segments"]] == [
        "speaker_1",
        "speaker_1",
    ]
    archive.write_summary(rid, "summary", doc["transcript_revision"], True)
    assert run()["manifest"]["stages"]["summary"]["status"] == "ready"
    archive.delete_media(rid)
    assert all(not path.exists() for path in seen)
    options["attribution_policy"] = {"turn_pause": 0.72}
    options["reprocess"] = True
    new = run()
    assert len(calls) == 4
    assert new["transcript_revision"] > doc["transcript_revision"]
    assert new["manifest"]["stages"]["summary"]["status"] == "stale"
    before = json.loads((folder / "transcript.json").read_text())
    options["roles"]["diarization"] = {"profile": "other"}
    with pytest.raises(PipelineFailure) as missing:
        run()
    assert missing.value.error["part_id"] == item["parts"][0]["part_id"]
    assert before == json.loads((folder / "transcript.json").read_text())
