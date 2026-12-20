import json
from video_transcribe.archive import RecordingArchive
from video_transcribe.speech_pipeline import run_speech


def test_speech_pipeline_uses_legacy_diarization_segments_and_preliminary(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "normalized.wav"
    audio.write_bytes(b"audio")
    calls = []

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        calls.append((stage, options.get("output_kind")))
        if stage == "asr":
            return {
                "segments": [
                    {"id": "w1", "start": 0, "end": 1, "text": "hi", "words": ["hi"]}
                ]
            }
        if stage == "diarization":
            return {"segments": [{**input_data["segments"][0], "speaker": "speaker_1"}]}
        return {"segments": [{**input_data["segments"][0], "text": "Hi!"}]}

    result = run_speech(
        archive,
        item["recording_id"],
        audio,
        {},
        source_sha="source-hash",
        stage_runner=runner,
    )
    assert [name for name, _ in calls] == ["asr", "diarization", "punctuation"]
    assert calls[1][1] == "intervals"
    assert result["segments"][0]["id"] == "w1"
    assert result["segments"][0]["words"] == ["hi"]


def test_preliminary_only_runs_asr(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "normalized.wav"
    audio.write_bytes(b"audio")
    calls = []

    def runner(stage, *args, **kwargs):
        calls.append(stage)
        return {"segments": [{"id": "w1", "start": 0, "end": 1, "text": "hi"}]}

    result = run_speech(
        archive,
        item["recording_id"],
        audio,
        {},
        source_sha="source-hash",
        stage_runner=runner,
        preliminary=True,
    )
    assert calls == ["asr"]
    assert result["segments"][0]["text"] == "hi"
    assert (
        archive.get(item["recording_id"])["stages"]["pipeline"]["status"]
        == "preliminary_ready"
    )


def test_audio_none_reuses_completed_speech_checkpoints(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        if stage == "asr":
            return {"segments": [{"id": "a", "text": "x"}]}
        return {
            "segments": [
                {
                    **input_data["segments"][0],
                    **({"speaker": "s"} if stage == "diarization" else {"text": "X"}),
                }
            ]
        }

    run_speech(
        archive, item["recording_id"], audio, {}, source_sha="s", stage_runner=runner
    )
    result = run_speech(
        archive,
        item["recording_id"],
        None,
        {},
        source_sha="s",
        stage_runner=lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("unexpected model run")
        ),
    )
    assert result["segments"][0]["text"] == "X"


def test_gpu_diarization_failure_requests_cpu_consent(tmp_path):
    import pytest
    from video_transcribe.models import StageUnavailable
    from video_transcribe.pipeline import CPUApprovalRequired

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        if stage == "asr":
            return {"segments": [{"id": "a", "text": "x"}]}
        if stage == "diarization":
            raise StageUnavailable(
                stage, "device_unavailable", "gpu missing", cpu_approval_required=True
            )

    with pytest.raises(CPUApprovalRequired) as caught:
        run_speech(
            archive,
            item["recording_id"],
            audio,
            {},
            source_sha="s",
            stage_runner=runner,
        )
    assert caught.value.stage == "diarization"


def test_punctuation_rejects_changed_segment_order(tmp_path):
    import pytest
    from video_transcribe.pipeline import PipelineFailure

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        if stage == "asr":
            return {"segments": [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]}
        if stage == "diarization":
            return {"segments": input_data["segments"]}
        return {"segments": list(reversed(input_data["segments"]))}

    with pytest.raises(PipelineFailure, match="IDs"):
        run_speech(
            archive,
            item["recording_id"],
            audio,
            {},
            source_sha="s",
            stage_runner=runner,
        )


def test_policy_change_reuses_model_outputs(tmp_path, monkeypatch):
    import video_transcribe.diarization as diarization

    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    item = archive.import_file(source)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    calls = []

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        calls.append(stage)
        if stage == "asr":
            return {"segments": [{"id": "a", "text": "x"}]}
        if stage == "diarization":
            return {"intervals": [{"start": 0, "end": 1, "speaker": "s"}]}
        return {"segments": [dict(s) for s in input_data["segments"]]}

    monkeypatch.setattr(
        diarization,
        "process",
        lambda segments, intervals, **kw: {
            "segments": [dict(s) for s in segments],
            "decisions": [],
            "diagnostics": [],
        },
    )
    run_speech(
        archive, item["recording_id"], audio, {}, source_sha="s", stage_runner=runner
    )
    run_speech(
        archive,
        item["recording_id"],
        audio,
        {"attribution_policy": {"threshold": 0.7}},
        source_sha="s",
        stage_runner=runner,
    )
    assert calls.count("asr") == 1 and calls.count("diarization") == 1


def test_invalid_intervals_retry_reuses_asr_and_preserves_input_identity(tmp_path):
    import pytest
    from video_transcribe.pipeline import PipelineFailure

    source = tmp_path / "a.wav"
    source.write_bytes(b"fixture")
    archive = RecordingArchive(tmp_path / "archive")
    (archive.root / "settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_enabled": False}}}), encoding="utf-8")
    rid = archive.import_file(source)["recording_id"]
    calls = []

    def runner(stage, source, workdir, options, *, input_data, **kwargs):
        calls.append(stage)
        if stage == "asr":
            return {
                "segments": [
                    {
                        "id": "a",
                        "text": "ok",
                        "words": [{"start": 0, "end": 1, "text": "ok"}],
                    }
                ]
            }
        if stage == "diarization":
            return {
                "intervals": [
                    {
                        "start": 0,
                        "end": -1 if len(calls) == 2 else 1,
                        "speaker": "id-99",
                    }
                ]
            }
        return input_data

    def run(audio, **opts):
        roles = dict(opts.get("roles") or {})
        roles["punctuation"] = {**roles.get("punctuation", {}), "profile": "kontur_punctuation"}
        opts["roles"] = roles
        return run_speech(
            archive, rid, audio, opts, source_sha="s", stage_runner=runner
        )

    with pytest.raises(PipelineFailure) as bad:
        run(source)
    assert (
        bad.value.stage == "diarization"
        and bad.value.error["code"] == "invalid_stage_output"
    )
    assert not (
        archive.directory(rid) / "work" / "checkpoints" / "intervals.json"
    ).exists()
    first = run(source)
    second = run(None, attribution_policy={"turn_pause": 0.95})
    assert calls == ["asr", "diarization", "diarization", "punctuation"]
    assert (
        first["execution"]["speaker_attribution"]["fingerprint"]
        != second["execution"]["speaker_attribution"]["fingerprint"]
    )
    run(source, roles={"diarization": {"profile": "other_model", "wespeaker_enabled": False}})
    assert calls[4:] == ["diarization"]
    run(
        source,
        roles={
            "diarization": {"profile": "other_model", "wespeaker_enabled": False},
            "asr": {"profile": "gigaam"},
        },
    )
    assert calls[5:] == []
