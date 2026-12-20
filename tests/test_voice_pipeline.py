import json
from pathlib import Path
import pytest

from video_transcribe.archive import RecordingArchive
from video_transcribe.pipeline import PipelineFailure
from video_transcribe.speech_pipeline import run_speech


def test_windowed_cache_vectors_and_warm_resume(tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    recording_id = archive.import_file(source)["recording_id"]
    calls = []

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        calls.append((stage, options.get("output_kind")))
        if stage == "asr":
            return {
                "segments": [
                    {
                        "id": "w",
                        "start": 0,
                        "end": 4,
                        "text": "hello",
                        "words": [{"start": 0, "end": 4, "text": "hello"}],
                    }
                ]
            }
        if options.get("output_kind") == "intervals":
            return {
                "windows": [
                    {
                        "i": 0,
                        "l": 0,
                        "start": 0,
                        "end": 4,
                        "h": 4,
                        "ts": [{"start": 0, "end": 4, "speaker": 1}],
                    }
                ],
                "execution": {"engine": "fake"},
                "schema_version": 3,
            }
        if options.get("output_kind") == "voice_vectors":
            return {"vectors": {1: [[1.0, 0.0]]}, "execution": {"provider": "fake"}}
        return {"segments": input_data["segments"]}

    options = {"roles": {"diarization": {"wespeaker_model": "local.onnx"}}}
    result = run_speech(
        archive, recording_id, source, options, source_sha="hash", stage_runner=runner
    )
    word = result["segments"][0]["words"][0]
    assert (word["start"], word["end"], word["text"]) == (0, 4, "hello")
    assert result["execution"]["speaker_attribution"]["wespeaker"] == {
        "provider": "fake"
    }

    call_count = len(calls)
    resumed = run_speech(
        archive, recording_id, None, options, source_sha="hash", stage_runner=runner
    )
    assert len(calls) == call_count
    assert resumed["segments"][0]["text"] == "hello"


def test_wespeaker_empty_path_is_invalid(tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    recording_id = archive.import_file(source)["recording_id"]
    options = {"roles": {"diarization": {"wespeaker_model": ""}}}
    runner = lambda stage, *args, **kwargs: {"segments": []} if stage == "asr" else {}

    with pytest.raises(PipelineFailure) as caught:
        run_speech(
            archive,
            recording_id,
            source,
            options,
            source_sha="hash",
            stage_runner=runner,
        )
    assert caught.value.error["code"] == "configuration_invalid"


def test_windowed_diarization_defaults_to_model_root_wespeaker(tmp_path):
    from video_transcribe.models import StageUnavailable
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    recording_id = archive.import_file(source)["recording_id"]
    observed = []
    def runner(stage, _source, _workdir, options, **kwargs):
        if stage == "asr": return {"segments": [{"id": "s", "start": 0, "end": 1, "text": "hi"}]}
        observed.append(options)
        raise StageUnavailable(stage, "test_stop", "stop", cpu_approval_required=False)
    with pytest.raises(PipelineFailure):
        run_speech(archive, recording_id, source, {}, source_sha="hash", stage_runner=runner)
    assert observed[0]["output_kind"] == "intervals"
    assert observed[0]["wespeaker_model"] == str(Path(observed[0]["model_root"]) / "wespeaker" / "wespeaker.onnx")


def test_disabling_wespeaker_clears_inherited_model_path(tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    archive.root.joinpath("settings.json").write_text(json.dumps({"roles": {"diarization": {"wespeaker_model": "old.onnx"}}}), encoding="utf-8")
    recording_id = archive.import_file(source)["recording_id"]
    observed = []
    def runner(stage, _source, _workdir, options, **kwargs):
        if stage == "asr": return {"segments": [{"id": "s", "start": 0, "end": 1, "text": "hi"}]}
        observed.append(options)
        return {"segments": [{"id": "s", "start": 0, "end": 1, "text": "hi", "speaker": None}]}
    run_speech(archive, recording_id, source, {"roles": {"diarization": {"wespeaker_enabled": False}}}, source_sha="hash", stage_runner=runner)
    assert "wespeaker_model" not in observed[0]


def test_windowed_to_legacy_invalidates_only_diarization_cache(tmp_path):
    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    recording_id = archive.import_file(source)["recording_id"]
    calls = []

    def runner(stage, source, workdir, options, *, input_data=None, **kwargs):
        calls.append((stage, options.get("output_kind")))
        if stage == "asr":
            return {"segments": [{"id": "w", "start": 0, "end": 4, "text": "hi"}]}
        if options.get("output_kind") == "intervals" and "wespeaker_model" in options:
            return {
                "windows": [
                    {
                        "i": 0,
                        "l": 0,
                        "start": 0,
                        "end": 4,
                        "h": 4,
                        "ts": [{"start": 0, "end": 4, "speaker": 1}],
                    }
                ],
                "execution": {},
                "schema_version": 3,
            }
        if options.get("output_kind") == "voice_vectors":
            return {"vectors": {1: [[1.0, 0.0]]}, "execution": {}}
        if options.get("output_kind") == "intervals":
            return {"intervals": [{"start": 0, "end": 4, "speaker": "s"}]}
        return {"segments": input_data["segments"]}

    window_options = {"roles": {"diarization": {"wespeaker_model": "local.onnx"}}}
    run_speech(
        archive,
        recording_id,
        source,
        window_options,
        source_sha="same",
        stage_runner=runner,
    )
    checkpoints = archive.directory(recording_id) / "work" / "checkpoints"
    windows_text = (checkpoints / "intervals.json").read_text(encoding="utf-8")
    attribution_text = (checkpoints / "speaker_attribution.json").read_text(
        encoding="utf-8"
    )
    assert '"vectors"' not in windows_text
    assert '"vectors"' not in attribution_text

    call_count = len(calls)
    run_speech(
        archive, recording_id, source, {"roles": {"diarization": {"wespeaker_enabled": False}}}, source_sha="same", stage_runner=runner
    )
    new_calls = calls[call_count:]
    assert new_calls.count(("asr", None)) == 0
    assert new_calls.count(("diarization", "intervals")) == 1
