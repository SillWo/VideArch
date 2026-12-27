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


def test_local_voice_rerun_refines_one_word_and_reuses_attribution(tmp_path):
    import math

    source = tmp_path / "audio.wav"
    source.write_bytes(b"audio")
    archive = RecordingArchive(tmp_path / "archive")
    recording_id = archive.import_file(source)["recording_id"]
    calls = []
    vector_calls = 0
    e1 = [1.0] + [0.0] * 255
    e2 = [0.0, 1.0] + [0.0] * 254

    def runner(stage, _source, _workdir, options, *, input_data=None, **kwargs):
        nonlocal vector_calls
        kind = options.get("output_kind")
        calls.append((stage, kind, input_data))
        if stage == "asr":
            words = [
                {"word_id": "w1", "start": 1.8, "end": 2.2, "text": "first"},
                {"word_id": "w2", "start": 13.8, "end": 14.2, "text": "target"},
                {"word_id": "w3", "start": 47.8, "end": 48.2, "text": "last"},
            ]
            return {"segments": [{"id": "s", "start": 1.8, "end": 48.2,
                                   "text": "first target last", "words": words}]}
        if kind == "intervals":
            return {
                "windows": [{"i": 0, "l": 0, "start": 0, "end": 90, "h": 90,
                             "ts": [{"start": 0, "end": 36.16, "speaker": 1},
                                    {"start": 40, "end": 76.16, "speaker": 2}]}],
                "execution": {}, "schema_version": 3,
            }
        if kind == "voice_vectors":
            vector_calls += 1
            requested = input_data["spans"]
            vectors = {}
            for key, spans in requested.items():
                count = max(1, math.ceil(sum(b - a for a, b in spans) / 600))
                if vector_calls == 1 and int(key) == 1:
                    values = [e1.copy() for _ in range(count)]
                    if len(values) >= 3:
                        values[2] = e2.copy()
                elif vector_calls == 1:
                    values = [e2.copy() for _ in range(count)]
                else:
                    values = [e2.copy() for _ in range(count)]
                vectors[int(key)] = values
            return {"vectors": vectors, "execution": {"provider": "fake"}}
        if kind == "voice_window":
            center, duration = input_data["center"], input_data["duration"]
            start = min(max(center - duration / 2, 0), 90 - duration)
            end = start + duration
            channel = 3 if duration == 30 else 5
            return {"window": {"i": 0, "l": start, "start": start, "end": end,
                               "h": end,
                               "ts": [{"start": start, "end": end, "speaker": channel}]},
                    "execution": {"full_attention": True}}
        return {"segments": input_data["segments"]}

    options = {"roles": {"diarization": {"wespeaker_model": "local.onnx"}}}
    result = run_speech(
        archive, recording_id, source, options, source_sha="hash", stage_runner=runner
    )
    words = {
        word.get("id", word.get("word_id")): word
        for segment in result["segments"]
        for word in segment.get("words", [])
    }
    assert words["w1"]["attribution"]["speaker"] == "speaker_1"
    assert words["w2"]["attribution"]["speaker"] == "speaker_2"
    assert words["w3"]["attribution"]["speaker"] == "speaker_2"
    assert (words["w2"]["start"], words["w2"]["end"], words["w2"]["text"]) == (
        13.8, 14.2, "target"
    )
    assert sum(stage == "diarization" and kind == "voice_window" for stage, kind, _ in calls) == 2
    checkpoints = archive.directory(recording_id) / "work" / "checkpoints"
    for name in ("intervals.json", "speaker_attribution.json"):
        assert '"vectors"' not in (checkpoints / name).read_text(encoding="utf-8")
    call_count = len(calls)
    resumed = run_speech(
        archive, recording_id, None, options, source_sha="hash", stage_runner=runner
    )
    assert len(calls) == call_count
    assert resumed["segments"] == result["segments"]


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
