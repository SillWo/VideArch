import pytest

from video_transcribe.models import adapters
from video_transcribe.models.registry import StageUnavailable, _call_adapter


def _adapter():
    return adapters.NemotronAdapter({"adapter": "nemotron", "model_id": "nvidia/Nemotron-3-Diarization",
                                     "weights": "Nemotron-3-Diarization.q8_0.gguf",
                                     "backend": "vulkan"})


def test_intervals_path_skips_asr_and_turn_assignment(monkeypatch, tmp_path):
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]})
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device",
                        lambda _id, **_kw: {"id": "gpu-1", "backend": "vulkan", "executable": "nemo"})
    monkeypatch.setattr("services.asr_engine._prepare_audio",
                        lambda *_a: (_ for _ in ()).throw(AssertionError("ASR audio path used")))
    monkeypatch.setattr("services.diarization.assign_speakers",
                        lambda *_a: (_ for _ in ()).throw(AssertionError("turn mapping used")))
    monkeypatch.setattr("services.diarization._run_diarization_device",
                        lambda audio, device, model, cancelled=None: {
                            "effectiveDevice": {"id": device["id"], "backend": device["backend"]},
                            "intervals": [{"start": 0.1, "end": 0.5, "speaker": 2}]})
    result = _adapter().run_stage("diarization", "source.wav", tmp_path,
                                  {"device": "gpu", "output_kind": "intervals"})
    assert result["intervals"] == [{"start": 0.1, "end": 0.5, "speaker": 2}]
    assert result["schema_version"] == 2
    assert result["execution"]["speaker_limit"] == 8


def test_native_invalid_json_failure_does_not_request_cpu_approval(monkeypatch, tmp_path):
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]})
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device",
                        lambda _id, **_kw: {"id": "gpu-1", "backend": "vulkan", "executable": "nemo"})
    from services.task_errors import TaskFailure
    monkeypatch.setattr("services.diarization._run_diarization_device",
                        lambda *_a, **_kw: (_ for _ in ()).throw(TaskFailure("bad json", "diarization_failed")))
    with pytest.raises(StageUnavailable) as err:
        _call_adapter(_adapter().profile, "diarization", "unused", tmp_path,
                      {"device": "gpu", "output_kind": "intervals"}, None, None, None)
    assert not err.value.cpu_approval_required


def test_cancelled_native_failure_does_not_request_cpu_approval(monkeypatch, tmp_path):
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]})
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device",
                        lambda _id, **_kw: {"id": "gpu-1", "backend": "vulkan", "executable": "nemo"})
    from services.task_errors import TaskFailure
    monkeypatch.setattr("services.diarization._run_diarization_device",
                        lambda *_a, **_kw: (_ for _ in ()).throw(TaskFailure("cancelled", "cancelled")))
    with pytest.raises(StageUnavailable) as err:
        _call_adapter(_adapter().profile, "diarization", "unused", tmp_path,
                      {"device": "gpu", "output_kind": "intervals"}, None, None, None)
    assert not err.value.cpu_approval_required


def test_segment_normalization_preserves_attribution_metadata():
    source = {"id": "x", "text": "old", "speaker_ids": [1, 2],
              "relations": [{"type": "overlap"}], "attribution": {"confidence": 0.8}}
    result = adapters._segments([source])[0]
    assert result["speaker_ids"] == [1, 2]
    assert result["relations"] == source["relations"]
    assert result["attribution"] == source["attribution"]
