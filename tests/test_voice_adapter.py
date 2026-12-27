import hashlib

import pytest

from video_transcribe.models import adapters, voice_adapter
from video_transcribe.models.registry import StageUnavailable


def test_voice_vectors_calls_extractor_and_normalizes_span_keys(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")
    digest = hashlib.sha256(b"stub").hexdigest()
    monkeypatch.setattr(voice_adapter, "WE_SPEAKER_SHA256", digest)
    calls = {}

    def extract(source, spans, path, **kwargs):
        calls.update(source=source, spans=spans, path=path, kwargs=kwargs)
        return {3: [[0.1, 0.2]]}

    monkeypatch.setattr(
        "video_transcribe.diarization.wespeaker.extract_vectors", extract
    )
    result = adapters.NemotronAdapter({}).run_stage(
        "diarization",
        "a.wav",
        tmp_path,
        {
            "output_kind": "voice_vectors",
            "wespeaker_model": str(model),
            "wespeaker_provider": "CUDAExecutionProvider",
        },
        input_data={"spans": {"3": [[1, 2]]}},
    )
    assert result["vectors"] == {3: [[0.1, 0.2]]}
    assert calls["spans"] == {3: [[1, 2]]}
    assert calls["kwargs"]["provider"] == "CUDAExecutionProvider"
    assert result["execution"]["requested"]["backend"] == "cuda"
    assert result["execution"]["effective"]["backend"] == "cuda"


@pytest.mark.parametrize(
    "options,code",
    [
        ({"wespeaker_provider": "CPUExecutionProvider"}, "configuration_invalid"),
        ({}, "model_unavailable"),
    ],
)
def test_voice_vectors_rejects_bad_provider_or_missing_model(
    monkeypatch, tmp_path, options, code
):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")
    monkeypatch.setattr(
        voice_adapter, "WE_SPEAKER_SHA256", hashlib.sha256(b"stub").hexdigest()
    )
    if code == "model_unavailable":
        model = tmp_path / "missing.onnx"
    with pytest.raises(StageUnavailable) as err:
        voice_adapter.run_voice_vectors("diarization", "a.wav", {}, model, options)
    assert err.value.code == code


def test_voice_vectors_rejects_wrong_model_hash(tmp_path):
    model = tmp_path / "wrong-hash.onnx"
    model.write_bytes(b"not the approved model")
    with pytest.raises(StageUnavailable) as err:
        voice_adapter.run_voice_vectors("diarization", "a.wav", {}, model, {})
    assert err.value.code == "configuration_invalid"
    assert not err.value.cpu_approval_required


def test_voice_vectors_cancelled_never_falls_back_to_cpu(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"stub")
    monkeypatch.setattr(
        voice_adapter, "WE_SPEAKER_SHA256", hashlib.sha256(b"stub").hexdigest()
    )
    monkeypatch.setattr(
        "video_transcribe.diarization.wespeaker.extract_vectors",
        lambda *_a, **_kw: (_ for _ in ()).throw(InterruptedError("cancel")),
    )
    with pytest.raises(StageUnavailable) as err:
        voice_adapter.run_voice_vectors("diarization", "a.wav", {}, model, {})
    assert err.value.code == "cancelled"
    assert not err.value.cpu_approval_required


def test_interval_wespeaker_routes_to_window_inference(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "services.diarization_runtime.diarization_options",
        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]},
    )
    monkeypatch.setattr(
        "services.diarization_runtime.resolve_diarization_device",
        lambda *_a, **_kw: {"id": "gpu-1", "backend": "vulkan", "executable": "nemo"},
    )
    monkeypatch.setattr(
        "services.diarization._run_diarization_device",
        lambda path, device, model, **kw: {
            "intervals": [{"start": 1, "end": 2, "speaker": 1}],
            "effectiveDevice": device,
        },
    )

    def windows(source, workdir, infer, **kwargs):
        assert infer("window.wav")[0]["speaker"] == 1
        return [{"i": 0}]

    monkeypatch.setattr("video_transcribe.diarization.windows.run_windows", windows)
    result = adapters.NemotronAdapter(
        {"model_id": "nemotron", "backend": "vulkan"}
    ).run_stage(
        "diarization",
        "source.wav",
        tmp_path,
        {"device": "gpu", "output_kind": "intervals", "wespeaker_model": "enabled"},
    )
    assert result["windows"] == [{"i": 0}]
    assert result["schema_version"] == 3
    assert "speaker_limit" not in result["execution"]
    assert result["execution"]["full_attention"] is True


def test_local_voice_window_routes_full_attention_and_preserves_absolute_time(
    monkeypatch, tmp_path
):
    import wave

    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 40 * 16000)
    monkeypatch.setattr(
        "services.diarization_runtime.diarization_options",
        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]},
    )
    monkeypatch.setattr(
        "services.diarization_runtime.resolve_diarization_device",
        lambda *_a, **_kw: {"id": "gpu-1", "backend": "vulkan", "executable": "nemo"},
    )
    calls = []

    def infer(path, device, model, **kwargs):
        with wave.open(path, "rb") as clip:
            calls.append((clip.getnframes() / clip.getframerate(), kwargs["full_attention"]))
        return {"intervals": [{"start": 1, "end": 2, "speaker": 2}], "effectiveDevice": device}

    monkeypatch.setattr("services.diarization._run_diarization_device", infer)
    result = adapters.NemotronAdapter(
        {"model_id": "nemotron", "backend": "vulkan"}
    ).run_stage(
        "diarization", source, tmp_path,
        {"device": "gpu", "backend": "vulkan", "output_kind": "voice_window"},
        input_data={"center": 39, "duration": 30},
    )
    assert result["window"]["l"] == 10
    assert result["window"]["h"] == 40
    assert result["window"]["ts"] == [{"start": 11, "end": 12, "speaker": 2}]
    assert calls == [(30, True)]
    assert result["execution"]["full_attention"] is True
    assert not list(tmp_path.glob("diarization-review-*.wav"))


def test_local_window_helper_rejects_bad_duration_and_cleans_on_cancel(tmp_path):
    import wave

    from video_transcribe.diarization.local_window import run_local_window

    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 20 * 16000)
    with pytest.raises(ValueError):
        run_local_window(source, tmp_path, 10, 15, lambda _: [])
    with pytest.raises(InterruptedError):
        run_local_window(
            source, tmp_path, 10, 16,
            lambda _: (_ for _ in ()).throw(InterruptedError("cancel")),
        )
    assert not list(tmp_path.glob("diarization-review-*.wav"))


def test_local_window_clamps_last_interval_to_fractional_wav_boundary(tmp_path):
    import wave

    from video_transcribe.diarization.local_window import run_local_window

    source = tmp_path / "fractional.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * (16 * 16000 + 1))
    window = run_local_window(
        source,
        tmp_path,
        16.0000625,
        16.0,
        lambda _: [{"start": 0, "end": 16, "speaker": 1}],
    )
    assert window["h"] == (16 * 16000 + 1) / 16000
    assert window["ts"][0]["start"] >= window["l"]
    assert window["ts"][0]["end"] <= window["h"]
