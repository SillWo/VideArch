import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from video_transcribe.models import StageUnavailable, list_profiles, run_stage
from video_transcribe.models import adapters
from video_transcribe.models.worker import invoke_worker


class FakeAdapter:
    def __init__(self, _profile): pass
    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        if input_data.get("raise"):
            raise StageUnavailable(stage, "source_invalid", "Не удалось прочитать файл «встреча 🎬.wav» — ошибка 🛑.",
                                   cpu_approval_required=False)
        return {"segments": input_data["segments"], "execution": {"effective": {"device": options["device"]}}}


def test_registry_lists_all_five_without_loading_ml_modules():
    profiles = list_profiles()
    assert {"qwen", "parakeet", "whisper", "nemotron", "kontur_punctuation"} <= set(profiles)
    assert "torch" not in sys.modules


def test_profile_config_selects_weights_and_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(adapters, "create_adapter", lambda name, profile: FakeAdapter(profile))
    cfg = {"profiles": {"fake_asr": {"stage": "asr", "adapter": "fake", "model_id": "custom",
                                         "weights": "weights.bin", "runtime_python": "current", "backend": "cuda"}}}
    result = run_stage("asr", "unused", tmp_path, {"profile": "fake_asr", "model_config": cfg, "device": "cpu"},
                       input_data={"segments": []})
    assert result["execution"]["model"] == "custom"
    assert result["execution"]["effective"]["device"] == "cpu"


def test_nemotron_gpu_rejects_cpu_resolution_before_inference(monkeypatch, tmp_path):
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]})
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device",
                        lambda _device, **_kwargs: {"id": "cpu", "backend": "cpu"})
    ran = []
    monkeypatch.setattr("services.diarization.run_diarization", lambda *a, **k: ran.append(True))
    with pytest.raises(StageUnavailable):
        adapters.NemotronAdapter({"model_id": "nvidia/Nemotron-3-Diarization", "weights": "Nemotron-3-Diarization.q8_0.gguf"}).run_stage(
            "diarization", "input.mp4", tmp_path, {"device": "gpu"}, input_data={"segments": []})
    assert ran == []


def test_nemotron_emits_turns_without_collapsing_ambiguous_speakers(monkeypatch, tmp_path):
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: {"devices": [{"id": "gpu-1", "backend": "vulkan", "available": True}]})
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device",
                        lambda _device, **_kwargs: {"id": "gpu-1", "backend": "vulkan"})
    monkeypatch.setattr("services.asr_engine._prepare_audio", lambda _source, _workdir: Path("prepared.wav"))
    monkeypatch.setattr("services.diarization.run_diarization", lambda *_a, **_k: {
        "effectiveDevice": {"id": "gpu-1", "backend": "vulkan"},
        "intervals": [{"start": 0, "end": 2, "speaker": 1}, {"start": 0, "end": 2, "speaker": 2}]})
    rows = [{"id": "source-1", "start": 0.1, "end": 1.8, "text": "hello", "speaker": None,
             "words": [{"text": "hello", "start": 0.2, "end": 0.7}]}]
    result = adapters.NemotronAdapter({"model_id": "nvidia/Nemotron-3-Diarization", "weights": "Nemotron-3-Diarization.q8_0.gguf"}).run_stage(
        "diarization", "input.mp4", tmp_path, {"device": "gpu"}, input_data={"segments": rows})
    assert result["segments"][0]["id"] == "source-1"
    assert result["segments"][0]["speaker"] is None
    assert result["segments"][0]["speaker_ids"] == [1, 2]
    assert result["segments"][0]["words"] == rows[0]["words"]


def test_nemotron_custom_executable_dispatches_without_pinned_runtime_and_splits_words(monkeypatch, tmp_path):
    model_path, executable = tmp_path / "custom.gguf", tmp_path / "nemo-speech"
    model_path.write_bytes(b"model")
    executable.write_bytes(b"runtime")
    monkeypatch.setattr("services.diarization_runtime.diarization_options",
                        lambda: (_ for _ in ()).throw(AssertionError("pinned inventory used")))
    def resolve(requested, **kwargs):
        assert requested == "auto"
        assert kwargs["model_path"] == model_path
        assert kwargs["executable_override"] == executable
        return {"id": "gpu-1", "name": "GPU", "backend": "vulkan", "deviceIndex": 0,
                "executable": "pinned"}
    monkeypatch.setattr("services.diarization_runtime.resolve_diarization_device", resolve)
    monkeypatch.setattr("services.asr_engine._prepare_audio", lambda _source, _workdir: Path("prepared.wav"))
    words = [{"text": "один", "start": 0.1, "end": 0.3},
             {"text": "два", "start": 0.4, "end": 0.6},
             {"text": "три", "start": 0.7, "end": 0.9}]
    monkeypatch.setattr("services.diarization._run_diarization_device", lambda _audio, device, model_resolver: (
        assert_custom_device(device, executable, model_resolver, model_path)))
    monkeypatch.setattr("services.diarization.assign_speakers", lambda *_args, **_kwargs: [
        {"start": 0.1, "end": 0.6, "text": "один два", "speakerIds": [1]},
        {"start": 0.7, "end": 0.9, "text": "три", "speakerIds": [2]},
    ])
    result = adapters.NemotronAdapter({"model_id": "custom-nemotron", "weights": str(model_path),
                                       "executable": str(executable), "backend": "vulkan"}).run_stage(
        "diarization", "input.wav", tmp_path, {"device": "gpu"},
        input_data={"segments": [{"id": "source", "start": 0.1, "end": 0.9,
                                   "text": "один два три", "speaker": None, "words": words}]})
    assert [row["words"] for row in result["segments"]] == [words[:2], words[2:]]


def assert_custom_device(device, executable, model_resolver, model_path):
    assert device["executable"] == str(executable.resolve())
    assert model_resolver() == model_path.resolve()
    return {"effectiveDevice": {"id": device["id"], "backend": device["backend"]}, "intervals": []}


def test_custom_nemotron_runtime_resolves_without_installed_pinned_executable(monkeypatch, tmp_path):
    from services import diarization_runtime as runtime
    model_path, executable = tmp_path / "custom.gguf", tmp_path / "nemo-speech"
    model_path.write_bytes(b"model")
    executable.write_bytes(b"runtime")
    gpu = {"vendorId": 0x1002, "id": "gpu-1", "name": "AMD Radeon", "vulkanIndex": 0}
    doctor = {"version": runtime.VERSION, "features": {"diarization": True, "backend_vulkan": True},
              "accelerator_available": True, "driver_runtime_compatible": True,
              "devices": [{"name": "Vulkan0", "description": "AMD Radeon", "type": "GPU"}]}
    monkeypatch.setattr(runtime, "_inventory", lambda: [gpu])
    monkeypatch.setattr(runtime, "_doctor", lambda *_args, **_kwargs: doctor)
    monkeypatch.setattr(runtime, "_runtime_valid", lambda *_args: True)
    monkeypatch.setattr(runtime, "find_diarization_executable",
                        lambda _backend: (_ for _ in ()).throw(AssertionError("pinned executable lookup used")))
    selected = runtime.resolve_diarization_device("gpu-1", model_path=model_path,
                                                  executable_override=executable, backend="vulkan")
    assert selected["executable"] == str(executable.resolve())
    assert selected["modelPath"] == model_path.resolve()
    assert selected["deviceIndex"] == 0


def test_whisper_cpp_adapter_forwards_custom_executable(monkeypatch, tmp_path):
    seen = {}
    class Model:
        executable = "custom-whisper.exe"
        def __init__(self, model_name, **kwargs): seen.update(model_name=model_name, **kwargs)
        def transcribe(self, *_args, **_kwargs):
            from services.whisper_cpp import WhisperCppSegment
            return [WhisperCppSegment(0, 1, "hello")], SimpleNamespace(language="en")
    monkeypatch.setattr("services.whisper_cpp.WhisperCppModel", Model)
    result = adapters.AsrAdapter({"model_id": "whisper-cpp", "weights": "small",
                                  "executable": str(tmp_path / "custom-whisper.exe"),
                                  "backend": "vulkan"}).run_stage(
        "asr", "input.wav", tmp_path, {"device": "gpu", "backend": "vulkan"})
    assert seen["executable"] == str(tmp_path / "custom-whisper.exe")
    assert result["segments"][0]["text"] == "hello"


def test_strict_qwen_gpu_alignment_failure_never_retries_cpu(monkeypatch):
    class Model:
        effective_device = "vulkan"
        def __init__(self, *args, **kwargs):
            assert kwargs["allow_cpu_fallback"] is False
            assert kwargs["verify_gpu"] is True
        def transcribe(self, *args, **kwargs):
            raise StageUnavailable("asr", "device_unavailable", "GPU failed")
    monkeypatch.setattr("services.asr_engine.NewAsrModel", Model)
    with pytest.raises(StageUnavailable):
        adapters.AsrAdapter({"model_id": "qwen3-asr-1.7b"}).run_stage(
            "asr", "audio.wav", ".", {"device": "vulkan"})


def test_strict_qwen_alignment_failure_does_not_call_cpu_worker(monkeypatch):
    from services.asr_engine import NewAsrModel
    from services.task_errors import TaskFailure
    model = NewAsrModel("qwen3-asr-1.7b", "cuda", allow_cpu_fallback=False)
    calls = []
    monkeypatch.setattr("services.asr_engine._prepare_audio", lambda _src, _workspace: Path("audio.wav"))
    # A worker error is raised on the CUDA align invocation; assert no second CPU attempt.
    def run_alignment(mode, *_args, **kwargs):
        calls.append((mode, kwargs.get("device")))
        if mode == "transcribe":
            return {"segments": [{"start": 0, "end": 1, "text": "hi"}], "language": "ru", "duration": 1,
                    "effective_device": "cuda", "effective_backend": "cuda", "precision": "F16"}
        raise TaskFailure("alignment GPU failed", "device_error", stage="alignment")
    monkeypatch.setattr(model, "_run_worker", run_alignment)
    with pytest.raises(TaskFailure):
        model.transcribe("audio.wav", language="ru", word_timestamps=True)
    assert calls == [("transcribe", None), ("align", "cuda")]


def test_explicit_cpu_is_passed_as_authorized_device(monkeypatch):
    seen = {}
    class Model:
        effective_device = "cpu"
        effective_backend = "fake cpu"
        diagnostics = {}
        def __init__(self, model_id, device, **kwargs):
            seen.update(device=device, fallback=kwargs["allow_cpu_fallback"], verify=kwargs["verify_gpu"])
        def transcribe(self, *args, **kwargs):
            from services.asr_engine import WorkerStats
            return [], WorkerStats("ru", 1.0, 3.0)
    monkeypatch.setattr("services.asr_engine.NewAsrModel", Model)
    result = adapters.AsrAdapter({"model_id": "qwen3-asr-1.7b"}).run_stage(
        "asr", "audio.wav", ".", {"device": "cpu"})
    assert seen == {"device": "cpu", "fallback": True, "verify": False}
    assert result["execution"]["effective"]["device"] == "cpu"


def test_custom_asr_paths_and_phase_runtimes_reach_worker_cli(monkeypatch, tmp_path):
    from services.asr_engine import NewAsrModel

    captured = []
    class StopBeforeWorker:
        def __init__(self, command, **_kwargs):
            captured.append(command)
            raise RuntimeError("captured worker command")

    monkeypatch.setattr("services.asr_engine.subprocess.Popen", StopBeforeWorker)
    paths = {name: str(tmp_path / name) for name in ("qwen.gguf", "parakeet", "lang.gguf", "aligner")}
    model = NewAsrModel("parakeet-tdt-0.6b-v3", "directml", allow_cpu_fallback=False,
                        verify_gpu=True, runtime_pythons_override={
                            "transcribe": "D:/runtime/asr/python.exe", "language-id": "D:/runtime/native/python.exe",
                            "aligner": "D:/runtime/align/python.exe"},
                        model_path_override=paths["qwen.gguf"], model_dir_override=paths["parakeet"],
                        language_model_override=paths["lang.gguf"], aligner_dir_override=paths["aligner"])
    phases = [("transcribe", "--model-dir", paths["parakeet"]),
              ("language-id", "--language-model", paths["lang.gguf"]),
              ("align", "--aligner-dir", paths["aligner"])]
    for mode, flag, value in phases:
        with pytest.raises(RuntimeError, match="captured worker command"):
            model._run_worker(mode, Path("input.wav"), tmp_path, language="ru",
                              segments_path=Path("segments.json") if mode == "align" else None,
                              device="directml" if mode == "transcribe" else "vulkan" if mode == "language-id" else "cpu")
        command = captured[-1]
        assert Path(command[0]).as_posix().lower() == {"transcribe": "d:/runtime/asr/python.exe",
                                                       "language-id": "d:/runtime/native/python.exe",
                                                       "align": "d:/runtime/align/python.exe"}[mode]
        assert command[command.index(flag) + 1] == value


def test_migraphx_is_canonical_provider_and_fused_kernel_is_gpu_proof(monkeypatch):
    from video_transcribe.models.punctuation_onnx import available_provider, validate_profile
    class Ort:
        @staticmethod
        def get_available_providers(): return ["CPUExecutionProvider", "MIGraphXExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", Ort)
    assert available_provider("migraphx") == "MIGraphXExecutionProvider"
    proof = validate_profile([{"name": "MIGraphXKernel_fused_graph", "args": {
        "provider": "MIGraphXExecutionProvider", "op_name": "MIGraphXKernel"}}],
        "MIGraphXExecutionProvider")
    assert proof["gpu_heavy_op_count"] == 1


def test_default_parakeet_runtime_uses_linux_migraphx_and_native_vulkan(monkeypatch):
    import video_transcribe.models.registry as registry
    from video_transcribe.models.registry import PROFILES, _runtime
    from services import asr_resources

    calls = []
    monkeypatch.setattr(asr_resources, "runtime_python",
                        lambda kind, backend: calls.append((kind, backend)) or Path(f"/runtime/{kind}-{backend}/python"))
    profile = dict(PROFILES["parakeet"])

    monkeypatch.setattr(registry.sys, "platform", "linux")
    _runtime(profile, {}, "transcribe")
    _runtime(profile, {}, "language-id")
    _runtime(profile, {}, "devices")
    assert calls == [("parakeet", "migraphx"), ("native", "vulkan"), ("native", "vulkan")]

    dispatched = {}
    monkeypatch.setattr("video_transcribe.models.worker.invoke_worker",
                        lambda python, stage, source, workdir, options, **_kwargs:
                        dispatched.update(python=python, stage=stage, options=options) or {"segments": []})
    registry.run_stage("asr", "input.wav", ".", {"profile": "parakeet"})
    assert dispatched["options"]["backend"] == "migraphx"
    assert dispatched["options"]["_resolved_runtime_pythons"]["transcribe"].replace("\\", "/").endswith(
        "parakeet-migraphx/python")

    calls.clear()
    monkeypatch.setattr(registry.sys, "platform", "win32")
    _runtime(profile, {}, "transcribe")
    _runtime(profile, {}, "language-id")
    assert calls == [("parakeet", "directml"), ("native", "vulkan")]
    assert asr_resources._native_language_id_backend("migraphx") == "vulkan"
    assert asr_resources._native_language_id_backend("directml") == "vulkan"


def test_punctuation_preserves_segment_identity_timing_and_speaker(monkeypatch):
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.available_provider", lambda _requested=None: "DmlExecutionProvider")
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.run_punctuation_onnx", lambda text, **_kw: text.capitalize() + ".")
    row = {"id": "seg-7", "start": 1.25, "end": 2.5, "text": "hello, world", "speaker": "speaker_2"}
    result = adapters.KonturPunctuationAdapter({"model_id": "kontur-ai/sbert_punc_case_ru"}).run_stage(
        "punctuation", None, ".", {"device": "gpu"}, input_data={"segments": [row]})
    assert result["segments"][0] == {**row, "text": "Hello world."}


def test_punctuation_keeps_numeric_identifiers_and_acronyms(monkeypatch):
    from video_transcribe.models.punctuation_onnx import _punctuate

    seen = []
    def deterministic_classifier(text, **_kwargs):
        seen.append(text)
        words = text.split()
        labels = [1] + [0] * (len(words) - 2) + [2]
        return _punctuate(words, labels, {"0": "O", "1": "UPPER_NONE", "2": "UPPER_PERIOD"})

    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.available_provider", lambda _requested=None: "DmlExecutionProvider")
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.run_punctuation_onnx", deterministic_classifier)
    source = "теперь можно проверить версию 3.14 API C++ ZXQ-99173"
    words = [{"text": "ZXQ-99173", "start": 3.0, "end": 3.5}]
    result = adapters.KonturPunctuationAdapter({"model_id": "kontur-ai/sbert_punc_case_ru"}).run_stage(
        "punctuation", None, ".", {"device": "gpu"}, input_data={"segments": [{
            "id": "seg-1", "start": 1.0, "end": 4.0, "text": source,
            "speaker": "speaker_2", "words": words}]})

    row = result["segments"][0]
    assert seen == ["теперь можно проверить версию 3.14 API C++ ZXQ-99173"]
    assert row["text"] == "Теперь можно проверить версию 3.14 API C++ ZXQ-99173."
    assert row["words"] == words
    assert (row["id"], row["start"], row["end"], row["speaker"]) == ("seg-1", 1.0, 4.0, "speaker_2")


def test_onnx_punctuation_keeps_original_protected_token_spelling(monkeypatch, tmp_path):
    import numpy as np
    from video_transcribe.models.punctuation_onnx import run_punctuation_onnx

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for name in ("model.onnx", "tokenizer.json"):
        (model_dir / name).write_bytes(b"asset")
    (model_dir / ".ready.json").write_text("{}", encoding="utf-8")
    (model_dir / "config.json").write_text(json.dumps({"id2label": {
        "0": "O", "1": "UPPER_NONE", "2": "UPPER_PERIOD"}}), encoding="utf-8")
    encoded_inputs = []

    class Tokenizer:
        def encode(self, text):
            encoded_inputs.append(text)
            words = text.split()
            return SimpleNamespace(ids=list(range(len(words))), word_ids=list(range(len(words))),
                                   attention_mask=[1] * len(words), type_ids=[0] * len(words))

    class Session:
        def get_inputs(self): return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]
        def run(self, _outputs, inputs):
            length = inputs["input_ids"].shape[1]
            logits = np.zeros((1, length, 3), dtype=np.float32)
            if length:
                logits[0, 0, 1] = 10
                logits[0, -1, 2] = 10
            return [logits]

    fake_ort = SimpleNamespace(get_available_providers=lambda: ["MIGraphXExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    tokenizer, session = Tokenizer(), Session()
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx._cached_runtime",
                        lambda *_args, **_kwargs: ({"session": session, "tokenizer": tokenizer,
                                                   "proof": True, "provider": "MIGraphXExecutionProvider"}, tokenizer))
    text = "используем версию 3.14 API C++ ZXQ-99173"
    result = run_punctuation_onnx(text, device="MIGraphXExecutionProvider", model_dir=model_dir)

    assert encoded_inputs == ["используем версию 3.14 api c++ zxq-99173"] * 2
    assert result == "Используем версию 3.14 API C++ ZXQ-99173."


def test_punctuation_gpu_unavailable_does_not_call_cpu(monkeypatch):
    calls = []
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.available_provider", lambda _requested=None: None)
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.run_punctuation_onnx",
                        lambda _text, **kwargs: calls.append(kwargs["device"]))
    with pytest.raises(StageUnavailable) as failure:
        adapters.KonturPunctuationAdapter({"model_id": "kontur-ai/sbert_punc_case_ru"}).run_stage(
            "punctuation", None, ".", {"device": "gpu"}, input_data={"segments": [{"text": "test"}]})
    assert failure.value.cpu_approval_required is True
    assert calls == []


def test_explicit_cpu_punctuation_uses_cpu_provider(monkeypatch):
    calls = []
    monkeypatch.setattr("video_transcribe.models.punctuation_onnx.run_punctuation_onnx",
                        lambda text, **kwargs: calls.append(kwargs["device"]) or text)
    result = adapters.KonturPunctuationAdapter({"model_id": "kontur-ai/sbert_punc_case_ru"}).run_stage(
        "punctuation", None, ".", {"device": "cpu"}, input_data={"segments": [{"text": "test"}]})
    assert calls == ["CPUExecutionProvider"]
    assert result["execution"]["effective"]["device"] == "CPUExecutionProvider"


def test_cpu_failure_is_structured_and_requires_approval():
    error = StageUnavailable("asr", "device_unavailable", "GPU absent")
    assert error.as_dict() == {"stage": "asr", "code": "device_unavailable", "details": "GPU absent",
                               "cpu_approval_required": True}


def test_gpu_asr_worker_requests_and_requires_actual_gpu_verification(monkeypatch, tmp_path):
    import io
    from services.asr_engine import NewAsrModel
    from services.task_errors import TaskFailure
    import services.asr_engine as engine

    def run_with_proof(verified):
        captured = {}
        class FakeProcess:
            def __init__(self, command, **_kwargs):
                captured["command"] = command
                self.stdout = io.StringIO("")
                self.returncode = None
                output = Path(command[command.index("--output") + 1])
                output.write_text(json.dumps({"ok": True, "segments": [], "effective_device": "cuda",
                    "effective_backend": "CUDA", "precision": "F16", "diagnostics": {"gpu_verified": verified}}),
                    encoding="utf-8")
            def wait(self): self.returncode = 0; return 0
            def poll(self): return self.returncode
        model = NewAsrModel("qwen3-asr-1.7b", "cuda", verify_gpu=True)
        with monkeypatch.context() as m:
            m.setattr(engine, "runtime_python", lambda *_args: Path(sys.executable))
            m.setattr(engine.subprocess, "Popen", FakeProcess)
            if verified:
                model._run_worker("transcribe", Path("input.wav"), tmp_path)
            else:
                with pytest.raises(TaskFailure) as failure:
                    model._run_worker("transcribe", Path("input.wav"), tmp_path)
                assert failure.value.code == "device_error"
        assert "--verify-gpu" in captured["command"]

    run_with_proof(True)
    run_with_proof(False)


def test_worker_json_subprocess_contract_from_arbitrary_workdir(tmp_path):
    import os
    import venv

    # Keep the fake adapter in the external runtime's own site-packages. The
    # launcher must not make the checkout or tests package importable there.
    environment = tmp_path / "worker-runtime"
    venv.EnvBuilder(with_pip=False).create(environment)
    if os.name == "nt":
        python = environment / "Scripts" / "python.exe"
        site_packages = environment / "Lib" / "site-packages"
    else:
        python = environment / "bin" / "python"
        site_packages = next((environment / "lib").glob("python*/site-packages"))
    site_packages.mkdir(parents=True, exist_ok=True)
    (site_packages / "runtime_worker_fixture.py").write_text(
        "from video_transcribe.models.registry import StageUnavailable\n"
        "class FakeAdapter:\n"
        "    def __init__(self, profile): self.profile = profile\n"
        "    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):\n"
        "        if input_data.get('raise'):\n"
        "            raise StageUnavailable(stage, 'source_invalid', 'Не удалось прочитать файл «встреча 🎬.wav» — ошибка 🛑.', cpu_approval_required=False)\n"
        "        return {'segments': input_data['segments'], 'execution': {'effective': {'device': options['device']}}}\n"
        "def worker_fake_factory(profile): return FakeAdapter(profile)\n",
        encoding="utf-8",
    )
    config = {"profiles": {"test": {"stage": "asr", "model_id": "fake", "adapter": "unused",
                                      "adapter_import": "runtime_worker_fixture:worker_fake_factory",
                                      "weights": "fake.bin", "runtime_python": "current", "backend": "cpu"}}}
    unicode_workdir = tmp_path / "Проект 🛰"
    segments = [{"id": "w-1", "start": 0.25, "end": 1.5,
                 "text": "Привет, мир 👋 — тест Unicode.", "speaker": "Спикер_Ё"}]
    result = invoke_worker(python, "asr", "C:/Видео/встреча 🎬.wav", unicode_workdir,
                           {"profile": "test", "model_config": config, "device": "cpu"},
                           input_data={"segments": segments})
    assert result["segments"] == segments
    with pytest.raises(StageUnavailable) as failure:
        invoke_worker(python, "asr", "C:/Видео/встреча 🎬.wav", unicode_workdir,
                      {"profile": "test", "model_config": config, "device": "cpu"},
                      input_data={"raise": True})
    assert failure.value.details == "Не удалось прочитать файл «встреча 🎬.wav» — ошибка 🛑."


def test_runtime_entry_keeps_external_dependencies_and_loads_project_namespaces(tmp_path):
    import json
    import os
    import subprocess
    import venv
    from utils.runtime_entry import isolated_env, runtime_command

    environment = tmp_path / "external-runtime"
    venv.EnvBuilder(with_pip=False).create(environment)
    if os.name == "nt":
        python = environment / "Scripts" / "python.exe"
        site_packages = environment / "Lib" / "site-packages"
    else:
        python = environment / "bin" / "python"
        site_packages = next((environment / "lib").glob("python*/site-packages"))
    site_packages.mkdir(parents=True, exist_ok=True)
    (site_packages / "runtime_conflict_dependency.py").write_text(
        'VALUE = "external-runtime"\n', encoding="utf-8")
    (site_packages / "runtime_probe.py").write_text(
        "import importlib.util, json, sys\n"
        "import runtime_conflict_dependency as dependency\n"
        "names = ('services.asr_engine', 'video_transcribe.models.worker', 'utils.runtime_entry')\n"
        "specs = {name: importlib.util.find_spec(name) for name in names}\n"
        "print(json.dumps({'dependency': dependency.VALUE, 'paths': {name: specs[name].origin for name in specs}, "
        "'sys_path': sys.path}))\n",
        encoding="utf-8",
    )
    host = tmp_path / "host-pythonpath"
    host.mkdir()
    (host / "runtime_conflict_dependency.py").write_text('VALUE = "host-shadow"\n', encoding="utf-8")
    contaminated_env = dict(os.environ, PYTHONPATH=str(host), PYTHONHOME=str(tmp_path / "invalid-pythonhome"))
    completed = subprocess.run(runtime_command(python, "runtime_probe"), env=isolated_env(contaminated_env),
                               capture_output=True, text=True, encoding="utf-8", check=False)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["dependency"] == "external-runtime"
    project_root = Path(__file__).resolve().parents[1]
    for name in ("services.asr_engine", "video_transcribe.models.worker", "utils.runtime_entry"):
        assert Path(result["paths"][name]).resolve().is_relative_to(project_root)
    assert str(project_root) not in result["sys_path"]


def test_punctuation_upper_total_label_keeps_full_case():
    from video_transcribe.models.punctuation_onnx import _punctuate, _split_long_batches, validate_profile
    assert _punctuate(["слово"], [11], {"11": "UPPER_TOTAL_PERIOD"}) == "СЛОВО."

    events = [
        {"name": "Gather_1", "args": {"op_name": "Gather", "provider": "CPUExecutionProvider"}},
        {"name": "MatMul_1", "args": {"op_name": "MatMul", "provider": "DmlExecutionProvider"}},
        {"name": "LayerNormalization_1", "args": {"op_name": "LayerNormalization", "provider": "DmlExecutionProvider"}},
    ]
    proof = validate_profile(events, "DmlExecutionProvider")
    assert proof["cpu_heavy_op_count"] == 0
    assert proof["gpu_heavy_op_count"] == 2
    with pytest.raises(RuntimeError, match="model-heavy operations on CPU"):
        validate_profile(events + [{"name": "Gemm_1", "args": {"op_name": "Gemm", "provider": "CPUExecutionProvider"}}],
                         "DmlExecutionProvider")

    class LongWordTokenizer:
        def encode(self, text): return SimpleNamespace(ids=[1] * (len(text) + 2))
    with pytest.raises(StageUnavailable) as failure:
        _split_long_batches(["x" * 600], LongWordTokenizer())
    assert failure.value.code == "input_too_long"
    assert failure.value.cpu_approval_required is False


def test_tiny_token_classifier_onnx_export_matches_torch_for_variable_lengths(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from video_transcribe.models.export_punctuation import export_model, verify_export
    class TinyTokenizer:
        def __call__(self, text, return_tensors=None, **_kwargs):
            ids = [1] + [2 + (ord(c) % 10) for c in text] + [2]
            values = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": values, "attention_mask": torch.ones_like(values),
                    "token_type_ids": torch.zeros_like(values)}
    class TinyTokenClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.emb = torch.nn.Embedding(16, 5); self.dropout = torch.nn.Dropout(0.7)
            self.norm = torch.nn.LayerNorm(5); self.head = torch.nn.Linear(5, 13)
        def forward(self, input_ids, attention_mask, token_type_ids):
            return SimpleNamespace(logits=self.head(self.norm(self.dropout(self.emb(input_ids)))))
    model, tokenizer = TinyTokenClassifier().float().eval(), TinyTokenizer()
    path = tmp_path / "tiny.onnx"
    export_model(model, tokenizer, path)
    verify_export(model, tokenizer, path)


def worker_fake_factory(profile):
    return FakeAdapter(profile)
