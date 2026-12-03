from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from video_transcribe.models import setup


def config_at(tmp_path, values=None):
    return SimpleNamespace(model_dir=tmp_path / "models", cache_dir=tmp_path / "cache",
                           values=values or {})


def test_plan_setup_is_read_only_and_returns_default_roles_and_patch(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    config = config_at(tmp_path)
    plan = setup.plan_setup(config)

    assert plan["profiles"] == ["parakeet", "nemotron", "kontur_punctuation", "e5"]
    assert {row["role"] for row in plan["roles"]} == {"asr", "diarization", "punctuation", "semantic_search"}
    assert plan["config_patch"]["roles"]["asr"]["backend"] == "migraphx"
    language_runtime = plan["config_patch"]["roles"]["asr"]["runtime_pythons"]["language-id"].replace("\\", "/")
    assert "/native-vulkan/" in language_runtime
    assert plan["config_patch"]["roles"]["punctuation"]["backend"] == "migraphx"
    assert not config.model_dir.exists()
    assert not config.cache_dir.exists()
    assert plan["selected_asr"]["model_id"] == "parakeet-tdt-0.6b-v3"
    assert plan["selected_asr"]["profile"] == "parakeet"
    assert {item["profile"] for item in plan["model_catalog"]} == {
        "parakeet", "qwen", "whisper", "nemotron", "kontur_punctuation", "e5"}
    assert {item["model_id"] for item in plan["model_catalog"]} >= {
        "parakeet-tdt-0.6b-v3", "qwen3-asr-1.7b", "whisper-small",
        "nvidia/Nemotron-3-Diarization", "kontur-ai/sbert_punc_case_ru",
        "intfloat/multilingual-e5-small"}
    whisper = next(item for item in plan["model_catalog"] if item["model_id"] == "whisper-small")
    assert whisper["setup_supported"] is False
    assert "real name" in plan["roles"][1]["model_info"]["purpose"]
    assert "not an ASR" in plan["roles"][2]["model_info"]["purpose"]
    assert plan["roles"][0]["model_info"]["auxiliary_models"] == ["VoxLingua107 language identification"]
    qwen_info = next(item for item in plan["model_catalog"] if item["model_id"] == "qwen3-asr-1.7b")
    assert "Qwen3 forced aligner" in qwen_info["auxiliary_models"][0]


def _planned_setup(tmp_path, *, missing=None, status="setup_required"):
    role = {"profile": "parakeet", "role": "asr", "backend": "directml", "status": status,
            "missing_assets": list(missing or []), "details": [],
            "paths": {"weights": [str(tmp_path / "model.gguf")], "runtime_python": "python"}}
    return {"status": status, "profiles": ["parakeet"], "roles": [role],
            "config_patch": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                             "runtime_root": str(tmp_path / "runtime"),
                             "roles": {"asr": {"profile": "parakeet", "backend": "directml",
                                               "runtime_pythons": {}}}},
            "state_paths": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                            "runtime_root": str(tmp_path / "runtime")}}


def _mock_after_status(monkeypatch):
    monkeypatch.setattr(setup, "_role_status", lambda *_args: {"missing_assets": []})


def test_prepare_report_marks_cached_role_reused_without_download(tmp_path, monkeypatch):
    plan = _planned_setup(tmp_path, status="ready")
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(setup, "_prepare_asr", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("helper should not run for cached assets")))

    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]

    assert row["setup_action"] == "reused"
    assert row["assets_downloaded"] is False
    assert row["downloaded_files"] == []


def test_prepare_report_distinguishes_runtime_only_and_unknown_downloads(tmp_path, monkeypatch):
    plan = _planned_setup(tmp_path, missing=[])
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    _mock_after_status(monkeypatch)
    monkeypatch.setattr(setup, "_prepare_asr", lambda *_args, **_kwargs: {"status": "ready"})

    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]
    assert row["setup_action"] == "prepared"
    assert row["assets_downloaded"] is False

    plan = _planned_setup(tmp_path, missing=[str(tmp_path / "model.gguf")])
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(setup, "_prepare_asr", lambda *_args, **_kwargs: {"status": "ready"})
    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]
    assert row["assets_downloaded"] is None


def test_prepare_report_marks_network_download_only_with_transfer_evidence(tmp_path, monkeypatch):
    plan = _planned_setup(tmp_path, missing=[str(tmp_path / "model.gguf")])
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    _mock_after_status(monkeypatch)

    def downloaded(*args, progress=None, **_kwargs):
        progress = progress or args[-1]
        progress({"message": "Загрузка model.gguf", "completedBytes": 10})
        progress({"message": "Проверен файл model.gguf", "completedBytes": 100})
        return {"status": "ready"}
    monkeypatch.setattr(setup, "_prepare_asr", downloaded)

    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]
    assert row["assets_downloaded"] is True
    assert row["downloaded_files"] == ["model.gguf"]


def test_prepare_report_keeps_partial_failure_truthful(tmp_path, monkeypatch):
    plan = _planned_setup(tmp_path, missing=[str(tmp_path / "model.gguf")])
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)

    def partial(*args, progress=None, **_kwargs):
        progress = progress or args[-1]
        progress({"message": "Проверен файл model.gguf", "completedBytes": 100})
        return {"status": "setup_required", "details": ["another asset failed"]}
    monkeypatch.setattr(setup, "_prepare_asr", partial)

    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]
    assert row["status"] == "setup_required"
    assert row["setup_action"] == "incomplete"
    assert row["assets_downloaded"] is True


def test_prepare_report_does_not_count_validation_fixture_as_model_download(tmp_path, monkeypatch):
    plan = _planned_setup(tmp_path, missing=[])
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    _mock_after_status(monkeypatch)

    def validation_only(*args, **_kwargs):
        progress = args[-1]
        progress({"message": "Загрузка fleurs-en.wav", "completedBytes": 337964})
        progress({"message": "Проверен файл fleurs-en.wav", "completedBytes": 337964})
        return {"status": "ready"}
    monkeypatch.setattr(setup, "_prepare_asr", validation_only)

    row = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])["roles"][0]
    assert row["assets_downloaded"] is False
    assert row["downloaded_files"] == []


def test_plan_uses_windows_directml_default_and_configured_state(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    config = config_at(tmp_path, {"runtime_root": str(tmp_path / "runtime-state")})
    plan = setup.plan_setup(config, profiles=["parakeet", "kontur_punctuation"])

    assert plan["roles"][0]["backend"] == "directml"
    assert plan["roles"][1]["backend"] == "directml"
    assert plan["state_paths"]["runtime_root"] == str((tmp_path / "runtime-state").resolve())
    assert not (tmp_path / "runtime-state").exists()


def test_saved_asr_profile_drives_default_plan_and_explicit_profiles_override_it(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    config = config_at(tmp_path, {"roles": {"asr": {"profile": "qwen"}}})

    saved = setup.plan_setup(config)
    assert saved["profiles"][0] == "qwen"
    assert saved["selected_asr"]["model_id"] == "qwen3-asr-1.7b"
    assert saved["selected_asr"]["profile"] == "qwen"
    assert "Configured" in saved["selected_asr"]["selection_reason"]

    explicit = setup.plan_setup(config, profiles=["parakeet"])
    assert explicit["profiles"] == ["parakeet"]
    assert explicit["selected_asr"]["model_id"] == "parakeet-tdt-0.6b-v3"
    assert "selected for this setup plan" in explicit["selected_asr"]["selection_reason"]

    multiple = setup.plan_setup(config, profiles=["qwen", "parakeet"])
    assert multiple["selected_asr"]["profile"] == multiple["config_patch"]["roles"]["asr"]["profile"] == "parakeet"


def test_prepare_setup_dispatches_explicit_helpers_and_returns_config_patch(tmp_path, monkeypatch):
    config = config_at(tmp_path)
    calls = []
    monkeypatch.setattr(setup, "_prepare_asr", lambda profile, backend, *_args, **_kwargs:
                        calls.append((profile, backend)) or {"status": "ready", "runtime_python": f"{profile}-python"})
    monkeypatch.setattr(setup, "_prepare_nemotron", lambda backend, *_args, **_kwargs:
                        calls.append(("nemotron", backend)) or {"status": "ready", "executable": "nemo", "weights": "nemo.gguf"})
    monkeypatch.setattr(setup, "_prepare_kontur", lambda backend, *_args, **_kwargs:
                        calls.append(("kontur_punctuation", backend)) or {"status": "ready", "model_dir": "kontur", "runtime_python": "ort-python"})
    monkeypatch.setattr(setup, "_prepare_e5", lambda *_args, **_kwargs:
                        calls.append(("e5", None)) or {"status": "ready", "model_dir": "e5/onnx"})
    events = []

    result = setup.prepare_setup(config, backend="vulkan", progress=events.append)

    assert result["status"] == "ready"
    assert calls == [("parakeet", "vulkan"), ("nemotron", "vulkan"),
                     ("kontur_punctuation", "vulkan"), ("e5", None)]
    assert result["config_patch"]["roles"]["diarization"]["executable"] == "nemo"
    assert result["config_patch"]["roles"]["punctuation"]["punctuation_model_dir"] == "kontur"
    assert events[0]["phase"] == "started"
    assert config.model_dir.is_dir() and config.cache_dir.is_dir()


def test_migraphx_missing_runtime_is_actionable_without_guessed_install(tmp_path, monkeypatch):
    from services import asr_resources
    installs = []
    monkeypatch.setattr(setup, "_check_runtime", lambda *_args, **_kwargs: {
        "available": False, "tokenizers": False, "providers": [], "reason": "MIGraphX provider missing"})
    monkeypatch.setattr(asr_resources, "runtime_python", lambda *_args: tmp_path / "missing-python")
    monkeypatch.setattr(asr_resources, "_manifest_for", lambda *_args: (0, []))
    monkeypatch.setattr(asr_resources, "_ensure_files", lambda *args, **kwargs: 0)
    monkeypatch.setattr(asr_resources, "_ensure_runtime", lambda kind, backend, *_args: installs.append((kind, backend)))

    result = setup._prepare_asr("parakeet", "migraphx", tmp_path / "models", tmp_path / "runtime", None)

    assert result["status"] == "setup_required"
    assert installs == [("native", "vulkan")]
    assert "MIGraphXExecutionProvider" in result["details"][0]
    assert setup.MIGRAPHX_DOCS in result["details"][0]


def test_configured_punctuation_export_marker_is_reused_without_download_or_export(tmp_path, monkeypatch):
    export = tmp_path / "supplied-onnx"
    export.mkdir()
    (export / "model.onnx").write_bytes(b"onnx")
    (export / "tokenizer.json").write_text("{}", encoding="utf-8")
    (export / "config.json").write_text("{}", encoding="utf-8")
    (export / ".ready.json").write_text(json.dumps({"model_id": setup.KONTUR_REPO, "opset": 17}), encoding="utf-8")
    python = tmp_path / "runtime-python"
    python.write_bytes(b"python")
    monkeypatch.setattr(setup, "_check_runtime", lambda *_args, **_kwargs: {
        "available": True, "tokenizers": True, "providers": ["DmlExecutionProvider"]})
    monkeypatch.setattr(setup, "_download_kontur_files", lambda *_args: (_ for _ in ()).throw(AssertionError("downloaded")))
    monkeypatch.setattr(setup, "_export_environment", lambda *_args: (_ for _ in ()).throw(AssertionError("exported")))

    result = setup._prepare_kontur("directml", tmp_path / "models", tmp_path / "cache",
                                   tmp_path / "runtime", str(python), str(export))

    assert result["status"] == "ready"
    assert result["model_dir"] == str(export)
    assert result["runtime_python"] == str(python.resolve())


def test_unsupported_whisper_setup_names_required_manual_configuration(tmp_path):
    status = setup._role_status("whisper", config_at(tmp_path), tmp_path / "models",
                                tmp_path / "runtime", "vulkan")
    assert status["status"] == "unsupported"
    assert "whisper.cpp executable" in status["details"][0]
    assert "model path" in status["details"][0]


def test_plan_preserves_valid_configured_asr_phase_runtimes(tmp_path, monkeypatch):
    runtimes = {phase: tmp_path / f"{phase}-python.exe" for phase in
                ("transcribe", "language-id", "devices", "aligner")}
    for path in runtimes.values(): path.write_bytes(b"python")
    values = {"runtime_root": str(tmp_path / "absent-runtime"), "roles": {"asr": {
        "profile": "parakeet", "backend": "directml",
        "runtime_pythons": {key: str(path) for key, path in runtimes.items()}}}}
    config = config_at(tmp_path, values)
    monkeypatch.setattr(setup, "_check_runtime", lambda path, _provider=None: {
        "available": path == runtimes["transcribe"], "python": str(path),
        "providers": ["DmlExecutionProvider"], "tokenizers": True})
    monkeypatch.setattr(setup, "_pinned_file", lambda *_args: True)

    plan = setup.plan_setup(config, profiles=["parakeet"])

    assert plan["roles"][0]["status"] == "ready"
    assert plan["roles"][0]["paths"]["runtime_pythons"] == {key: str(path.resolve()) for key, path in runtimes.items()}
    assert plan["config_patch"]["roles"]["asr"]["runtime_pythons"] == {
        key: str(path.resolve()) for key, path in runtimes.items()}
    assert plan["config_patch"]["runtime_root"] == str((tmp_path / "absent-runtime").resolve())


def test_ready_setup_reuses_existing_roles_without_calling_installers(tmp_path, monkeypatch):
    plan = {"status": "ready", "profiles": ["parakeet"],
            "roles": [{"profile": "parakeet", "role": "asr", "backend": "directml", "status": "ready",
                       "paths": {"runtime_python": "custom-python"}}],
            "config_patch": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                             "runtime_root": str(tmp_path / "runtime"),
                             "roles": {"asr": {"profile": "parakeet", "backend": "directml",
                                               "runtime_pythons": {"transcribe": "custom-python"}}}},
            "state_paths": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                            "runtime_root": str(tmp_path / "runtime")}}
    monkeypatch.setattr(setup, "plan_setup", lambda *_args, **_kwargs: plan)
    monkeypatch.setattr(setup, "_prepare_asr", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("installer ran for already-ready profile")))

    result = setup.prepare_setup(config_at(tmp_path), profiles=["parakeet"])

    assert result["status"] == "ready"
    assert result["roles"][0]["reused"] is True
    assert result["config_patch"]["roles"]["asr"]["runtime_pythons"]["transcribe"] == "custom-python"


def test_runtime_probe_reports_nonexecutable_override_without_crashing(tmp_path, monkeypatch):
    python = tmp_path / "not-executable-python"
    python.write_bytes(b"not a runtime")
    monkeypatch.setattr(setup.subprocess, "run", lambda *_args, **_kwargs: (_ for _ in ()).throw(
        OSError("not executable")))

    state = setup._check_runtime(python, "DmlExecutionProvider")

    assert state["available"] is False
    assert state["reason"]


def test_runtime_probe_scrubs_host_python_paths(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "host-pythonpath"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "host-pythonhome"))
    captured = {}

    def run(command, **kwargs):
        captured.update(env=kwargs["env"], command=command)
        return type("Result", (), {"returncode": 0, "stdout": '{"providers": ["DmlExecutionProvider"], "tokenizers": true}'})()

    monkeypatch.setattr(setup.subprocess, "run", run)
    state = setup._check_runtime(Path(sys.executable), "DmlExecutionProvider")

    assert state["available"] is True
    assert "PYTHONPATH" not in captured["env"]
    assert "PYTHONHOME" not in captured["env"]
