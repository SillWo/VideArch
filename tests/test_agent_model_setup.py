from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from video_transcribe.models import setup
from video_transcribe.models import wespeaker_setup


def config_at(tmp_path, values=None):
    return SimpleNamespace(model_dir=tmp_path / "models", cache_dir=tmp_path / "cache", values=values or {})


def test_plan_defaults_and_is_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    config = config_at(tmp_path)
    plan = setup.plan_setup(config)
    assert plan["profiles"] == ["gigaam", "nemotron", "wespeaker", "e5"]
    assert plan["selected_asr"]["profile"] == "gigaam"
    assert {row["role"] for row in plan["roles"]} == {"asr", "diarization", "wespeaker", "semantic_search"}
    assert plan["config_patch"]["roles"]["diarization"]["profile"] == "nemotron"
    assert Path(plan["config_patch"]["roles"]["diarization"]["wespeaker_model"]).parts[-2:] == ("wespeaker", "wespeaker.onnx")
    assert not config.model_dir.exists()


def test_stale_asr_profile_and_paths_do_not_replace_default_gigaam(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    config = config_at(tmp_path, {"runtime_pythons": {"transcribe": "stale-python"},
        "roles": {"asr": {"profile": "removed-profile", "weights": "stale-weights", "backend": "vulkan",
                           "runtime_pythons": {"transcribe": "stale-python"}}}})
    plan = setup.plan_setup(config)
    assert plan["profiles"][0] == "gigaam"
    asr = plan["config_patch"]["roles"]["asr"]
    assert asr["profile"] == "gigaam" and asr["backend"] == "directml"
    assert asr["weights"].endswith("gigaam-v4-ctc")
    assert asr["runtime_pythons"]["transcribe"] != "stale-python"


def test_removed_explicit_profile_is_rejected(tmp_path):
    plan = setup.plan_setup(config_at(tmp_path), profiles=["removed-profile"])
    assert plan["roles"][0]["status"] == "unsupported"


def test_disabled_wespeaker_keeps_nemotron_patch_and_skips_prepare(tmp_path, monkeypatch):
    config = config_at(tmp_path, {"roles": {"diarization": {"wespeaker_enabled": False}}})
    plan = setup.plan_setup(config)
    assert plan["config_patch"]["roles"]["diarization"]["profile"] == "nemotron"
    assert plan["config_patch"]["roles"]["diarization"]["wespeaker_enabled"] is False


def test_default_preparation_reports_both_diarization_profiles_and_preserves_patch(tmp_path, monkeypatch):
    def ready(profile, _config, model_dir, runtime_root, _backend):
        if profile == "nemotron":
            return {"profile": profile, "status": "ready", "missing_assets": [], "details": [],
                    "paths": {"weights": str(model_dir / "nemo.gguf"), "executable": str(runtime_root / "nemo")}}
        if profile == "wespeaker":
            return {"profile": profile, "status": "ready", "missing_assets": [], "details": [],
                    "paths": {"weights": str(model_dir / "wespeaker.onnx"), "runtime_python": str(runtime_root / "wespeaker-python")}}
        return {"profile": profile, "status": "ready", "missing_assets": [], "details": [], "paths": {"weights": "w", "runtime_python": "p"}}
    monkeypatch.setattr(setup, "_role_status", ready)
    result = setup.prepare_setup(config_at(tmp_path))
    assert [row["role"] for row in result["roles"]] == ["asr", "diarization", "wespeaker", "semantic_search"]
    assert result["config_patch"]["roles"]["diarization"]["profile"] == "nemotron"
    assert result["config_patch"]["roles"]["diarization"]["executable"].endswith("nemo")
    assert result["config_patch"]["roles"]["diarization"]["wespeaker_model"].endswith("wespeaker.onnx")


def test_runtime_probe_handles_bad_executable(tmp_path, monkeypatch):
    python = tmp_path / "not-python"
    python.touch()
    monkeypatch.setattr(setup.subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("bad executable")))
    assert setup._check_runtime(python, "CUDAExecutionProvider")["available"] is False


def test_punctuation_uses_dedicated_managed_runtime_and_custom_is_read_only(tmp_path, monkeypatch):
    runtime_root = tmp_path / "runtime"
    expected = setup._python_path(runtime_root / "punctuation" / "directml")
    config = config_at(tmp_path, {"runtime_root": str(runtime_root)})
    state = setup._role_status("kontur_punctuation", config, tmp_path / "models", runtime_root, "directml")
    assert Path(state["paths"]["runtime_python"]) == expected
    assert "punctuation" in str(expected)
    assert "asr" not in str(expected)

    custom = tmp_path / "custom-python"
    custom.touch()
    calls = []
    monkeypatch.setattr(setup, "_download_kontur_files", lambda *_a: None)
    monkeypatch.setattr(setup, "_kontur_fingerprint", lambda *_a: "fingerprint")
    monkeypatch.setattr(setup, "_valid_onnx_export", lambda *_a, **_kw: True)
    monkeypatch.setattr(setup, "_check_runtime", lambda *_a: {"available": True, "tokenizers": True})
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **_kw: calls.append(a))
    result = setup._prepare_kontur("directml", tmp_path / "models", tmp_path / "cache", runtime_root,
                                   str(custom), str(tmp_path / "export"))
    assert result["status"] == "ready"
    assert calls == []


def test_punctuation_creates_managed_venv_at_runtime_root_and_uses_its_python(tmp_path, monkeypatch):
    runtime_root = tmp_path / "runtime"
    expected_python = setup._punctuation_python(runtime_root, "directml").resolve()
    calls = []
    def run(command, **_kwargs):
        calls.append(command)
        if "venv" in command:
            env = Path(command[-1])
            venv_python = setup._python_path(env)
            venv_python.parent.mkdir(parents=True, exist_ok=True)
            venv_python.touch()
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(setup, "_valid_onnx_export", lambda *_a, **_kw: True)
    monkeypatch.setattr(setup, "_check_runtime", lambda *_a, **_kw: {"available": True, "tokenizers": True})
    monkeypatch.setattr(setup.subprocess, "run", run)
    result = setup._prepare_kontur("directml", tmp_path / "models", tmp_path / "cache", runtime_root,
                                   str(expected_python), str(tmp_path / "export"))
    venv_call = next(command for command in calls if "venv" in command)
    pip_call = next(command for command in calls if "pip" in command)
    assert Path(venv_call[-1]) == expected_python.parent.parent
    assert Path(pip_call[0]) == expected_python
    assert result["runtime_python"] == str(expected_python)


def test_configured_punctuation_marker_is_reused_without_export_or_download(tmp_path, monkeypatch):
    export = tmp_path / "supplied-onnx"
    export.mkdir()
    for name in ("model.onnx", "tokenizer.json", "config.json"):
        (export / name).write_bytes(b"valid")
    (export / ".ready.json").write_text('{"model_id":"kontur-ai/sbert_punc_case_ru"}', encoding="utf-8")
    python = tmp_path / "runtime-python"
    python.touch()
    monkeypatch.setattr(setup, "_check_runtime", lambda *_a, **_kw: {
        "available": True, "tokenizers": True, "providers": ["DmlExecutionProvider"]})
    monkeypatch.setattr(setup, "_download_kontur_files", lambda *_a: (_ for _ in ()).throw(AssertionError("downloaded")))
    monkeypatch.setattr(setup, "_export_environment", lambda *_a: (_ for _ in ()).throw(AssertionError("exported")))
    result = setup._prepare_kontur("directml", tmp_path / "models", tmp_path / "cache", tmp_path / "runtime",
                                   str(python), str(export))
    assert result["status"] == "ready"
    assert result["model_dir"] == str(export)


def test_runtime_probe_removes_host_python_paths(tmp_path, monkeypatch):
    captured = {}
    python = tmp_path / "runtime-python"
    python.touch()
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "host-path"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "host-home"))
    def run(_command, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=0, stdout='{"providers":["DmlExecutionProvider"],"tokenizers":true}')
    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup._check_runtime(python, "DmlExecutionProvider")["available"] is True
    assert "PYTHONPATH" not in captured["env"]
    assert "PYTHONHOME" not in captured["env"]


def _wespeaker_plan(tmp_path, status, missing=None):
    return {"status": status, "profiles": ["wespeaker"],
            "roles": [{"profile": "wespeaker", "role": "wespeaker", "backend": "CUDAExecutionProvider",
                       "status": status, "missing_assets": list(missing or []), "details": [],
                       "paths": {"weights": str(tmp_path / "models/wespeaker.onnx"),
                                 "runtime_python": str(tmp_path / "runtime/wespeaker/python")}}],
            "config_patch": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                             "runtime_root": str(tmp_path / "runtime"), "roles": {"diarization": {}}},
            "state_paths": {"model_dir": str(tmp_path / "models"), "cache_dir": str(tmp_path / "cache"),
                            "runtime_root": str(tmp_path / "runtime")}}


def test_setup_report_reuses_cached_wespeaker_role(tmp_path, monkeypatch):
    plan = _wespeaker_plan(tmp_path, "ready")
    monkeypatch.setattr(setup, "plan_setup", lambda *_a, **_kw: plan)
    monkeypatch.setattr(wespeaker_setup, "prepare", lambda *_a: (_ for _ in ()).throw(AssertionError("prepared")))
    row = setup.prepare_setup(config_at(tmp_path), profiles=["wespeaker"])["roles"][0]
    assert row["setup_action"] == "reused"
    assert row["assets_downloaded"] is False


def test_setup_report_tracks_wespeaker_download_and_partial_failure(tmp_path, monkeypatch):
    plan = _wespeaker_plan(tmp_path, "setup_required", [str(tmp_path / "models/wespeaker.onnx")])
    monkeypatch.setattr(setup, "plan_setup", lambda *_a, **_kw: plan)
    monkeypatch.setattr(setup, "_role_status", lambda *_a: {"missing_assets": [str(tmp_path / "models/wespeaker.onnx")]})
    monkeypatch.setattr(wespeaker_setup, "prepare", lambda *_a: {
        "status": "setup_required", "details": ["runtime not ready"], "downloaded_files": ["wespeaker.onnx"]})
    row = setup.prepare_setup(config_at(tmp_path), profiles=["wespeaker"])["roles"][0]
    assert row["setup_action"] == "incomplete"
    assert row["assets_downloaded"] is True
    assert row["downloaded_files"] == ["wespeaker.onnx"]
