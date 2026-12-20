from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from video_transcribe.models import gigaam_assets, setup


def test_snapshot_verifier_checks_all_pinned_files(tmp_path):
    sample = tmp_path / "sample"
    sample.write_bytes(b"trusted")
    original = gigaam_assets.FILES
    try:
        gigaam_assets.FILES = (("sample", 7, hashlib.sha256(b"trusted").hexdigest()),)
        assert gigaam_assets.verify_snapshot(tmp_path)
        sample.write_bytes(b"tampered")
        assert not gigaam_assets.verify_snapshot(tmp_path)
    finally:
        gigaam_assets.FILES = original


def test_plan_defaults_to_gigaam_and_is_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    config = SimpleNamespace(model_dir=tmp_path / "models", cache_dir=tmp_path / "cache", values={})
    plan = setup.plan_setup(config)
    assert plan["profiles"] == ["gigaam", "nemotron", "wespeaker", "e5"]
    assert plan["roles"][0]["backend"] == "directml"
    assert plan["selected_asr"]["model_id"] == "gigaam-v4-ctc"
    assert (
        Path(plan["roles"][0]["paths"]["weights"]) == (config.model_dir / "asr" / "gigaam-v4-ctc").resolve()
    )
    assert not config.model_dir.exists()


def test_explicit_transcribe_python_is_used_for_gigaam_status(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    python = tmp_path / "python.exe"
    python.touch()
    monkeypatch.setattr(gigaam_assets, "verify_snapshot", lambda _path: True)
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout='{"torch":true,"torchaudio":true,"transformers":true,"soundfile":true,"omegaconf":true,"sentencepiece":true,"torch_directml":true}',
        ),
    )
    config = SimpleNamespace(
        model_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        values={"runtime_pythons": {"transcribe": str(python)}},
    )
    status = setup._role_status("gigaam", config, tmp_path / "models", tmp_path / "runtime", "directml")
    assert status["status"] == "ready"
    assert status["paths"]["runtime_python"] == str(python)


def test_prepare_gigaam_uses_pinned_assets_and_isolated_runtime_with_mocks(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    calls = []
    monkeypatch.setattr(
        gigaam_assets, "download_snapshot", lambda path, _progress=None: calls.append(("assets", path))
    )

    def run(command, **_kwargs):
        calls.append(tuple(map(str, command)))
        if "venv" in command:
            python = setup._python_path(Path(command[-1]))
            python.parent.mkdir(parents=True, exist_ok=True)
            python.touch()
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(setup.subprocess, "run", run)
    result = setup._prepare_gigaam("directml", tmp_path / "models", tmp_path / "runtime", None)
    assert result["status"] == "ready"
    assert calls[0][0] == "assets"
    assert any("venv" in call for call in calls if isinstance(call, tuple))
    assert any("pip" in call for call in calls if isinstance(call, tuple))


def test_prepare_setup_rechecks_ready_gigaam_and_sets_runtime_patch(tmp_path, monkeypatch):
    config = SimpleNamespace(model_dir=tmp_path / "models", cache_dir=tmp_path / "cache", values={})
    checks = iter(
        (
            {
                "profile": "gigaam",
                "backend": "cuda",
                "status": "setup_required",
                "missing_assets": ["snapshot"],
                "details": ["runtime missing"],
                "paths": {
                    "weights": str(tmp_path / "models/asr/gigaam-v4-ctc"),
                    "runtime_python": "planned-python",
                    "runtime_pythons": {"transcribe": "planned-python"},
                },
            },
            {
                "profile": "gigaam",
                "backend": "cuda",
                "status": "ready",
                "missing_assets": [],
                "details": [],
                "runtime": {"available": True},
                "paths": {
                    "weights": str(tmp_path / "models/asr/gigaam-v4-ctc"),
                    "runtime_python": "verified-python",
                    "runtime_pythons": {"transcribe": "verified-python"},
                },
            },
        )
    )
    monkeypatch.setattr(setup, "_role_status", lambda *_args: next(checks))
    monkeypatch.setattr(
        setup,
        "_prepare_gigaam",
        lambda *_args, **_kwargs: {"status": "ready", "runtime_python": "installed-python"},
    )
    result = setup.prepare_setup(config, profiles=["gigaam"], backend="cuda")
    role = result["roles"][0]
    assert role["status"] == "ready"
    assert role["setup_action"] == "prepared"
    assert role["details"] == []
    assert result["config_patch"]["roles"]["asr"]["runtime_pythons"]["transcribe"] == "verified-python"


def test_prepare_setup_restores_missing_managed_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    runtime_root = tmp_path / "runtime"
    managed_python = setup._python_path(runtime_root / "asr" / "gigaam-directml")
    config = SimpleNamespace(
        model_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        values={
            "runtime_root": str(runtime_root),
            "roles": {
                "asr": {
                    "profile": "gigaam",
                    "backend": "directml",
                    "runtime_pythons": {"transcribe": str(managed_python)},
                }
            },
        },
    )
    statuses = iter(
        (
            {
                "profile": "gigaam",
                "backend": "directml",
                "status": "setup_required",
                "missing_assets": ["runtime"],
                "details": ["runtime missing"],
                "paths": {
                    "weights": str(tmp_path / "models/asr/gigaam-v4-ctc"),
                    "runtime_python": str(managed_python),
                    "runtime_pythons": {"transcribe": str(managed_python)},
                },
            },
            {
                "profile": "gigaam",
                "backend": "directml",
                "status": "ready",
                "missing_assets": [],
                "details": [],
                "runtime": {"available": True},
                "paths": {
                    "weights": str(tmp_path / "models/asr/gigaam-v4-ctc"),
                    "runtime_python": str(managed_python),
                    "runtime_pythons": {"transcribe": str(managed_python)},
                },
            },
        )
    )
    monkeypatch.setattr(setup, "_role_status", lambda *_args: next(statuses))
    calls = []
    monkeypatch.setattr(
        setup,
        "_prepare_gigaam",
        lambda *args, **_kwargs: (
            calls.append(args) or {"status": "ready", "runtime_python": str(managed_python)}
        ),
    )
    result = setup.prepare_setup(config, profiles=["gigaam"])
    assert calls
    assert result["roles"][0]["setup_action"] == "prepared"


def test_plan_switching_asr_drops_old_runtime_and_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    config = SimpleNamespace(
        model_dir=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        values={
            "runtime_pythons": {"transcribe": "old-python"},
            "roles": {
                "asr": {
                    "profile": "removed-profile",
                    "weights": "old-weights",
                    "backend": "migraphx",
                    "runtime_pythons": {"transcribe": "old-python"},
                }
            },
        },
    )
    plan = setup.plan_setup(config, profiles=["gigaam"])
    role = plan["config_patch"]["roles"]["asr"]
    assert role["backend"] == "directml"
    assert role["weights"] == str((tmp_path / "models/asr/gigaam-v4-ctc").resolve())
    assert role["runtime_pythons"]["transcribe"] != "old-python"


def test_prepare_gigaam_never_pip_installs_into_custom_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Windows")
    python = tmp_path / "existing-python"
    python.touch()
    monkeypatch.setattr(gigaam_assets, "download_snapshot", lambda *_args, **_kwargs: None)
    calls = []
    deps = '{"torch":true,"torchaudio":true,"transformers":true,"soundfile":true,"omegaconf":true,"sentencepiece":true,"torch_directml":true}'
    monkeypatch.setattr(
        setup.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0, stdout=deps),
    )
    result = setup._prepare_gigaam("directml", tmp_path / "models", tmp_path / "runtime", str(python))
    assert result["status"] == "ready"
    assert all("pip" not in map(str, command) for command in calls)
