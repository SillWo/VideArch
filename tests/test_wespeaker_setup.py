from __future__ import annotations

import hashlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace

from video_transcribe.models import setup, wespeaker_setup


def test_default_profiles_include_wespeaker_and_gigaam_only_asr(tmp_path, monkeypatch):
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    config = SimpleNamespace(model_dir=tmp_path / "models", cache_dir=tmp_path / "cache", values={})
    plan = setup.plan_setup(config)
    assert plan["profiles"] == ["gigaam", "nemotron", "wespeaker", "e5"]
    assert plan["selected_asr"]["profile"] == "gigaam"
    assert plan["model_catalog"] == [setup.MODEL_INFO[p] for p in ("gigaam", "nemotron", "wespeaker", "kontur_punctuation", "e5")]


def test_status_is_read_only_and_uses_configured_wespeaker_paths(tmp_path, monkeypatch):
    model = tmp_path / "custom.onnx"
    python = tmp_path / "custom-python"
    options = {"wespeaker_model": str(model), "wespeaker_runtime_python": str(python), "wespeaker_provider": "CUDAExecutionProvider"}
    monkeypatch.setattr(wespeaker_setup, "_valid_model", lambda path: path == model.resolve())
    monkeypatch.setattr(wespeaker_setup.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout='{"providers":["CUDAExecutionProvider"],"onnx":"1.20","numpy":"2.0"}'))
    python.touch()
    state = wespeaker_setup.status(tmp_path / "models", tmp_path / "runtime", options)
    assert state["status"] == "ready"
    assert state["paths"] == {"weights": str(model.resolve()), "runtime_python": str(python.resolve())}
    assert not (tmp_path / "models").exists()


def test_disabled_wespeaker_is_respected_in_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_role_status", lambda profile, *_a: {"profile": profile, "status": "setup_required", "paths": {"weights": "w", "runtime_python": "p"}})
    cfg = SimpleNamespace(model_dir=tmp_path / "m", cache_dir=tmp_path / "c", values={"roles": {"diarization": {"wespeaker_enabled": False}}})
    plan = setup.plan_setup(cfg, profiles=["wespeaker"])
    assert plan["roles"] == []


def test_prepare_download_checks_pinned_size_and_digest_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(wespeaker_setup.platform, "system", lambda: "Linux")
    payload = b"verified wespeaker model bytes"
    monkeypatch.setattr(wespeaker_setup, "MODEL_SIZE", len(payload))
    monkeypatch.setattr(wespeaker_setup, "WE_SPEAKER_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(wespeaker_setup.urllib.request, "urlopen", lambda *_a, **_kw: io.BytesIO(payload))
    monkeypatch.setattr(wespeaker_setup.subprocess, "run", lambda command, **_kw: SimpleNamespace(
        returncode=0, stderr="", stdout="") if "pip" in command else _create_venv_python(command, tmp_path))
    monkeypatch.setattr(wespeaker_setup, "status", lambda *_a: {"status": "ready"})
    events = []
    result = wespeaker_setup.prepare(tmp_path / "models", tmp_path / "runtime", {}, events.append)
    assert result["status"] == "ready"
    assert result["downloaded_files"] == ["wespeaker.onnx"]
    assert events[0]["file_completed_bytes"] == len(payload)
    assert (tmp_path / "models" / "wespeaker" / "wespeaker.onnx").read_bytes() == payload


def _create_venv_python(command, _tmp_path):
    env = Path(command[-1])
    python = wespeaker_setup._python(env)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()
    return SimpleNamespace(returncode=0, stderr="", stdout="")


def test_prepare_rejects_bad_size_and_digest_and_removes_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(wespeaker_setup.platform, "system", lambda: "Linux")
    payload = b"payload"
    monkeypatch.setattr(wespeaker_setup.urllib.request, "urlopen", lambda *_a, **_kw: io.BytesIO(payload))
    for index, (size, digest) in enumerate(((len(payload) + 1, hashlib.sha256(payload).hexdigest()),
                                             (len(payload), hashlib.sha256(b"wrong").hexdigest()))):
        monkeypatch.setattr(wespeaker_setup, "MODEL_SIZE", size)
        monkeypatch.setattr(wespeaker_setup, "WE_SPEAKER_SHA256", digest)
        target = tmp_path / str(index)
        try:
            wespeaker_setup.prepare(target / "models", target / "runtime", {})
            assert False, "expected integrity failure"
        except ValueError as exc:
            assert "verification" in str(exc)
        assert not list((target / "models" / "wespeaker").glob("*.part"))


def test_prepare_does_not_replace_invalid_custom_model(tmp_path, monkeypatch):
    custom = tmp_path / "custom.onnx"
    monkeypatch.setattr(wespeaker_setup, "_valid_model", lambda _path: False)
    monkeypatch.setattr(wespeaker_setup.urllib.request, "urlopen", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("downloaded")))
    result = wespeaker_setup.prepare(tmp_path / "models", tmp_path / "runtime", {"wespeaker_model": str(custom)})
    assert result["status"] == "setup_required"
    assert not custom.exists()


def test_managed_python_symlink_never_redirects_pip_to_host_python(tmp_path, monkeypatch):
    monkeypatch.setattr(wespeaker_setup.platform, "system", lambda: "Linux")
    env = tmp_path / "runtime" / "wespeaker" / "cuda"
    python = wespeaker_setup._python(env)
    python.parent.mkdir(parents=True)
    try:
        python.symlink_to(sys.executable)
    except (OSError, NotImplementedError) as exc:
        import pytest
        pytest.skip(f"symlink creation unavailable: {exc}")
    monkeypatch.setattr(wespeaker_setup, "_valid_model", lambda _path: True)
    monkeypatch.setattr(wespeaker_setup, "status", lambda *_a: {"status": "ready"})
    calls = []
    monkeypatch.setattr(wespeaker_setup.subprocess, "run", lambda command, **_kw: calls.append(command) or
                        SimpleNamespace(returncode=0, stderr="", stdout=""))
    result = wespeaker_setup.prepare(tmp_path / "models", tmp_path / "runtime", {
        "wespeaker_runtime_python": str(python),
    })
    assert result["status"] == "ready"
    assert calls and Path(calls[0][0]) == python.absolute()
    assert Path(calls[0][0]) != Path(sys.executable).absolute()
