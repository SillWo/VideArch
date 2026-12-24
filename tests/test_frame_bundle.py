from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
from scripts import build_frame_selector

ROOT = Path(__file__).resolve().parents[1]


def load_server():
    spec = importlib.util.spec_from_file_location("videarch_frame_test_server", ROOT / ".agents/plugins/videarch/server.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("platform_value,os_name,suffix", [
    ("win32", "nt", ".dll"), ("linux", "posix", ".so"),
])
def test_frame_library_is_selected_only_for_matching_supported_host(tmp_path, monkeypatch, platform_value, os_name, suffix):
    server = load_server()
    plugin = tmp_path / "plugin"
    artifacts = plugin / "artifacts"
    artifacts.mkdir(parents=True)
    library = artifacts / f"frame_selector-x86_64{suffix}"
    library.write_bytes(b"library")
    monkeypatch.setattr(server, "PLUGIN_ROOT", plugin)
    monkeypatch.setattr(server.sys, "platform", platform_value)
    monkeypatch.setattr(server, "os", type("OS", (), {"name": os_name})())
    monkeypatch.setattr(server.sys, "maxsize", 2**63 - 1)
    monkeypatch.setattr(server.platform, "machine", lambda: "x86_64")
    assert server._bundled_frame_selector() == library.resolve()


def test_frame_library_is_ignored_for_unsupported_arch_and_missing_bundle(tmp_path, monkeypatch):
    server = load_server()
    plugin = tmp_path / "plugin"
    (plugin / "artifacts").mkdir(parents=True)
    (plugin / "artifacts/frame_selector-x86_64.so").write_bytes(b"library")
    monkeypatch.setattr(server, "PLUGIN_ROOT", plugin)
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(server, "os", type("OS", (), {"name": "posix"})())
    monkeypatch.setattr(server.sys, "maxsize", 2**63 - 1)
    assert server._bundled_frame_selector() is None
    monkeypatch.setattr(server.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(server.sys, "maxsize", 2**32 - 1)
    assert server._bundled_frame_selector() is None
    monkeypatch.setattr(server.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(server.sys, "maxsize", 2**63 - 1)
    monkeypatch.setattr(server.sys, "platform", "darwin")
    assert server._bundled_frame_selector() is None


def test_auto_build_skips_rustup_without_active_supported_host(monkeypatch, tmp_path):
    monkeypatch.delenv("VIDEARCH_FRAME_TARGETS", raising=False)
    monkeypatch.setattr(build_frame_selector.shutil, "which", lambda _: "rustc")
    monkeypatch.setattr(build_frame_selector, "host_target", lambda _rustc: None)
    assert build_frame_selector.build(output_dir=tmp_path) == []


@pytest.mark.parametrize("targets", [
    ["x86_64-pc-windows-gnu", "x86_64-pc-windows-gnullvm"],
    ["not-a-rust-target"],
])
def test_explicit_unsupported_or_colliding_targets_fail_before_build(monkeypatch, tmp_path, targets):
    monkeypatch.setattr(build_frame_selector.shutil, "which", lambda _: "rustc")
    monkeypatch.setattr(build_frame_selector.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must validate before building"))
    with pytest.raises(ValueError):
        build_frame_selector.build(targets=targets, output_dir=tmp_path)
