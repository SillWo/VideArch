import json

from video_transcribe import plugin_update as updater


def _marketplace(root, version):
    root.mkdir(parents=True, exist_ok=True)
    plugins = root / ".agents" / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    (plugins / "marketplace.json").write_text(json.dumps({
        "name": "videarch", "plugins": [{"name": "videarch", "source": {
            "source": "local", "path": "./.agents/plugins/videarch"}}]}), encoding="utf-8")
    plugin = plugins / "videarch"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.json").write_text(json.dumps({"name": "videarch", "version": version}), encoding="utf-8")
    (plugin / "server.py").write_text("", encoding="utf-8")
    (plugin / "mcp.json").write_text("{}", encoding="utf-8")
    artifacts = plugin / "artifacts"
    artifacts.mkdir()
    (artifacts / f"video_transcribe_agent-{version}-py3-none-any.whl").write_bytes(b"wheel")
    return root


def _state(version, source):
    return {"version": version, "source": str(source), "enabled": True, "local": True}


def _base(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "user_state_root", lambda: tmp_path)
    monkeypatch.setattr(updater, "_codex", lambda: "codex")
    old = _marketplace(tmp_path / "old", "1.0.0")
    state = _state("1.0.0", old)
    monkeypatch.setattr(updater, "_installed", lambda codex: state.copy())
    monkeypatch.setattr(updater, "_prepare", lambda path: None)
    runtime = tmp_path / "environments" / "runtime-test"
    runtime.mkdir(parents=True)
    executable = runtime / "Scripts" / "python.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"python")
    monkeypatch.setattr(updater, "_run", lambda *args, **kwargs: type("Result", (), {
        "returncode": 0, "stdout": json.dumps({"runtime_ready": True, "runtime_key": "runtime-test"}),
        "stderr": "",
    })())
    monkeypatch.setattr(updater.update_feed, "check_update", lambda force: {
        "status": "update_available", "current_version": state["version"],
        "latest_version": "1.1.0", "release_url": "https://example.test",
    })

    def prepare(version, destination):
        _marketplace(destination, version)

    monkeypatch.setattr(updater.update_feed, "prepare_release", prepare)

    def register(codex, source, cwd):
        version_file = updater._normal_path(source) / ".agents" / "plugins" / "videarch" / "plugin.json"
        state.update(_state(json.loads(version_file.read_text(encoding="utf-8"))["version"], source))

    monkeypatch.setattr(updater, "_register", register)
    return state, old


def test_requires_confirmation_and_version_mismatch_is_read_only(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "user_state_root", lambda: tmp_path)
    assert updater.apply_update() == {"status": "needs_confirmation"}
    assert updater.rollback_update() == {"status": "needs_confirmation"}
    monkeypatch.setattr(updater, "_codex", lambda: "codex")
    source = _marketplace(tmp_path / "source", "1.0.0")
    monkeypatch.setattr(updater, "_installed", lambda codex: _state("1.0.0", source))
    runtime = tmp_path / "environments" / "runtime-test" / "Scripts"
    runtime.mkdir(parents=True)
    (runtime / "python.exe").write_bytes(b"python")
    monkeypatch.setattr(updater, "_run", lambda *args, **kwargs: type("Result", (), {
        "returncode": 0, "stdout": json.dumps({"runtime_ready": True, "runtime_key": "runtime-test"}),
        "stderr": "",
    })())
    monkeypatch.setattr(updater.update_feed, "check_update", lambda force: {
        "status": "update_available", "current_version": "1.0.0", "latest_version": "1.1.0"})
    assert updater.apply_update(confirmed=True, expected_version="1.0.9")["status"] == "version_mismatch"


def test_update_and_manual_rollback(tmp_path, monkeypatch):
    state, old = _base(tmp_path, monkeypatch)
    assert updater.apply_update(confirmed=True)["status"] == "updated"
    assert state["version"] == "1.1.0"
    assert updater.rollback_update(confirmed=True) == {"status": "rolled_back", "version": "1.0.0"}
    assert state["source"] == str(old)
    assert not (tmp_path / "updates" / "last_good.json").exists()


def test_two_successive_upgrades_keep_latest_rollback(tmp_path, monkeypatch):
    state, _ = _base(tmp_path, monkeypatch)
    assert updater.apply_update(confirmed=True)["status"] == "updated"
    monkeypatch.setattr(updater.update_feed, "check_update", lambda force: {
        "status": "update_available", "current_version": "1.1.0", "latest_version": "1.2.0"})
    assert updater.apply_update(confirmed=True)["status"] == "updated"
    assert state["version"] == "1.2.0"
    result = updater.rollback_update(confirmed=True)
    assert result == {"status": "rolled_back", "version": "1.1.0"}


def test_failed_registration_restores_previous_registration(tmp_path, monkeypatch):
    state, old = _base(tmp_path, monkeypatch)
    register = updater._register
    calls = []

    def fail_new(codex, source, cwd):
        calls.append(source)
        if source != str(old):
            raise RuntimeError("activation broke")
        register(codex, source, cwd)

    monkeypatch.setattr(updater, "_register", fail_new)
    assert updater.apply_update(confirmed=True)["status"] == "update_failed"
    assert state["source"] == str(old)
    assert calls[-1] == str(old)


def test_missing_old_source_prevents_detach(tmp_path, monkeypatch):
    state, old = _base(tmp_path, monkeypatch)
    (old / ".agents" / "plugins" / "videarch" / "plugin.json").unlink()
    called = []
    monkeypatch.setattr(updater, "_register", lambda *args: called.append(args))
    assert updater.apply_update(confirmed=True)["status"] == "previous_source_missing"
    assert not called


def test_missing_previous_runtime_prevents_update_without_network_or_detach(tmp_path, monkeypatch):
    state, _ = _base(tmp_path, monkeypatch)
    (tmp_path / "environments" / "runtime-test" / "Scripts" / "python.exe").unlink()
    feed_calls = []
    monkeypatch.setattr(updater.update_feed, "check_update", lambda force: feed_calls.append(force))
    register_calls = []
    monkeypatch.setattr(updater, "_register", lambda *args: register_calls.append(args))

    result = updater.apply_update(confirmed=True)

    assert result["status"] == "rollback_unavailable"
    assert "current version was retained" in result["message"]
    assert state["version"] == "1.0.0"
    assert not feed_calls
    assert not register_calls


def test_broken_previous_runtime_prevents_manual_rollback_detach(tmp_path, monkeypatch):
    state, _ = _base(tmp_path, monkeypatch)
    assert updater.apply_update(confirmed=True)["status"] == "updated"
    (tmp_path / "environments" / "runtime-test" / "Scripts" / "python.exe").unlink()
    monkeypatch.setattr(updater, "_run", lambda *args, **kwargs: type("Result", (), {
        "returncode": 2, "stdout": "", "stderr": "runtime broken",
    })())
    register_calls = []
    monkeypatch.setattr(updater, "_register", lambda *args: register_calls.append(args))

    result = updater.rollback_update(confirmed=True)

    assert result["status"] == "rollback_unavailable"
    assert "current version and rollback journal were retained" in result["message"]
    assert state["version"] == "1.1.0"
    assert (tmp_path / "updates" / "last_good.json").exists()
    assert not register_calls


def test_interrupted_update_recovers_before_offline_feed(tmp_path, monkeypatch):
    state, old = _base(tmp_path, monkeypatch)
    updates = tmp_path / "updates"
    target = _marketplace(updates / "staged", "1.1.0")
    updater._write_json(updates / "pending.json", {
        "old_version": "1.0.0", "old_source": str(old),
        "target_version": "1.1.0", "target_source": str(target),
    })
    state.update(_state("1.1.0", target))
    monkeypatch.setattr(updater.update_feed, "check_update", lambda force: {"status": "unavailable"})
    assert updater.apply_update(confirmed=True)["status"] == "unavailable"
    assert state["source"] == str(old)
    assert not (updates / "pending.json").exists()


def test_rollback_conflict_preserves_registration(tmp_path, monkeypatch):
    state, _ = _base(tmp_path, monkeypatch)
    assert updater.apply_update(confirmed=True)["status"] == "updated"
    external = _marketplace(tmp_path / "external", "9.0.0")
    state.update(_state("9.0.0", external))
    assert updater.rollback_update(confirmed=True)["status"] == "rollback_conflict"
    assert state["source"] == str(external)


def test_registration_checks_add_exit_codes(monkeypatch, tmp_path):
    calls = []

    def run(args, cwd):
        calls.append(args)
        return type("Result", (), {"returncode": 1, "stdout": "", "stderr": "failed"})()

    monkeypatch.setattr(updater, "_run", run)
    try:
        updater._register("codex", str(tmp_path), tmp_path)
    except RuntimeError as exc:
        assert "Marketplace removal failed" in str(exc)
    else:
        raise AssertionError("failed remove should stop registration")
    assert len(calls) == 1


def test_updater_subprocess_detaches_stdin_and_disables_shell(monkeypatch, tmp_path):
    captured = {}
    expected = type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    def run(args, **kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(updater.subprocess, "run", run)
    result = updater._run(["codex", "plugin", "list"], cwd=tmp_path)

    assert result is expected
    assert captured["stdin"] is updater.subprocess.DEVNULL
    assert captured["shell"] is False


def test_failed_plugin_add_after_detach_triggers_restore(monkeypatch, tmp_path):
    calls = []

    def run(args, cwd):
        calls.append(args)
        failed_add = args[1:3] == ["plugin", "add"]
        return type("Result", (), {
            "returncode": 1 if failed_add else 0,
            "stdout": "", "stderr": "plugin add failed" if failed_add else "",
        })()

    monkeypatch.setattr(updater, "_run", run)
    try:
        updater._register("codex", str(tmp_path), tmp_path)
    except RuntimeError as exc:
        assert "Codex CLI operation failed" in str(exc)
    else:
        raise AssertionError("failed plugin add must fail registration")
    assert [call[1:3] for call in calls] == [
        ["plugin", "marketplace"], ["plugin", "marketplace"], ["plugin", "add"]]
