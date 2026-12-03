import json
import os
import sqlite3
import threading
import uuid
from contextlib import closing
from pathlib import Path

import pytest

import video_transcribe.setup as vt_setup
from video_transcribe.setup import ArchiveSetup, user_state_root


def project(root, *roots):
    return {"kind": "project", "project_roots": [str(path) for path in roots]}


def setup_at(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("VT_PLUGIN_DATA_ROOT", str(state))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-config"))
    monkeypatch.delenv("VT_CONFIG_FILE", raising=False)
    return ArchiveSetup(state_root=state), state


@pytest.mark.skipif(os.name != "nt", reason="Windows atomic replace retry")
def test_atomic_json_retries_transient_windows_replace_error(tmp_path, monkeypatch):
    destination = tmp_path / "settings.json"
    real_replace = vt_setup.os.replace
    calls = 0

    def replace_once(source, target):
        nonlocal calls
        calls += 1
        if calls == 1:
            error = OSError("sharing violation")
            error.winerror = 32
            raise error
        real_replace(source, target)

    monkeypatch.setattr(vt_setup.os, "replace", replace_once)
    vt_setup._atomic_json(destination, {"ready": True})

    assert calls == 2
    assert json.loads(destination.read_text()) == {"ready": True}
    assert not list(tmp_path.glob("settings.json.*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Windows atomic replace retry")
def test_atomic_json_propagates_persistent_replace_error_and_cleans_temp(tmp_path, monkeypatch):
    destination = tmp_path / "settings.json"
    destination.write_text('{"old": true}')
    ticks = iter(i / 3 for i in range(20))

    def denied_replace(source, target):
        error = OSError("access denied")
        error.winerror = 5
        raise error

    monkeypatch.setattr(vt_setup.os, "replace", denied_replace)
    monkeypatch.setattr(vt_setup.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(vt_setup.time, "sleep", lambda delay: None)
    with pytest.raises(OSError, match="access denied"):
        vt_setup._atomic_json(destination, {"new": True})

    assert destination.read_text() == '{"old": true}'
    assert not list(tmp_path.glob("settings.json.*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher fallback")
def test_windows_user_state_root_matches_launcher_without_localappdata(tmp_path, monkeypatch):
    monkeypatch.delenv("VT_PLUGIN_DATA_ROOT", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    expected = Path.home() / "AppData" / "Local" / "video-transcribe-agent"
    existed_before = expected.exists()
    assert user_state_root() == expected.resolve()
    assert expected.exists() == existed_before


def test_two_profiles_and_shared_personal_binding(tmp_path, monkeypatch):
    root = tmp_path / "project"
    first, _ = setup_at(tmp_path, monkeypatch)
    assert first.status(project(root, root))["status"] == "needs_setup"
    ready = first.configure(project(root, root))
    second = ArchiveSetup(state_root=first.state_root)
    assert ready["status"] == "ready"
    assert second.status(project(root, root))["archive_root"] == str(root / "meeting-archive")
    independent = ArchiveSetup(state_root=tmp_path / "profile-b-state")
    assert independent.status(project(root, root))["status"] == "needs_setup"
    assert independent.configure(project(root, root))["status"] == "needs_setup"
    assert independent.configure(project(root, root), confirmed=True)["status"] == "ready"

    personal = {"kind": "personal", "personal_workspace_root": str(tmp_path / "personal")}
    assert second.configure(personal)["status"] == "ready"
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(f'[desktop]\nprojectlessWorkspaceRoot = "{tmp_path / "other-personal"}"\n')
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    assert ArchiveSetup(state_root=first.state_root).status(personal)["status"] == "ready"
    assert ArchiveSetup(state_root=first.state_root).status({"kind": "personal"})["archive_root"] == str(tmp_path / "personal" / "meeting-archive")


def test_project_selection_key_is_order_independent_and_changed_set_needs_selection(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    a, b = tmp_path / "a", tmp_path / "b"
    context = project(tmp_path, a, b)
    initial = setup.status(context)
    assert initial["status"] == "needs_selection"
    selected = setup.configure(context, archive_root=str(a / "meeting-archive"), confirmed=True)
    assert selected["status"] == "ready"
    assert setup.status(project(tmp_path, b, a))["archive_root"] == str(a / "meeting-archive")
    assert setup.status(project(tmp_path, a))["status"] == "needs_setup"


def test_untrusted_or_missing_context_never_guesses_cwd(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    assert setup.status({})["status"] == "needs_context"
    assert setup.status({"kind": "personal"})["status"] == "needs_context"
    assert not list(tmp_path.iterdir())


def test_replaced_or_missing_bound_archive_enters_recovery(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    root = tmp_path / "project"
    context = project(tmp_path, root)
    setup.configure(context)
    archive = root / "meeting-archive"
    marker = json.loads((archive / "archive.json").read_text())
    marker["archive_id"] = str(uuid.uuid4())
    (archive / "archive.json").write_text(json.dumps(marker))
    assert setup.status(context)["status"] == "needs_recovery"
    (archive / "archive.json").unlink()
    assert setup.status(context)["status"] == "needs_recovery"
    with pytest.raises(ValueError):
        setup.archive_config(str(archive))


def test_status_is_read_only_and_config_is_archive_scoped(tmp_path, monkeypatch):
    setup, state = setup_at(tmp_path, monkeypatch)
    global_config = tmp_path / "old.json"
    global_config.write_text(json.dumps({"root": str(tmp_path / "wrong"), "state_dir": str(tmp_path / "other"),
                                        "model_dir": str(tmp_path / "shared-models"), "cache_dir": str(tmp_path / "wrong-cache")}))
    setup = ArchiveSetup(config_file=global_config, state_root=state)
    root = tmp_path / "project"
    context = project(tmp_path, root)
    before = list(tmp_path.iterdir())
    assert setup.status(context)["status"] == "needs_setup"
    assert list(tmp_path.iterdir()) == before
    setup.configure(context)
    config = setup.archive_config(str(root / "meeting-archive"))
    assert config.root == (root / "meeting-archive").resolve()
    assert config.model_dir == (tmp_path / "shared-models").resolve()
    assert config.cache_dir == (root / "meeting-archive" / "cache").resolve()
    assert (state / "model-settings.json").exists()


def test_fresh_archives_share_models_and_runtimes_but_keep_cache_local(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    first_root, second_root = tmp_path / "one", tmp_path / "two"
    first = setup.configure(project(tmp_path, first_root))
    second = setup.configure(project(tmp_path, second_root))
    first_config = setup.archive_config(first["archive_root"])
    second_config = setup.archive_config(second["archive_root"])
    assert first_config.model_dir == second_config.model_dir
    assert first_config.values["runtime_root"] == second_config.values["runtime_root"]
    assert first_config.cache_dir != second_config.cache_dir


def test_invalid_local_settings_are_not_silently_ignored(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    context = project(tmp_path, tmp_path / "project")
    ready = setup.configure(context)
    local_settings = Path(ready["archive_root"]) / "settings.json"
    local_settings.write_text("{")
    with pytest.raises(ValueError, match="unreadable"):
        setup.archive_config(ready["archive_root"])


def test_concurrent_bindings_are_not_lost(tmp_path, monkeypatch):
    for run in range(20):
        run_root = tmp_path / f"distinct-{run}"
        setup = ArchiveSetup(state_root=run_root / "state")
        contexts = [project(run_root, run_root / "a"), project(run_root, run_root / "b")]
        results = []
        errors = []
        start = threading.Barrier(len(contexts))

        def configure_together(context):
            try:
                start.wait()
                results.append(setup.configure(context))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=configure_together, args=(context,)) for context in contexts]
        for thread in threads: thread.start()
        for thread in threads: thread.join()

        assert not errors
        assert len(results) == len(contexts)
        assert all(result["status"] == "ready" for result in results)
        data = json.loads(setup.registry_path.read_text())
        assert len(data["bindings"]) == 2


def test_concurrent_same_archive_creation_uses_one_marker_id(tmp_path, monkeypatch):
    for run in range(20):
        run_root = tmp_path / f"run-{run}"
        setup = ArchiveSetup(state_root=run_root / "state")
        context = project(run_root, run_root / "same")
        results = []
        errors = []
        start = threading.Barrier(8)

        def configure_together():
            try:
                start.wait()
                results.append(setup.configure(context))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=configure_together) for _ in range(8)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()

        assert not errors
        assert len(results) == 8
        assert all(result["status"] == "ready" for result in results)
        registry = json.loads(setup.registry_path.read_text())
        binding = next(iter(registry["bindings"].values()))
        marker = json.loads((run_root / "same" / "meeting-archive" / "archive.json").read_text())
        assert marker["archive_id"] == binding["archive_id"]


def test_refreshes_base_model_settings_and_connects_real_archive_layout(tmp_path, monkeypatch):
    from video_transcribe.archive import RecordingArchive
    from video_transcribe.catalog import Catalog
    from video_transcribe.jobs import JobManager

    setup, state = setup_at(tmp_path, monkeypatch)
    root = tmp_path / "legacy"
    RecordingArchive(root)
    catalog = Catalog(root)
    catalog_db = catalog._connect()
    catalog_db.close()
    JobManager(root, config={"root": str(root), "values": {}})
    (root / "logs").mkdir()
    (root / "cache").mkdir()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model_dir": str(tmp_path / "models-v1"), "roles": {"asr": {"model": "v1"}}}))
    setup = ArchiveSetup(config_file=config_path, state_root=state)
    context = {"kind": "explicit", "archive_root": str(root)}
    assert setup.configure(context, action="connect", confirmed=True)["status"] == "ready"
    config_path.write_text(json.dumps({"model_dir": str(tmp_path / "models-v2"), "roles": {"asr": {"device": "cuda"}}}))
    app_config = setup.archive_config(str(root))
    assert app_config.model_dir == (tmp_path / "models-v2").resolve()
    assert app_config.values["roles"]["asr"] == {"model": "v1", "device": "cuda"}


def test_relocating_legacy_connection_creates_external_settings_file(tmp_path, monkeypatch):
    setup, state = setup_at(tmp_path, monkeypatch)
    source = tmp_path / "archive"
    setup.configure({"kind": "explicit", "archive_root": str(source)}, confirmed=True)
    (state / "connection.json").write_text(json.dumps({"config_file": str(source / "settings.json"), "python": "python.exe"}))
    destination = tmp_path / "moved-legacy"
    result = setup.relocate(str(source), str(destination), confirmed=True)
    assert result["status"] == "relocated"
    connection = json.loads((state / "connection.json").read_text())
    assert connection["config_file"] == str(state / "model-settings.json")
    assert connection["python"] == "python.exe"
    assert json.loads(Path(connection["config_file"]).read_text()) == {}


def test_relocation_blocks_existing_shared_runtime_inside_archive(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("VT_PLUGIN_DATA_ROOT", str(state))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-config"))
    archive = tmp_path / "project" / "meeting-archive"
    runtime = archive / "cache" / "runtimes" / "parakeet"
    config_path = tmp_path / "legacy-config.json"
    config_path.write_text(json.dumps({"runtime_root": str(runtime.parent),
                                       "runtime_pythons": {"transcribe": str(runtime / "python.exe")},
                                       "weights_path": str(runtime / "python.exe")}))
    setup = ArchiveSetup(config_file=config_path, state_root=state)
    context = project(tmp_path, tmp_path / "project")
    assert setup.configure(context)["status"] == "ready"
    runtime.mkdir(parents=True)
    (runtime / "python.exe").write_bytes(b"runtime")
    destination = tmp_path / "relocated"
    result = setup.relocate(str(archive), str(destination), confirmed=True)
    assert result["status"] == "needs_runtime_setup"
    assert set(result["paths"]) == {str(runtime.parent.resolve()), str((runtime / "python.exe").resolve())}
    assert archive.exists() and not destination.exists()
    assert setup.status(context)["archive_root"] == str(archive)


def test_pending_destination_cannot_be_created_by_setup(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    context = project(tmp_path, tmp_path / "project")
    setup.configure(context)
    source = tmp_path / "project" / "meeting-archive"
    db_path = source / "jobs.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE jobs (state TEXT)")
        db.execute("INSERT INTO jobs VALUES ('running')")
        db.commit()
    destination = tmp_path / "archive-move"
    assert setup.relocate(str(source), str(destination), confirmed=True)["status"] == "archive_busy"
    blocked = setup.configure({"kind": "explicit", "archive_root": str(destination)}, confirmed=True)
    assert blocked["status"] == "needs_recovery"
    assert "reserved" in blocked["reason"]
    assert not destination.exists()


def test_busy_relocation_persists_confirmed_intent_and_idle_move_rebases_owned_paths(tmp_path, monkeypatch):
    setup, _ = setup_at(tmp_path, monkeypatch)
    archive = tmp_path / "project" / "meeting-archive"
    context = project(tmp_path, tmp_path / "project")
    setup.configure(context)
    db_path = archive / "jobs.sqlite3"
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("CREATE TABLE jobs (job_id TEXT, state TEXT, options TEXT, checkpoints TEXT)")
        db.execute("CREATE TABLE coordinator (id INTEGER, state TEXT, pid INTEGER, pid_created REAL)")
        db.execute("INSERT INTO jobs VALUES ('j1','queued','{}','[]')")
        db.execute("INSERT INTO jobs VALUES ('j2','awaiting_cpu_approval','{}','[]')")
        db.execute("INSERT INTO coordinator VALUES (1,'idle',NULL,NULL)")
        db.commit()
    destination = tmp_path / "moved"
    busy = setup.relocate(str(archive), str(destination), confirmed=True)
    assert busy["status"] == "archive_busy"
    assert ArchiveSetup(state_root=setup.state_root).status(context)["pending_relocation"]["destination"] == str(destination)
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("UPDATE jobs SET state='completed' WHERE job_id='j1'"); db.commit()
    transcript = archive / "transcript.keep"
    transcript.write_bytes(b"verbatim\r\n")
    settings = {"runtime_root": str(archive / "runtime"), "quote": str(archive / "literal transcript"), "model_dir": str(tmp_path / "models")}
    (archive / "settings.json").write_text(json.dumps(settings))
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("UPDATE jobs SET options=?, checkpoints=?", (json.dumps({"model_path": str(archive / "models"), "quote": str(archive / "said text")}), json.dumps([str(archive / "work" / "cp.json")])))
        db.commit()
    moved = setup.relocate(str(archive), str(destination), confirmed=True)
    assert moved["status"] == "relocated"
    assert not archive.exists() and destination.exists()
    assert (destination / "transcript.keep").read_bytes() == b"verbatim\r\n"
    settings_after = json.loads((destination / "settings.json").read_text())
    assert settings_after["runtime_root"] == str(destination / "runtime")
    assert settings_after["quote"] == str(archive / "literal transcript")
    with closing(sqlite3.connect(destination / "jobs.sqlite3")) as db:
        options, checkpoints = db.execute("SELECT options,checkpoints FROM jobs WHERE job_id='j1'").fetchone()
        waiting_state = db.execute("SELECT state FROM jobs WHERE job_id='j2'").fetchone()[0]
    assert json.loads(options)["model_path"] == str(destination / "models")
    assert json.loads(options)["quote"] == str(archive / "said text")
    assert json.loads(checkpoints) == [str(destination / "work" / "cp.json")]
    assert waiting_state == "awaiting_cpu_approval"
    assert setup.status(context)["archive_root"] == str(destination)
    assert "pending_relocation" not in setup.status(context)

