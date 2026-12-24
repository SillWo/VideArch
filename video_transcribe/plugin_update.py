"""Transactional updater for the locally installed Codex VideArch plugin."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import update_feed
from .setup import user_state_root

_PLUGIN = "videarch@videarch"
_MARKETPLACE = "videarch"


class _Busy(Exception):
    pass


class _NotInstalled(Exception):
    pass


@contextlib.contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise _Busy from exc
    try:
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(name)


def _normal_path(value: str) -> Path:
    if value.startswith("\\\\?\\"):
        value = value[4:]
    return Path(value).expanduser().resolve()


def _codex() -> str | None:
    return shutil.which("codex")


def _run(args: list[str], *, cwd: Path, timeout: int = 120) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    base = os.environ.get("VT_PLUGIN_BASE_PYTHON") or getattr(sys, "_base_executable", None)
    if base:
        env["VT_PLUGIN_BASE_PYTHON"] = base
    return subprocess.run(
        args, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, shell=False,
    )


def _require_success(result: subprocess.CompletedProcess) -> None:
    if result.returncode:
        raise RuntimeError("Codex CLI operation failed")


def _installed(codex: str) -> dict:
    result = _run(
        [codex, "plugin", "list", "--marketplace", _MARKETPLACE, "--json"],
        cwd=Path(tempfile.gettempdir()),
    )
    _require_success(result)
    data = json.loads(result.stdout)
    rows = data if isinstance(data, list) else data.get("installed", data.get("plugins", [])) if isinstance(data, dict) else []
    for row in rows:
        if row.get("pluginId") == _PLUGIN or row.get("id") == _PLUGIN or row.get("name") == _PLUGIN:
            source = row.get("marketplaceSource")
            local = isinstance(source, dict) and source.get("sourceType") == "local"
            if isinstance(source, dict):
                source = source.get("path") or source.get("source")
            return {
                "version": str(row.get("version") or ""),
                "source": str(source or ""),
                "enabled": row.get("enabled") is True and row.get("installed", True) is True,
                "local": local,
            }
    raise _NotInstalled("Local VideArch plugin is not installed")


def _register(codex: str, source: str, cwd: Path) -> None:
    removed = _run([codex, "plugin", "marketplace", "remove", _MARKETPLACE, "--json"], cwd=cwd)
    remove_text = (removed.stdout + removed.stderr).lower()
    if removed.returncode and "marketplace `videarch` is not configured or installed" not in remove_text:
        raise RuntimeError("Marketplace removal failed")
    _require_success(_run([codex, "plugin", "marketplace", "add", source, "--json"], cwd=cwd))
    _require_success(_run([codex, "plugin", "add", _PLUGIN, "--json"], cwd=cwd))


def _marketplace_root(codex: str) -> str | None:
    result = _run([codex, "plugin", "marketplace", "list", "--json"], cwd=Path(tempfile.gettempdir()))
    _require_success(result)
    data = json.loads(result.stdout)
    rows = data.get("marketplaces", []) if isinstance(data, dict) else []
    for row in rows:
        if row.get("name") == _MARKETPLACE:
            return str(row.get("root") or row.get("path") or "") or None
    return None


def _verify(codex: str, version: str, source: str) -> None:
    actual = _installed(codex)
    if not actual["local"] or not actual["enabled"] or actual["version"] != version:
        raise RuntimeError("Plugin registration did not verify")
    if _normal_path(actual["source"]) != _normal_path(source):
        raise RuntimeError("Plugin source did not verify")


def _restore(codex: str, journal: dict, cwd: Path) -> None:
    old_source = str(_normal_path(journal["old_source"]))
    _verify_source(old_source, journal["old_version"])
    _register(codex, old_source, cwd)
    _verify(codex, journal["old_version"], old_source)


def _verify_source(source: str, version: str) -> None:
    path = _normal_path(source)
    marketplace = path / ".agents" / "plugins" / "marketplace.json"
    manifest = path / ".agents" / "plugins" / "videarch" / "plugin.json"
    server = path / ".agents" / "plugins" / "videarch" / "server.py"
    mcp = path / ".agents" / "plugins" / "videarch" / "mcp.json"
    if not marketplace.is_file() or not manifest.is_file() or not server.is_file() or not mcp.is_file():
        raise RuntimeError("Marketplace source for recovery is missing")
    try:
        market_data = json.loads(marketplace.read_text(encoding="utf-8"))
        plugin_data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        market_data, plugin_data = {}, {}
    entries = [entry for entry in market_data.get("plugins", []) if isinstance(entry, dict) and entry.get("name") == _MARKETPLACE]
    expected_source = {"source": "local", "path": "./.agents/plugins/videarch"}
    wheel = path / ".agents" / "plugins" / "videarch" / "artifacts" / f"video_transcribe_agent-{version}-py3-none-any.whl"
    if (market_data.get("name") != _MARKETPLACE or len(entries) != 1
            or entries[0].get("source") != expected_source
            or plugin_data.get("name") != "videarch" or plugin_data.get("version") != version
            or not wheel.is_file()):
        raise RuntimeError("Marketplace recovery version does not match")


def _prepare(path: Path) -> None:
    server = path / ".agents" / "plugins" / "videarch" / "server.py"
    if not server.is_file():
        raise RuntimeError("Prepared marketplace is missing server.py")
    python = os.environ.get("VT_PLUGIN_BASE_PYTHON") or getattr(sys, "_base_executable", sys.executable)
    result = _run([python, str(server), "--prepare-update"], cwd=Path(tempfile.gettempdir()), timeout=900)
    if result.returncode:
        raise RuntimeError("Runtime preparation failed")
    result = _run([python, str(server), "--check"], cwd=Path(tempfile.gettempdir()), timeout=300)
    if result.returncode:
        raise RuntimeError("Runtime check failed")
    if json.loads(result.stdout).get("runtime_ready") is not True:
        raise RuntimeError("Prepared runtime is not ready")


def _check_source_runtime(source: str) -> None:
    """Confirm a marketplace's existing runtime is usable without installing it."""
    server = _normal_path(source) / ".agents" / "plugins" / "videarch" / "server.py"
    python = os.environ.get("VT_PLUGIN_BASE_PYTHON") or getattr(sys, "_base_executable", sys.executable)
    result = _run([python, str(server), "--check"], cwd=Path(tempfile.gettempdir()), timeout=300)
    if result.returncode:
        raise RuntimeError("Previous runtime check failed")
    try:
        report = json.loads(result.stdout)
    except (TypeError, ValueError):
        raise RuntimeError("Previous runtime check returned invalid data") from None
    key = report.get("runtime_key") if isinstance(report, dict) else None
    if not isinstance(report, dict) or report.get("runtime_ready") is not True or not isinstance(key, str):
        raise RuntimeError("Previous isolated runtime is not ready")
    if not key or key in {".", ".."} or Path(key).name != key or "/" in key or "\\" in key:
        raise RuntimeError("Previous runtime check returned an unsafe runtime key")
    environments = (user_state_root() / "environments").resolve()
    runtime = (environments / key).resolve()
    if runtime.parent != environments:
        raise RuntimeError("Previous runtime path is outside the user environment directory")
    candidates = (runtime / "Scripts" / "python.exe", runtime / "bin" / "python")
    if not any(candidate.is_file() for candidate in candidates):
        raise RuntimeError("Previous runtime Python executable is missing")


def _recover_pending(codex: str, cwd: Path) -> bool:
    path = user_state_root() / "updates" / "pending.json"
    if not path.exists():
        return False
    journal = json.loads(path.read_text(encoding="utf-8"))
    allowed = {_normal_path(journal["old_source"]), _normal_path(journal["target_source"])}
    try:
        current = _installed(codex)
    except _NotInstalled:
        root = _marketplace_root(codex)
        if root and _normal_path(root) not in allowed:
            raise RuntimeError("Plugin source changed during interrupted update")
        current = None
    if current and not current["local"]:
        raise RuntimeError("Installed plugin is not registered from a local marketplace")
    if current and current["source"] and _normal_path(current["source"]) not in allowed:
        raise RuntimeError("Plugin source changed during interrupted update")
    _restore(codex, journal, cwd)
    path.unlink(missing_ok=True)
    return True


def _do_update(expected_version: str | None) -> dict:
    codex = _codex()
    if not codex:
        return {"status": "codex_unavailable"}
    root = user_state_root() / "updates"
    root.mkdir(parents=True, exist_ok=True)
    cwd = Path(tempfile.gettempdir())
    try:
        _recover_pending(codex, cwd)
    except Exception:
        return {"status": "recovery_required", "message": "Interrupted update could not be safely recovered"}

    old = _installed(codex)
    if not old["enabled"] or not old["local"] or not old["source"]:
        return {"status": "installation_unusable"}
    try:
        _verify_source(old["source"], old["version"])
    except Exception:
        return {"status": "previous_source_missing", "message": "Installed marketplace cannot be used for recovery"}
    try:
        _check_source_runtime(old["source"])
    except Exception:
        return {"status": "rollback_unavailable", "message": "Previous version runtime is unavailable; current version was retained"}

    feed = update_feed.check_update(force=True)
    if feed.get("status") == "unavailable":
        return {"status": "unavailable", "message": "Update feed is unavailable"}
    if feed.get("status") == "up_to_date":
        return {"status": "up_to_date", "current_version": feed.get("current_version")}
    version = str(feed.get("latest_version") or "")
    if feed.get("status") != "update_available" or not version:
        return {"status": "unavailable", "message": "No newer stable release is available"}
    if expected_version is not None and expected_version != version:
        return {"status": "version_mismatch", "latest_version": version}
    if old["version"] != feed.get("current_version"):
        return {"status": "stale_session", "message": "Installed plugin version differs from the running version"}

    dest = Path(tempfile.mkdtemp(prefix=f"release-{version}-", dir=root))
    try:
        update_feed.prepare_release(version, dest)
        if not any(dest.iterdir()):
            raise RuntimeError("Release preparation produced an empty marketplace")
        _prepare(dest)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    current = _installed(codex)
    if not current["local"] or not current["enabled"] or current["version"] != old["version"] or _normal_path(current["source"]) != _normal_path(old["source"]):
        shutil.rmtree(dest, ignore_errors=True)
        return {"status": "stale_session", "message": "Plugin registration changed during preparation"}
    journal = {
        "old_version": old["version"], "old_source": old["source"],
        "target_version": version, "target_source": str(dest), "created_at": int(time.time()),
    }
    pending = root / "pending.json"
    last_good = root / "last_good.json"
    _write_json(pending, journal)
    try:
        _register(codex, str(dest), cwd)
        _verify(codex, version, str(dest))
    except Exception:
        try:
            _restore(codex, journal, cwd)
            pending.unlink(missing_ok=True)
        except Exception:
            return {"status": "recovery_required", "message": "Update failed and recovery remains pending"}
        return {"status": "update_failed", "message": "Plugin update failed; prior registration restored"}
    os.replace(pending, last_good)
    return {"status": "updated", "previous_version": old["version"], "version": version, "release_url": feed.get("release_url")}


def apply_update(*, confirmed: bool = False, expected_version: str | None = None) -> dict:
    if confirmed is not True:
        return {"status": "needs_confirmation"}
    try:
        with _lock(user_state_root() / "updates" / "lock"):
            return _do_update(expected_version)
    except _Busy:
        return {"status": "busy"}
    except Exception:
        return {"status": "update_failed", "message": "Plugin update operation failed"}


def rollback_update(*, confirmed: bool = False) -> dict:
    if confirmed is not True:
        return {"status": "needs_confirmation"}
    try:
        with _lock(user_state_root() / "updates" / "lock"):
            codex = _codex()
            if not codex:
                return {"status": "codex_unavailable"}
            cwd = Path(tempfile.gettempdir())
            if _recover_pending(codex, cwd):
                return {"status": "interrupted_update_recovered"}
            path = user_state_root() / "updates" / "last_good.json"
            if not path.exists():
                return {"status": "no_rollback_available"}
            journal = json.loads(path.read_text(encoding="utf-8"))
            current = _installed(codex)
            if (not current["local"] or not current["enabled"]
                    or current["version"] != journal["target_version"]
                    or _normal_path(current["source"]) != _normal_path(journal["target_source"])):
                return {"status": "rollback_conflict", "message": "Installed plugin source changed since the update"}
            _verify_source(journal["old_source"], journal["old_version"])
            try:
                _check_source_runtime(journal["old_source"])
            except Exception:
                return {"status": "rollback_unavailable", "message": "Previous version runtime is unavailable; current version and rollback journal were retained"}
            original = {"old_version": current["version"], "old_source": current["source"]}
            try:
                _restore(codex, journal, cwd)
            except Exception:
                _register(codex, original["old_source"], cwd)
                _verify(codex, original["old_version"], original["old_source"])
                return {"status": "rollback_failed", "message": "Rollback failed; current registration restored"}
            path.unlink(missing_ok=True)
            return {"status": "rolled_back", "version": journal["old_version"]}
    except _Busy:
        return {"status": "busy"}
    except Exception:
        return {"status": "rollback_failed", "message": "Plugin rollback operation failed"}
