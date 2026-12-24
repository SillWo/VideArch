"""Universal, per-user archive selection and setup."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

from .config import AppConfig, resolve_config

_REGISTRY_VERSION = 1
_REGISTRY_LOCK = threading.RLock()


def user_state_root() -> Path:
    """Return the OS user-data directory used by the archive setup registry."""
    explicit = os.environ.get("VT_PLUGIN_DATA_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return (Path(base) / "video-transcribe-agent").resolve()
        return (Path.home() / "AppData" / "Local" / "video-transcribe-agent").resolve()
    elif sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "video-transcribe-agent").resolve()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return (base / "video-transcribe-agent").resolve()


def _absolute(value: str | os.PathLike, label="path") -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    # Inspect the lexical path before resolving it: resolve() follows junctions
    # and would erase evidence that a selected archive traverses a reparse point.
    probe = Path(path.anchor)
    for part in path.parts[1:]:
        probe = probe / part
        if _is_reparse(probe): raise ValueError(f"{label} must not traverse symlinks or reparse points")
    return path.resolve(strict=False)


def _canonical_root(value: str | os.PathLike) -> str:
    return os.path.normcase(str(_absolute(value, "project root")))


def _json_read(path: Path, default=None):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value
    except (OSError, ValueError):
        return default


@contextlib.contextmanager
def _registry_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _REGISTRY_LOCK:
        lock = path.with_suffix(path.suffix + ".lock")
        with lock.open("a+b") as stream:
            if os.name == "nt":
                import msvcrt
                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0:
                    stream.write(b"0"); stream.flush()
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                try: yield
                finally:
                    stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try: yield
                finally: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _atomic_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        if os.name == "nt":
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    os.replace(temp, path)
                    break
                except OSError as exc:
                    if getattr(exc, "winerror", None) not in {5, 32, 33} or time.monotonic() >= deadline:
                        raise
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
        else:
            os.replace(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError): temp.unlink()


def _deep_merge(base, patch):
    result = dict(base) if isinstance(base, dict) else {}
    for key, value in (patch.items() if isinstance(patch, dict) else ()):
        result[key] = _deep_merge(result.get(key), value) if isinstance(value, dict) else value
    return result


def _is_reparse(path: Path):
    if path.is_symlink(): return True
    try:
        import stat
        return bool(path.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except (AttributeError, OSError): return False


def _try_file_locks(paths):
    """Take a set of cross-process locks without waiting; return handles or None."""
    held = []
    try:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("a+b")
            if os.name == "nt":
                import msvcrt
                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0: stream.write(b"0"); stream.flush()
                stream.seek(0)
                try: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    stream.close(); raise BlockingIOError()
            else:
                import fcntl
                try: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    stream.close(); raise BlockingIOError()
            held.append(stream)
        return held
    except (BlockingIOError, OSError):
        for stream in reversed(held): stream.close()
        return None


def _release_file_locks(held):
    if not held: return
    for stream in reversed(held):
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except OSError: pass
        stream.close()


class ArchiveSetup:
    def __init__(self, config_file=None, state_root=None):
        self.config_file = Path(config_file).expanduser().resolve() if config_file else (
            Path(os.environ["VT_CONFIG_FILE"]).expanduser().resolve() if os.environ.get("VT_CONFIG_FILE") else None)
        self.state_root = Path(state_root).expanduser().resolve() if state_root else user_state_root()
        self.registry_path = self.state_root / "archives.json"
        self._legacy = self._legacy_root()

    def _legacy_root(self):
        data = _json_read(self.config_file) if self.config_file and self.config_file.exists() else _json_read(self.state_root / "model-settings.json", {})
        value = data.get("root") if isinstance(data, dict) else None
        try: return str(_absolute(value, "legacy archive root")) if value else None
        except ValueError: return None

    def _registry(self):
        if not self.registry_path.exists(): return {"schema_version": _REGISTRY_VERSION, "bindings": {}}
        data = _json_read(self.registry_path)
        if not isinstance(data, dict) or data.get("schema_version") != _REGISTRY_VERSION or not isinstance(data.get("bindings"), dict):
            raise ValueError(f"Archive registry is unreadable or has an unsupported version: {self.registry_path}")
        data.setdefault("pending_relocations", {})
        return data

    def _personal_root(self, context):
        candidate = context.get("personal_workspace_root")
        if candidate:
            return _canonical_root(candidate)
        config = _json_read(self.config_file) if self.config_file else {}
        candidate = config.get("personal_workspace_root") if isinstance(config, dict) else None
        if candidate: return _canonical_root(candidate)
        codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))).expanduser()
        config_path = codex_home / "config.toml"
        try:
            with config_path.open("rb") as stream: codex = tomllib.load(stream)
            candidate = (codex.get("desktop") or {}).get("projectlessWorkspaceRoot")
        except (OSError, ValueError, tomllib.TOMLDecodeError):
            candidate = None
        return _canonical_root(candidate) if candidate else None

    def _context(self, context):
        if not isinstance(context, dict): return None, None, []
        kind = context.get("kind")
        if kind == "project":
            roots = context.get("project_roots")
            if not isinstance(roots, list) or not roots: return None, None, []
            normalized = sorted({_canonical_root(item) for item in roots})
            key = "project:" + hashlib.sha256(json.dumps(normalized, separators=(",", ":")).encode()).hexdigest()
            return key, normalized, [str(Path(root) / "meeting-archive") for root in normalized]
        if kind == "personal":
            root = _canonical_root(context["personal_workspace_root"]) if context.get("personal_workspace_root") else None
            if not root:
                try: root = self._registry().get("personal_workspace_root")
                except ValueError: root = None
            if not root: root = self._personal_root(context)
            if not root: return None, None, []
            return "personal:" + root, [root], [str(Path(root) / "meeting-archive")]
        if kind == "explicit":
            root = _canonical_root(context.get("archive_root", ""))
            return None, root, [root]
        return None, None, []

    @staticmethod
    def _marker(root: Path):
        marker = root / "archive.json"
        if not root.is_dir() or marker.is_symlink() or not marker.is_file(): return None
        value = _json_read(marker)
        if not isinstance(value, dict) or value.get("schema_version") != 1: return None
        try: parsed = str(uuid.UUID(str(value.get("archive_id"))))
        except (ValueError, TypeError, AttributeError): return None
        return {"schema_version": 1, "archive_id": parsed}

    def _result(self, status, archive_root=None, context_key=None, candidates=None, reason=None, **extra):
        out = {"status": status, "archive_root": archive_root, "context_key": context_key,
               "candidates": list(candidates or []), "reason": reason}
        if self._legacy: out["legacy_archive_root"] = self._legacy
        try:
            registry = self._registry()
            lookup = archive_root or self._legacy
            pending = registry.get("pending_relocations", {}).get(os.path.normcase(str(Path(lookup).resolve()))) if lookup else None
            if pending is None and lookup:
                for source, item in registry.get("pending_relocations", {}).items():
                    if os.path.normcase(str(Path(item.get("destination", "")).resolve())) == os.path.normcase(str(Path(lookup).resolve())):
                        pending = {"archive_root": source, **item}
                        break
            if pending: out["pending_relocation"] = {"archive_root": lookup, **dict(pending)}
        except (ValueError, OSError): pass
        out.update(extra)
        return out

    def status(self, context: dict) -> dict:
        try: key, context_value, candidates = self._context(context)
        except (TypeError, ValueError) as exc: return self._result("needs_context", reason=str(exc))
        if not key and not (isinstance(context, dict) and context.get("kind") == "explicit"):
            reason = "Personal workspace could not be resolved" if isinstance(context, dict) and context.get("kind") == "personal" else "A trusted project or personal context is required"
            return self._result("needs_context", reason=reason)
        if isinstance(context, dict) and context.get("kind") == "explicit":
            root = context_value
            marker = self._marker(Path(root))
            if marker: return self._result("ready", root, None, [root])
            return self._result("needs_setup", root, None, [root], "Explicit archive must be created or connected")
        try: binding = self._registry()["bindings"].get(key)
        except ValueError as exc: return self._result("needs_recovery", context_key=key, candidates=candidates, reason=str(exc))
        if binding is None:
            if isinstance(context, dict) and context.get("kind") == "project" and len(context_value) > 1:
                return self._result("needs_selection", context_key=key, candidates=candidates, reason="Choose an archive location for these project roots")
            return self._result("needs_setup", context_key=key, candidates=candidates, reason="Archive has not been configured")
        root = binding.get("archive_root")
        try: root = str(_absolute(root, "archive root"))
        except (TypeError, ValueError): return self._result("needs_recovery", context_key=key, candidates=candidates, reason="Saved archive path is invalid")
        marker = self._marker(Path(root))
        if marker is None or marker["archive_id"] != binding.get("archive_id"):
            return self._result("needs_recovery", root, key, candidates, "Configured archive is missing, unreadable, or has been replaced")
        return self._result("ready", root, key, candidates)

    def _load_model_settings(self):
        if not self.config_file or not self.config_file.exists():
            value = _json_read(self.state_root / "model-settings.json", {})
        else:
            value = _json_read(self.config_file)
        if not isinstance(value, dict): raise ValueError(f"Could not read configuration file {self.config_file}")
        excluded = {"root", "state_dir", "cache_dir", "config_file", "personal_workspace_root"}
        return {key: item for key, item in value.items() if key not in excluded}

    def configure(self, context: dict, archive_root: str | None = None, action: str = "create", confirmed: bool = False) -> dict:
        # Path identity and the registry's first-setup decision must be resolved
        # under the same process and interprocess lock as the eventual writes.
        with _registry_lock(self.registry_path.with_name("archives.lock")):
            return self._configure_locked(context, archive_root, action, confirmed)

    def _configure_locked(self, context: dict, archive_root: str | None, action: str, confirmed: bool) -> dict:
        if action not in {"create", "connect"}: raise ValueError("action must be 'create' or 'connect'")
        key, context_value, candidates = self._context(context)
        explicit = isinstance(context, dict) and context.get("kind") == "explicit"
        if not key and not explicit: return self._result("needs_context", reason="A trusted project or personal context is required")
        if explicit:
            target = _absolute(archive_root or context.get("archive_root"), "archive root")
        else:
            if isinstance(context, dict) and context.get("kind") == "project" and len(context_value) > 1 and not archive_root:
                return self._result("needs_selection", context_key=key, candidates=candidates, reason="Choose an archive location for these project roots")
            target = _absolute(archive_root or candidates[0], "archive root")
            if isinstance(context, dict) and context.get("kind") == "project":
                chosen = [Path(root) for root in context_value if os.path.normcase(str(target)) == os.path.normcase(str(Path(root) / "meeting-archive"))]
                if not chosen: raise ValueError("Project archive must be meeting-archive under one of the selected roots")
                for part in (chosen[0], chosen[0] / "meeting-archive"):
                    if part.is_symlink(): raise ValueError("Project archive must not traverse symlinks or reparse points")
        # Read readiness and decide whether this is the implicit first setup
        # while holding the same lock used to publish its marker and binding.
        # Otherwise a concurrent first caller can make a second caller see
        # an occupied target but a stale needs_setup state.
        state = self.status(context)
        if state["status"] == "ready" and os.path.normcase(state.get("archive_root", "")) == os.path.normcase(str(target)):
            shared = self._load_model_settings()
            if shared:
                self.state_root.mkdir(parents=True, exist_ok=True)
                _atomic_json(self.state_root / "model-settings.json", shared)
            return state
        default_target_empty = not target.exists() or (target.is_dir() and not any(target.iterdir()))
        auto_first = not explicit and state["status"] == "needs_setup" and action == "create" and not archive_root and default_target_empty
        if not confirmed and not auto_first:
            return self._result("needs_setup", str(target), key, candidates, "Explicit confirmation is required")
        try:
            pending_registry = self._registry().get("pending_relocations", {})
            if any(os.path.normcase(str(Path(item.get("destination", "")).resolve())) == os.path.normcase(str(target))
                   for item in pending_registry.values()):
                return self._result("needs_recovery", str(target), key, candidates,
                                    "This destination is reserved by a confirmed archive relocation")
        except ValueError as exc:
            return self._result("needs_recovery", str(target), key, candidates, str(exc))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink(): raise ValueError("Archive root must not be a symlink")
        if action == "create":
            if target.exists() and any(target.iterdir()):
                marker = self._marker(target)
                if not marker: raise ValueError("Refusing to overwrite an unrelated non-empty directory")
                archive_id = marker["archive_id"]
            else:
                target.mkdir(parents=True, exist_ok=True)
                archive_id = str(uuid.uuid4())
                _atomic_json(target / "archive.json", {"schema_version": 1, "archive_id": archive_id})
        else:
            marker = self._marker(target)
            if marker:
                archive_id = marker["archive_id"]
            elif confirmed and target.is_dir() and (target / "meetings").is_dir():
                owned = {"meetings", "settings.json", "catalog.sqlite3", "catalog.sqlite3-wal", "catalog.sqlite3-shm",
                         "jobs.sqlite3", "jobs.sqlite3-wal", "jobs.sqlite3-shm", ".archive.lock", ".job-coordinator.lock",
                         "logs", "cache", "models", "runtime", "runtimes"}
                if any(item.name not in owned for item in target.iterdir()):
                    raise ValueError("Refusing to adopt archive containing unrelated files")
                archive_id = str(uuid.uuid4())
                _atomic_json(target / "archive.json", {"schema_version": 1, "archive_id": archive_id})
            else:
                raise ValueError("Connect requires a recognizable archive with meetings/; confirmation is required to mark it")
        if not explicit:
            registry = self._registry()
            registry["bindings"][key] = {"archive_root": str(target), "archive_id": archive_id}
            if isinstance(context, dict) and context.get("kind") == "personal": registry["personal_workspace_root"] = context_value[0]
            _atomic_json(self.registry_path, registry)
        shared = self._load_model_settings()
        if shared:
            self.state_root.mkdir(parents=True, exist_ok=True)
            _atomic_json(self.state_root / "model-settings.json", shared)
        return self.status(context) if not explicit else self._result("ready", str(target), None, [str(target)])

    def archive_config(self, archive_root: str) -> AppConfig:
        root = _absolute(archive_root, "archive root")
        if not self._marker(root): raise ValueError("Archive is not configured; call setup first")
        local_path = root / "settings.json"
        local = _json_read(local_path, None) if local_path.exists() else {}
        shared_path = self.state_root / "model-settings.json"
        shared = _json_read(shared_path, None) if shared_path.exists() else {}
        base = _json_read(self.config_file, None) if self.config_file and self.config_file.exists() else {}
        if not isinstance(local, dict) or not isinstance(shared, dict): raise ValueError("Archive model settings are unreadable")
        if not isinstance(base, dict): raise ValueError("Base model configuration is unreadable")
        values = _deep_merge(_deep_merge(shared, base), local)
        values.pop("root", None); values.pop("state_dir", None); values.pop("cache_dir", None)
        values.setdefault("model_dir", str(self.state_root / "models"))
        values.setdefault("runtime_root", str(self.state_root / "runtimes"))
        values["cache_dir"] = str(root / "cache")
        return resolve_config(root, config_values=values)

    def relocate(self, archive_root: str, destination: str, confirmed: bool = False) -> dict:
        if not confirmed: return {"status": "needs_confirmation", "archive_root": archive_root, "destination": destination}
        source = _absolute(archive_root, "archive root")
        dest = _absolute(destination, "destination")
        if source == dest or source in dest.parents or dest in source.parents: raise ValueError("Source and destination cannot be equal or nested")
        if not self._marker(source): raise ValueError("Archive is not configured or its marker is invalid")
        if dest.exists(): raise ValueError("Destination must not already exist")
        asset_paths = self._shared_assets_under(source)
        if asset_paths:
            return {"status": "needs_runtime_setup", "archive_root": str(source), "destination": str(dest),
                    "paths": asset_paths,
                    "reason": "Shared model or runtime assets are stored inside this archive; configure them outside the archive before relocating."}
        for path in (source, *source.parents):
            if _is_reparse(path): raise ValueError("Archive paths must not traverse symlinks or reparse points")
        for path in source.rglob("*"):
            if _is_reparse(path): raise ValueError("Archive contains a symlink or reparse point")
        # This external lock remains held through transfer and registry publication.
        with _registry_lock(self.registry_path.with_name("archives.lock")):
            return self._relocate_locked(source, dest)

    def _shared_assets_under(self, source: Path):
        configs = []
        for path in (self.state_root / "model-settings.json", self.config_file, source / "settings.json"):
            if not path or not path.is_file(): continue
            value = _json_read(path, None)
            if not isinstance(value, dict):
                raise ValueError(f"Could not safely inspect model settings: {path}")
            configs.append(value)
        path_keys = {"model_dir", "model_path", "runtime_root", "runtime_python", "runtime_path", "runtime_pythons",
                     "executable", "weights", "weights_path", "aligner_model_path",
                     "wespeaker_model", "wespeaker_runtime_python"}
        found = set()
        def visit(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in path_keys:
                        candidates = child.values() if key == "runtime_pythons" and isinstance(child, dict) else (child,)
                        for item in candidates:
                            if not isinstance(item, str): continue
                            try:
                                candidate = Path(item).expanduser()
                                if candidate.is_absolute():
                                    candidate = candidate.resolve(strict=False)
                                    if candidate.exists() and candidate.is_relative_to(source): found.add(str(candidate))
                            except (OSError, ValueError): pass
                    else:
                        visit(child)
            elif isinstance(value, list):
                for child in value: visit(child)
        for config in configs: visit(config)
        return sorted(found, key=os.path.normcase)

    def _relocate_locked(self, source: Path, dest: Path):
        held = _try_file_locks([source / ".archive.lock", source / ".job-coordinator.lock"])
        busy = "Archive lock is held by another process" if held is None else self._archive_busy(source)
        if held is not None: _release_file_locks(held)
        if busy:
            registry = self._registry()
            registry.setdefault("pending_relocations", {})[os.path.normcase(str(source))] = {"destination": str(dest), "confirmed": True}
            _atomic_json(self.registry_path, registry)
            return {"status": "archive_busy", "archive_root": str(source), "destination": str(dest), "reason": busy, "pending_relocation": True}
        dest.parent.mkdir(parents=True, exist_ok=True)
        staged = None
        moved_source = False
        try:
            if source.stat().st_dev == dest.parent.stat().st_dev:
                os.replace(source, dest)
                moved_source = True
                self._rebase_archive(dest, source, dest)
            else:
                staging = dest.with_name(dest.name + f".{uuid.uuid4().hex}.staging")
                staged = staging
                shutil.copytree(source, staging, symlinks=False)
                if self._tree_digest(source) != self._tree_digest(staging):
                    shutil.rmtree(staging)
                    raise OSError("Archive copy verification failed")
                self._rebase_archive(staging, source, dest)
                os.replace(staging, dest)
                staged = None
        except PermissionError as exc:
            if staged and staged.exists(): shutil.rmtree(staged, ignore_errors=True)
            if moved_source and dest.exists():
                with contextlib.suppress(OSError): os.replace(dest, source)
            registry = self._registry()
            registry.setdefault("pending_relocations", {})[os.path.normcase(str(source))] = {"destination": str(dest), "confirmed": True}
            _atomic_json(self.registry_path, registry)
            return {"status": "archive_busy", "archive_root": str(source), "destination": str(dest),
                    "reason": f"Archive is open by another process: {exc}", "pending_relocation": True}
        except Exception:
            if staged and staged.exists(): shutil.rmtree(staged, ignore_errors=True)
            if moved_source and dest.exists():
                with contextlib.suppress(OSError): os.replace(dest, source)
            raise
        registry = self._registry()
        for binding in registry["bindings"].values():
            if os.path.normcase(binding.get("archive_root", "")) == os.path.normcase(str(source)): binding["archive_root"] = str(dest)
        registry.setdefault("pending_relocations", {}).pop(os.path.normcase(str(source)), None)
        try:
            _atomic_json(self.registry_path, registry)
        except Exception:
            if moved_source and dest.exists():
                with contextlib.suppress(OSError): os.replace(dest, source)
            elif not moved_source and dest.exists():
                shutil.rmtree(dest, ignore_errors=True)
            raise
        if not moved_source:
            shutil.rmtree(source)
        self._rebase_connection(dest, source)
        return {"status": "relocated", "archive_root": str(dest), "destination": str(dest)}

    @staticmethod
    def _archive_busy(root: Path):
        db_path = root / "jobs.sqlite3"
        if db_path.exists():
            try:
                db = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1)
                try:
                    active = db.execute("SELECT 1 FROM jobs WHERE state IN ('queued','running') LIMIT 1").fetchone()
                    coord = db.execute("SELECT state,pid,pid_created FROM coordinator WHERE id=1").fetchone()
                    if active: return "Archive has queued or active jobs"
                    if coord and coord[0] in {"running", "launching"}:
                        from .jobs import _process_alive
                        if coord[1] and _process_alive(coord[1], coord[2]): return "Archive coordinator is active"
                finally: db.close()
            except sqlite3.Error as exc: return f"Could not safely inspect archive jobs: {exc}"
        return None

    @staticmethod
    def _tree_digest(root: Path):
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*")):
            if path.is_symlink(): digest.update((str(path.relative_to(root)) + "->" + os.readlink(path)).encode()); continue
            if path.is_file():
                digest.update(str(path.relative_to(root)).encode())
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
        return digest.digest()

    @staticmethod
    def _rebase_archive(root: Path, old: Path, new: Path):
        path_fields = {"model_path", "model_dir", "runtime_root", "runtime_path", "cache_path", "cache_dir",
                       "checkpoint_path", "checkpoint_dir", "work_dir", "output_dir", "temp_dir"}
        def rebase_path(value):
            if not isinstance(value, str): return value
            try:
                path = Path(value)
                resolved = path.resolve(strict=False)
                if path.is_absolute() and resolved.is_relative_to(old): return str(new / resolved.relative_to(old))
            except (OSError, ValueError): pass
            return value
        def rebase_owned(value):
            if isinstance(value, dict):
                return {key: (rebase_path(item) if key in path_fields else rebase_owned(item)) for key, item in value.items()}
            if isinstance(value, list): return [rebase_owned(item) for item in value]
            return value
        settings = root / "settings.json"
        if settings.is_file():
            value = _json_read(settings, {})
            if isinstance(value, dict):
                updated = rebase_owned(value)
                if updated != value: _atomic_json(settings, updated)
        dbpath = root / "jobs.sqlite3"
        if dbpath.is_file():
            from contextlib import closing
            with closing(sqlite3.connect(dbpath)) as db:
                for table, columns in (("jobs", ("options", "progress", "checkpoints")), ("settings", ("value",))):
                    try: present = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                    except sqlite3.Error: continue
                    for column in set(columns) & present:
                        for rowid, raw in db.execute(f"SELECT rowid,{column} FROM {table} WHERE {column} IS NOT NULL").fetchall():
                            try: value = json.loads(raw)
                            except (TypeError, ValueError): continue
                            updated = ([rebase_path(item) for item in value] if table == "jobs" and column == "checkpoints" and isinstance(value, list)
                                       else rebase_owned(value))
                            if updated != value: db.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?", (json.dumps(updated, ensure_ascii=False), rowid))
                db.commit()
        directory = root / "meetings"
        if directory.exists():
            for checkpoint in directory.rglob("checkpoints/*.json"):
                if _is_reparse(checkpoint): continue
                value = _json_read(checkpoint)
                if isinstance(value, (dict, list)):
                    updated = rebase_owned(value)
                    if updated != value: _atomic_json(checkpoint, updated)

    def _rebase_connection(self, root: Path, old: Path):
        path = self.state_root / "connection.json"
        value = _json_read(path)
        if not isinstance(value, dict): return
        configured = value.get("config_file")
        try:
            if configured and Path(configured).expanduser().resolve(strict=False).is_relative_to(old):
                external = self.state_root / "model-settings.json"
                if not external.exists(): _atomic_json(external, self._load_model_settings())
                value["config_file"] = str(external)
                _atomic_json(path, value)
        except (OSError, ValueError, TypeError): return
