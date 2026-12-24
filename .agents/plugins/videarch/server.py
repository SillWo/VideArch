#!/usr/bin/env python3
"""Install the bundled wheel in a user-owned venv and launch the MCP server."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PLUGIN_ROOT = Path(__file__).resolve().parent
MANAGED_RUNTIME = "video-transcribe-agent"


class BootstrapError(RuntimeError):
    pass


def _data_root() -> Path:
    override = os.environ.get("VT_PLUGIN_DATA_ROOT")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return Path(base) / MANAGED_RUNTIME if base else Path.home() / "AppData" / "Local" / MANAGED_RUNTIME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / MANAGED_RUNTIME
    base = os.environ.get("XDG_DATA_HOME")
    return Path(base) / MANAGED_RUNTIME if base else Path.home() / ".local" / "share" / MANAGED_RUNTIME


def _connection_path() -> Path:
    return _data_root() / "connection.json"


def _read_connection() -> dict[str, Any]:
    path = _connection_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise BootstrapError(f"Could not read plugin connection settings {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise BootstrapError(f"Plugin connection settings must be a JSON object: {path}")
    for key in ("config_file", "python"):
        if value.get(key) is not None and not isinstance(value[key], str):
            raise BootstrapError(f"Plugin connection setting {key!r} must be a string: {path}")
    return value


def _write_connection(value: dict[str, Any]) -> Path:
    path = _connection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _effective_config_file(connection: dict[str, Any] | None = None) -> str | None:
    explicit = os.environ.get("VT_CONFIG_FILE") or os.environ.get("VT_MODELS_CONFIG")
    value = explicit if explicit else (connection if connection is not None else _read_connection()).get("config_file")
    return str(Path(value).expanduser().resolve()) if value else None


def _validate_config_file(value: str | Path) -> str:
    try:
        path = Path(value).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError("path is not a regular file")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration must contain a JSON object")
    except (OSError, ValueError, RuntimeError) as exc:
        raise BootstrapError(f"Model configuration is invalid at {value}: {exc}") from exc
    return str(path)


def _repo_root() -> Path | None:
    for candidate in PLUGIN_ROOT.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return None


def _bundle_wheel() -> Path | None:
    wheels = sorted((PLUGIN_ROOT / "artifacts").glob("*.whl"))
    if len(wheels) > 1:
        raise BootstrapError("The plugin bundle contains more than one project wheel.")
    return wheels[0] if wheels else None


def _bundled_frame_selector() -> Path | None:
    """Return only a native library matching this supported host and plugin bundle."""
    if (sys.maxsize <= 2**32 or platform.machine().lower() not in {"amd64", "x86_64"}
            or os.name not in {"nt", "posix"}):
        return None
    if os.name == "nt":
        if sys.platform != "win32":
            return None
        name = "frame_selector-x86_64.dll"
    elif sys.platform == "linux":
        name = "frame_selector-x86_64.so"
    else:
        return None
    path = PLUGIN_ROOT / "artifacts" / name
    return path.resolve() if path.is_file() else None


def _version_from_project(root: Path) -> str:
    try:
        import tomllib
        data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        return str(data["project"]["version"])
    except (OSError, KeyError, ValueError) as exc:
        raise BootstrapError(f"Could not read the source project version: {exc}") from exc


def _source_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    for relative in (Path("pyproject.toml"), *sorted(
            path.relative_to(root) for folder in ("video_transcribe", "services", "utils")
            for path in (root / folder).rglob("*.py") if path.is_file())):
        path = root / relative
        if not path.is_file():
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _installation_source() -> tuple[Path, Path | None, str]:
    wheel = _bundle_wheel()
    if wheel is not None:
        digest = hashlib.sha256()
        with wheel.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return wheel, None, f"wheel-{digest.hexdigest()}"
    root = _repo_root()
    if root is None:
        raise BootstrapError("No bundled wheel or source checkout was found. Rebuild the plugin ZIP or install Python package source.")
    version = _version_from_project(root)
    return root, root, f"source-{version}-{_source_fingerprint(root)}"


def _interpreter() -> str:
    configured = os.environ.get("VT_PLUGIN_PYTHON") or _read_connection().get("python")
    candidate = configured or sys.executable
    resolved = shutil.which(candidate) if not Path(candidate).is_file() else candidate
    if not resolved:
        raise BootstrapError(f"Configured Python executable was not found: {candidate}")
    try:
        version = _python_version(resolved)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise BootstrapError(f"Could not inspect Python executable {resolved}: {exc}") from exc
    if version < (3, 12):
        raise BootstrapError(f"Python 3.12 or newer is required; {resolved} is {version[0]}.{version[1]}. Set VT_PLUGIN_PYTHON to a supported interpreter.")
    return str(Path(resolved).resolve())


def _python_version(executable: str | Path) -> tuple[int, ...]:
    result = subprocess.run([str(executable), "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
                            check=True, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=10)
    return tuple(int(part) for part in result.stdout.strip().split("."))


def _runtime_key(source_key: str, base_python: str) -> str:
    version = _python_version(base_python)
    identity = f"{source_key}\0{Path(base_python).resolve()}\0{'.'.join(map(str, version))}"
    return "runtime-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]


def _venv_python(environment: Path) -> Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _read_marker(path: Path, key: str) -> bool:
    try:
        return json.loads((path / ".video-transcribe-bootstrap.json").read_text(encoding="utf-8")).get("key") == key
    except (OSError, ValueError, AttributeError):
        return False


@contextlib.contextmanager
def _installation_lock(path: Path):
    """Serialize creation of a content-addressed runtime across plugin clients."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            deadline = time.monotonic() + 900
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise BootstrapError("Timed out waiting for another plugin runtime installation to finish.")
                    time.sleep(0.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            deadline = time.monotonic() + 900
            while True:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise BootstrapError("Timed out waiting for another plugin runtime installation to finish.")
                    time.sleep(0.1)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _install_runtime(data_root: Path, source: Path, source_root: Path | None, key: str,
                     base_python: str) -> Path:
    environments = data_root / "environments"
    target = environments / key
    python = _venv_python(target)
    environments.mkdir(parents=True, exist_ok=True)
    with _installation_lock(environments / f"{key}.lock"):
        if python.is_file() and _read_marker(target, key):
            return python
        # A previous interrupted install has no completion marker; discard only
        # this content-addressed runtime before retrying it in place.
        if target.exists():
            shutil.rmtree(target)
        try:
            install_env = os.environ.copy()
            install_env.pop("PYTHONPATH", None)
            install_env.pop("PYTHONHOME", None)
            install_env["PYTHONUTF8"] = "1"
            install_env["PYTHONIOENCODING"] = "utf-8"
            subprocess.run([base_python, "-m", "venv", str(target)], env=install_env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
            install_target = str(source)
            subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", install_target],
                           cwd=source_root or PLUGIN_ROOT, env=install_env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
            marker = {"key": key, "python": base_python,
                      "python_version": ".".join(map(str, _python_version(base_python))),
                      "source": str(source)}
            (target / ".video-transcribe-bootstrap.json").write_text(
                json.dumps(marker, indent=2) + "\n", encoding="utf-8")
            return python
        except subprocess.CalledProcessError as exc:
            parts = []
            for part in (exc.stdout, exc.stderr):
                if isinstance(part, bytes):
                    part = part.decode("utf-8", errors="replace")
                if part and part.strip():
                    parts.append(part.strip())
            details = "\n".join(parts)
            if details:
                print(details[-4000:], file=sys.stderr, flush=True)
            raise BootstrapError(f"Python package installation failed with exit code {exc.returncode}; see pip diagnostics above.") from exc
        finally:
            if target.exists() and not _read_marker(target, key):
                shutil.rmtree(target, ignore_errors=True)


def _check_config() -> list[str]:
    errors = []
    archive_value = os.environ.get("VT_ARCHIVE_ROOT")
    if archive_value:
        try:
            Path(archive_value).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            errors.append(f"VT_ARCHIVE_ROOT is invalid: {exc}")
    try:
        model_config = _effective_config_file()
    except BootstrapError as exc:
        return [*errors, str(exc)]
    if model_config:
        path = Path(model_config)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                errors.append("The model config must contain a JSON object.")
        except (OSError, ValueError) as exc:
            errors.append(f"The model config cannot be read as JSON: {exc}")
    return errors


def _media_tool(name: str, candidate: str | None = None) -> dict[str, Any]:
    """Resolve one FFmpeg executable and verify it without touching media files."""
    selected = candidate or shutil.which(name)
    if not selected:
        return {"path": None, "version": None, "available": False, "usable": False,
                "error": f"{name} was not found in PATH."}
    try:
        executable = str(Path(selected).expanduser().resolve(strict=True))
        if not Path(executable).is_file():
            raise OSError("path is not a file")
        result = subprocess.run([executable, "-version"], check=False, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=10)
        output = result.stdout or result.stderr
        first_line = next((line.strip() for line in output.splitlines() if line.strip()), "")
        if result.returncode != 0 or not first_line:
            raise OSError(f"version check exited with code {result.returncode}")
        report: dict[str, Any] = {"path": executable, "version": first_line, "available": True}
        if name == "ffmpeg":
            encoders = subprocess.run([executable, "-hide_banner", "-encoders"], check=False,
                                      capture_output=True, text=True, encoding="utf-8",
                                      errors="replace", timeout=10)
            encoder_output = encoders.stdout + encoders.stderr
            required_encoders = {
                encoder: encoders.returncode == 0 and encoder in encoder_output
                for encoder in ("libx264", "libopus")
            }
            report["required_encoders"] = required_encoders
            missing = [encoder for encoder, found in required_encoders.items() if not found]
            if missing:
                report["error"] = "FFmpeg is missing required encoders: " + ", ".join(missing)
        report["usable"] = (report["available"] and
                            (name != "ffmpeg" or all(report.get("required_encoders", {}).values())))
        return report
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"path": None, "version": None, "available": False, "usable": False, "error": str(exc)}


def _media_tool_usable(name: str, report: dict[str, Any] | None) -> bool:
    if not report or not report.get("available"):
        return False
    if "usable" in report:
        return bool(report["usable"])
    # Keep support for concise mocked/legacy diagnostics while enforcing the
    # production FFmpeg codec requirement in selector decisions.
    return name != "ffmpeg" or all(report.get("required_encoders", {}).values())


def _media_tools() -> dict[str, dict[str, Any]]:
    connection = _read_connection()
    tools: dict[str, dict[str, Any]] = {}
    for name in ("ffmpeg", "ffprobe"):
        # Use the same order for diagnostics, installation persistence, and MCP:
        # valid explicit choice, valid saved choice, then a valid PATH candidate.
        configured = os.environ.get(name.upper())
        selected = _media_tool(name, configured) if configured else None
        if _media_tool_usable(name, selected):
            tools[name] = selected
            continue
        persisted = connection.get(f"{name}_path")
        saved_tool = _media_tool(name, persisted) if isinstance(persisted, str) else None
        if _media_tool_usable(name, saved_tool):
            tools[name] = saved_tool
            continue
        path_tool = _media_tool(name, shutil.which(name))
        if _media_tool_usable(name, path_tool):
            tools[name] = path_tool
        else:
            # Preserve the best available diagnostics when no candidate can
            # satisfy the complete media tool contract.
            diagnostics = (selected, saved_tool, path_tool)
            tools[name] = next((candidate for candidate in diagnostics
                                if candidate and candidate["available"]), None) or next(
                                    (candidate for candidate in diagnostics if candidate),
                                    {"path": None, "version": None, "available": False,
                                     "usable": False, "error": f"{name} was not found in PATH."})
    return tools


def check() -> dict[str, Any]:
    """Read-only bootstrap diagnostics; does not create dirs or start models."""
    report: dict[str, Any] = {"python": None, "package_source": None, "runtime_installed": False,
                              "archive_mode": "contextual", "archive_setup_required": True,
                              "archive_configured": None,
                              "legacy_archive_root": os.environ.get("VT_ARCHIVE_ROOT"),
                              "models_config": os.environ.get("VT_CONFIG_FILE") or os.environ.get("VT_MODELS_CONFIG"),
                              "errors": []}
    try:
        report["python"] = _interpreter()
        source, source_root, source_key = _installation_source()
        key = _runtime_key(source_key, report["python"])
        report["package_source"] = str(source)
        report["package_version"] = source_key.split("-", 2)[1] if source_key.startswith("source-") else None
        report["runtime_key"] = key
        report["runtime_installed"] = _read_marker(_data_root() / "environments" / key, key)
        report["models_config"] = _effective_config_file()
    except (BootstrapError, OSError, subprocess.SubprocessError, ValueError) as exc:
        report["errors"].append(str(exc))
    report["errors"].extend(_check_config())
    report["configured"] = not report["errors"]
    report["ready"] = report["configured"] and report["runtime_installed"]
    report["runtime_ready"] = report["ready"]
    report["media_tools"] = _media_tools()
    report["preparation_ready"] = (report["ready"] and
                                   all(report["media_tools"][name]["available"]
                                       for name in ("ffmpeg", "ffprobe")) and
                                   all(report["media_tools"]["ffmpeg"].get("required_encoders", {}).values()))
    return report


def _run_mcp(python: Path) -> int:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    # Contextual archive selection belongs to each MCP request. Treat the old
    # process-wide root as a migration candidate in --check, never as a default.
    environment.pop("VT_ARCHIVE_ROOT", None)
    environment.pop("VIDEARCH_FRAME_SELECTOR_LIB", None)
    environment["VT_PLUGIN_BASE_PYTHON"] = sys.executable
    environment["VT_PLUGIN_LAUNCHED"] = "1"
    frame_selector = _bundled_frame_selector()
    if frame_selector is not None:
        environment["VIDEARCH_FRAME_SELECTOR_LIB"] = str(frame_selector)
    # Apply the exact usable selection exposed by --check. This changes only the
    # child environment, never the saved system PATH.
    selected_tools = _media_tools()
    selected_dirs = []
    for name, tool in selected_tools.items():
        if not _media_tool_usable(name, tool):
            continue
        environment[name.upper()] = tool["path"]
        parent = str(Path(tool["path"]).parent)
        if parent not in selected_dirs:
            selected_dirs.append(parent)
    if selected_dirs:
        environment["PATH"] = os.pathsep.join([*selected_dirs, environment.get("PATH", "")])
    # VT_MODELS_CONFIG remains a plugin-facing alias for model settings.
    if environment.get("VT_MODELS_CONFIG") and not environment.get("VT_CONFIG_FILE"):
        environment["VT_CONFIG_FILE"] = environment["VT_MODELS_CONFIG"]
    if not environment.get("VT_CONFIG_FILE") and not environment.get("VT_MODELS_CONFIG"):
        persisted_config = _effective_config_file()
        if persisted_config:
            environment["VT_CONFIG_FILE"] = persisted_config
    stable_cwd = _data_root()
    stable_cwd.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.chdir(stable_cwd)
    process = subprocess.Popen([str(python), "-I", "-m", "video_transcribe.mcp", "--contextual"],
                               cwd=stable_cwd, env=environment)
    previous_handlers = {}

    def forward(signum, _frame):
        if process.poll() is None:
            try:
                process.send_signal(signum)
            except OSError:
                process.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.signal(sig, forward)
        except (ValueError, OSError):
            pass
    try:
        return process.wait()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        configure = getattr(stream, "reconfigure", None)
        if configure is not None:
            try:
                configure(encoding="utf-8", errors="strict")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser(description=__doc__)
    bootstrap_mode = parser.add_mutually_exclusive_group()
    bootstrap_mode.add_argument("--check", action="store_true", help="Report bootstrap configuration without installing or starting MCP.")
    bootstrap_mode.add_argument("--install", action="store_true", help="Install the isolated Python runtime and update connection settings.")
    bootstrap_mode.add_argument("--prepare-update", action="store_true", help="Prepare plugin wheel runtime without changing connection settings.")
    config_mode = parser.add_mutually_exclusive_group()
    config_mode.add_argument("--config", type=Path, help="Persist a validated model settings JSON file during --install.")
    config_mode.add_argument("--clear-config", action="store_true", help="Clear the saved config path during --install.")
    args = parser.parse_args(argv)
    if (args.config is not None or args.clear_config) and not args.install:
        parser.error("--config and --clear-config are only valid with --install")
    if args.check:
        report = check()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["configured"] else 2
    try:
        config_value = args.config
        if config_value is None and not args.clear_config:
            config_value = os.environ.get("VT_CONFIG_FILE") or os.environ.get("VT_MODELS_CONFIG")
        config_file = _validate_config_file(config_value) if args.install and config_value else None
        base_python = _interpreter()
        source, source_root, source_key = _installation_source()
        key = _runtime_key(source_key, base_python)
        if args.install or args.prepare_update:
            python = _install_runtime(_data_root(), source, source_root, key, base_python)
            if args.prepare_update:
                subprocess.run([str(python), "-I", "-c",
                                "from video_transcribe.mcp import create_server; create_server(contextual=True)"],
                               cwd=_data_root(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               text=True, timeout=30)
                print(json.dumps({"ready": True, "python": str(python), "runtime_key": key}, ensure_ascii=False))
                return 0
            connection = _read_connection()
            connection["python"] = base_python
            for name, tool in _media_tools().items():
                if tool["available"]:
                    connection[f"{name}_path"] = tool["path"]
            if args.clear_config:
                connection.pop("config_file", None)
            elif config_file:
                connection["config_file"] = config_file
            _write_connection(connection)
            print(json.dumps({"ready": True, "python": str(python), "package_source": str(source),
                              "media_tools": _media_tools(),
                              "config_file": connection.get("config_file")}, ensure_ascii=False))
            return 0
        runtime = _data_root() / "environments" / key
        python = _venv_python(runtime)
        if not python.is_file() or not _read_marker(runtime, key):
            install_command = f'"{base_python}" "{PLUGIN_ROOT / "server.py"}" --install'
            raise BootstrapError(f"The isolated plugin runtime is not installed. Run {install_command}, then reconnect the plugin.")
        return _run_mcp(python)
    except (BootstrapError, OSError, subprocess.SubprocessError) as exc:
        print(f"Video Transcribe plugin bootstrap failed: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
