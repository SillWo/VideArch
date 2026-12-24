from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import venv
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / ".agents" / "plugins" / "videarch"
SCHEMA_PLUGIN = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
SCHEMA_MCP = "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"


def _official_schema(url: str) -> dict:
    try:
        import jsonschema
    except ImportError:
        pytest.skip("jsonschema is not installed in the test environment")
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            schema = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        pytest.skip(f"Could not fetch official plugin schema: {exc}")
    return schema


def _validate_official(document: dict, url: str) -> None:
    import jsonschema
    jsonschema.validate(document, _official_schema(url))


def _run(args: list[str], *, cwd: Path, env: dict[str, str] | None = None,
         timeout: float | None = None) -> subprocess.CompletedProcess:
    environment = os.environ.copy() if env is None else env.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(args, cwd=cwd, env=environment, capture_output=True, text=True,
                          encoding="utf-8", errors="strict", check=False, timeout=timeout)


def _environment_without_python_overrides() -> dict[str, str]:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    return environment


def _plugin_server_module():
    spec = importlib.util.spec_from_file_location("video_transcribe_plugin_server_test", PLUGIN / "server.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _pip_wheel(tmp_path: Path) -> Path:
    output = tmp_path / "wheel"
    output.mkdir()
    result = _run([sys.executable, "-m", "pip", "wheel", "--no-deps", ".", "--wheel-dir", str(output)],
                  cwd=ROOT, env=_environment_without_python_overrides())
    assert result.returncode == 0, result.stderr
    wheels = list(output.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0]


def test_project_metadata_declares_portable_minimal_runtime() -> None:
    import tomllib
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["name"] == "video-transcribe-agent"
    assert project["version"] == "0.6.0"
    assert project["requires-python"] == ">=3.12"
    assert project["scripts"]["video-transcribe"] == "video_transcribe.cli:main"
    dependencies = "\n".join(project["dependencies"]).lower()
    assert "mcp" in dependencies and "pillow" in dependencies and "onnxruntime" in dependencies
    assert all(package not in dependencies for package in ("fastapi", "electron", "obs", "rapidocr"))
    extras = project["optional-dependencies"]
    assert {"gigaam", "nemotron", "wespeaker", "e5", "kontur-punctuation"}.issubset(extras)


def test_plugin_manifests_match_official_schemas_and_marketplace_paths() -> None:
    manifest = json.loads((PLUGIN / "plugin.json").read_text(encoding="utf-8"))
    mcp = json.loads((PLUGIN / "mcp.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "0.6.0"
    onboarding = manifest["extensions"]["com.openai"]["onboardingSkill"]
    assert onboarding.startswith("./") and ".." not in onboarding.split("/")
    assert (PLUGIN / onboarding[2:]).is_file()
    _validate_official(manifest, SCHEMA_PLUGIN)
    _validate_official(mcp, SCHEMA_MCP)
    server = mcp["mcpServers"]["video-transcribe"]
    assert server["command"] == "python"
    assert server["args"] == ["${PLUGIN_ROOT}/server.py"]
    assert server["cwd"] == "${PLUGIN_ROOT}"

    marketplace = json.loads((ROOT / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8"))
    entry = marketplace["plugins"][0]
    assert entry["source"]["path"] == "./.agents/plugins/videarch"
    assert (ROOT / entry["source"]["path"][2:]).resolve() == PLUGIN.resolve()


def test_plugin_build_is_a_complete_root_installable_zip(tmp_path: Path) -> None:
    output = tmp_path / "bundle.zip"
    result = _run([sys.executable, str(ROOT / "scripts" / "build_agent_plugin.py"), "--output", str(output)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert output.is_file()
    source_wheels = list((PLUGIN / "artifacts").glob("video_transcribe_agent-*.whl"))
    assert len(source_wheels) == 1, "Local marketplace installs need a bundled wheel outside the checkout."
    with zipfile.ZipFile(output) as package:
        names = set(package.namelist())
        assert {"plugin.json", "mcp.json", "server.py", "skills/add-recording/SKILL.md",
                "skills/search-meetings/SKILL.md", "skills/setup-archive/SKILL.md",
                "references/archive-setup.md", "install.ps1", "install.sh"}.issubset(names)
        wheels = [name for name in names if name.startswith("artifacts/") and name.endswith(".whl")]
        assert len(wheels) == 1
        assert not any(name.startswith("video-transcribe/") for name in names)
        bundled_manifest = json.loads(package.read("plugin.json"))
        onboarding = bundled_manifest["extensions"]["com.openai"]["onboardingSkill"]
        onboarding_path = onboarding.removeprefix("./")
        assert onboarding.startswith("./")
        assert ".." not in onboarding_path.split("/")
        assert onboarding_path in names
        assert onboarding_path == "skills/setup-archive/SKILL.md"
        _validate_official(bundled_manifest, SCHEMA_PLUGIN)
        _validate_official(json.loads(package.read("mcp.json")), SCHEMA_MCP)
        with zipfile.ZipFile(package.open(wheels[0])) as wheel:
            wheel_files = set(wheel.namelist())
        assert "video_transcribe/archive.py" in wheel_files
        assert "video_transcribe/media.py" in wheel_files
        assert "video_transcribe/preparation.py" in wheel_files
        assert "video_transcribe/inspection.py" in wheel_files
        assert "services/asr_engine.py" in wheel_files
        assert "video_transcribe/models/gigaam.py" in wheel_files
        assert "video_transcribe/models/adapters.py" in wheel_files
        assert "services/diarization_runtime.py" in wheel_files
        assert "video_transcribe/models/wespeaker_setup.py" in wheel_files
        assert any(name.startswith("utils/") and name.endswith(".py") for name in wheel_files)
        requirements = {name.rsplit("/", 1)[-1] for name in wheel_files
                        if ".data/data/share/video-transcribe/" in name}
        assert requirements == {"requirements-postprocess.txt"}
    unpacked = tmp_path / "unzipped-anywhere"
    with zipfile.ZipFile(output) as package:
        package.extractall(unpacked)
    check = _run([sys.executable, str(unpacked / "server.py"), "--check"], cwd=tmp_path)
    assert check.returncode == 0, check.stderr
    report = json.loads(check.stdout)
    assert Path(report["package_source"]).parent.name == "artifacts"
    assert report["configured"] is True
    assert report["ready"] is False
    assert report["runtime_ready"] is False
    assert report["runtime_installed"] is False
    assert report["archive_mode"] == "contextual"
    assert report["archive_setup_required"] is True
    assert report["archive_configured"] is None


def test_wheel_installs_and_cli_help_runs_outside_checkout(tmp_path: Path) -> None:
    assert (ROOT / "video_transcribe" / "cli.py").is_file(), "The CLI slice must be available for package acceptance."
    wheel = _pip_wheel(tmp_path)
    environment = tmp_path / "venv"
    venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    executable = environment / ("Scripts/video-transcribe.exe" if os.name == "nt" else "bin/video-transcribe")
    clean_environment = _environment_without_python_overrides()
    installed = _run([str(python), "-m", "pip", "install", "--no-deps", str(wheel)],
                      cwd=tmp_path, env=clean_environment)
    assert installed.returncode == 0, installed.stderr
    installed_requirements = environment / "share" / "video-transcribe"
    assert (installed_requirements / "requirements-postprocess.txt").is_file()
    invocation = _run([str(executable), "--help"], cwd=tmp_path, env=clean_environment)
    assert invocation.returncode == 0, invocation.stderr
    assert "usage:" in invocation.stdout.lower()


def test_launcher_check_is_read_only_and_separates_runtime_from_archive_context(tmp_path: Path) -> None:
    archive = tmp_path / "archive-not-created"
    models_config = tmp_path / "models.json"
    legacy_models_config = tmp_path / "legacy-models.json"
    models_config.write_text('{"profiles": {}}\n', encoding="utf-8")
    legacy_models_config.write_text('{"profiles": {"legacy": true}}\n', encoding="utf-8")
    environment = os.environ.copy()
    environment["VT_ARCHIVE_ROOT"] = str(archive)
    environment["VT_CONFIG_FILE"] = str(models_config)
    environment["VT_MODELS_CONFIG"] = str(legacy_models_config)
    environment["LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"] = str(tmp_path / "isolated-plugin-data")
    result = _run([sys.executable, str(PLUGIN / "server.py"), "--check"], cwd=tmp_path, env=environment)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["configured"] is True
    assert report["ready"] is False
    assert report["runtime_ready"] is False
    assert report["runtime_installed"] is False
    assert report["archive_mode"] == "contextual"
    assert report["archive_setup_required"] is True
    assert report["archive_configured"] is None
    assert report["legacy_archive_root"] == str(archive)
    assert report["models_config"] == str(models_config)
    assert not archive.exists()

    result = _run([sys.executable, str(PLUGIN / "server.py"), "--check"], cwd=tmp_path, env=environment)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["models_config"] == str(models_config)

    environment.pop("VT_CONFIG_FILE")
    result = _run([sys.executable, str(PLUGIN / "server.py"), "--check"], cwd=tmp_path, env=environment)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["models_config"] == str(legacy_models_config)

    startup = _run([sys.executable, str(PLUGIN / "server.py")], cwd=tmp_path, env=environment, timeout=10)
    assert startup.returncode == 1
    assert "server.py\" --install" in startup.stderr


def test_launcher_check_emits_utf8_for_unicode_legacy_archive_candidate(tmp_path: Path) -> None:
    environment = os.environ.copy()
    for key in list(environment):
        if key.startswith("VT_"):
            environment.pop(key)
    archive = tmp_path / "архив-🎬"
    environment["VT_ARCHIVE_ROOT"] = str(archive)
    environment["LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"] = str(tmp_path / "данные")
    result = subprocess.run([sys.executable, str(PLUGIN / "server.py"), "--check"], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, encoding="utf-8", errors="strict")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["legacy_archive_root"] == str(archive)


def test_plugin_runtime_uses_selected_interpreter_and_shared_runtime_key(tmp_path: Path, monkeypatch, capsys) -> None:
    server = _plugin_server_module()
    monkeypatch.setattr(server, "_python_version", lambda path: (3, 13, 6))
    first_key = server._runtime_key("wheel-abc", "C:/Python313/python.exe")
    second_key = server._runtime_key("wheel-abc", "D:/Python313/python.exe")
    assert first_key.startswith("runtime-") and len(first_key) == len("runtime-") + 32
    assert second_key.startswith("runtime-") and len(second_key) == len(first_key)
    assert first_key != second_key
    monkeypatch.setattr(server, "_python_version", lambda path: (3, 12, 9))
    assert server._runtime_key("wheel-abc", "C:/Python313/python.exe") != first_key
    monkeypatch.setattr(server, "_python_version", lambda path: (3, 13, 6))

    commands = []
    def fake_run(args, **kwargs):
        commands.append(list(args))
        if args[1:3] == ["-m", "venv"]:
            target = Path(args[3])
            python = server._venv_python(target)
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"mock selected-interpreter venv")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(server.subprocess, "run", fake_run)
    installed_python = server._install_runtime(tmp_path / "data", tmp_path / "bundle.whl", None,
                                               first_key, "C:/Python313/python.exe")
    assert commands[0] == ["C:/Python313/python.exe", "-m", "venv", str(installed_python.parent.parent)]
    assert server._read_marker(installed_python.parent.parent, first_key)
    marker = json.loads((installed_python.parent.parent / ".video-transcribe-bootstrap.json").read_text(encoding="utf-8"))
    assert marker["python"] == "C:/Python313/python.exe" and marker["python_version"] == "3.13.6"

    observed_keys = []
    monkeypatch.setattr(server, "_interpreter", lambda: "C:/Python313/python.exe")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-abc"))
    monkeypatch.setattr(server, "_runtime_key", lambda source_key, python: first_key)
    monkeypatch.setattr(server, "_data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(server, "_check_config", lambda: [])
    monkeypatch.setattr(server, "_read_marker", lambda path, key: observed_keys.append((path.name, key)) or False)
    report = server.check()
    assert report["runtime_key"] == first_key
    assert server.main([]) == 1
    capsys.readouterr()
    assert observed_keys == [(first_key, first_key), (first_key, first_key)]


def test_plugin_config_persists_overrides_and_can_be_reset(tmp_path: Path, monkeypatch, capsys) -> None:
    server = _plugin_server_module()
    data_root = tmp_path / "plugin-data"
    config_a = tmp_path / "config-a.json"
    config_b = tmp_path / "config-b.json"
    config_a.write_text(json.dumps({"root": str(tmp_path / "archive-a")}), encoding="utf-8")
    config_b.write_text(json.dumps({"root": str(tmp_path / "archive-b")}), encoding="utf-8")
    monkeypatch.delenv("VT_CONFIG_FILE", raising=False)
    monkeypatch.delenv("VT_MODELS_CONFIG", raising=False)
    monkeypatch.delenv("VT_PLUGIN_PYTHON", raising=False)
    monkeypatch.setattr(server, "_data_root", lambda: data_root)
    monkeypatch.setattr(server, "_interpreter", lambda: "C:/Python313/python.exe")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-abc"))
    monkeypatch.setattr(server, "_runtime_key", lambda source_key, python: "runtime-test")
    monkeypatch.setattr(server, "_install_runtime", lambda *_args: data_root / "environment" / "python.exe")

    assert server.main(["--install", "--config", str(config_a)]) == 0
    capsys.readouterr()
    connection_path = data_root / "connection.json"
    connection = json.loads(connection_path.read_text(encoding="utf-8"))
    assert connection["config_file"] == str(config_a.resolve())
    assert connection["python"] == "C:/Python313/python.exe"

    saved = server.check()
    assert saved["models_config"] == str(config_a.resolve())
    monkeypatch.setenv("VT_CONFIG_FILE", str(config_b))
    overridden = server.check()
    assert overridden["models_config"] == str(config_b.resolve())
    monkeypatch.delenv("VT_CONFIG_FILE")

    assert server.main(["--install", "--clear-config"]) == 0
    capsys.readouterr()
    reset = json.loads(connection_path.read_text(encoding="utf-8"))
    assert reset["python"] == "C:/Python313/python.exe"
    assert "config_file" not in reset
    assert server._effective_config_file() is None


def test_prepare_update_installs_runtime_without_writing_connection(tmp_path: Path, monkeypatch, capsys) -> None:
    server = _plugin_server_module()
    data_root = tmp_path / "plugin-data"
    monkeypatch.setattr(server, "_data_root", lambda: data_root)
    monkeypatch.setattr(server, "_interpreter", lambda: "C:/Python313/python.exe")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "release.whl", None, "wheel-new"))
    monkeypatch.setattr(server, "_runtime_key", lambda *_args: "runtime-new")
    installed = []
    monkeypatch.setattr(server, "_install_runtime", lambda *args: installed.append(args) or tmp_path / "runtime/python.exe")
    monkeypatch.setattr(server.subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0))
    assert server.main(["--prepare-update"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["ready"] is True
    assert installed and installed[0][3] == "runtime-new"
    assert not (data_root / "connection.json").exists()


def test_check_is_read_only_and_separates_bootstrap_from_media_preparation(tmp_path: Path, monkeypatch) -> None:
    server = _plugin_server_module()
    data_root = tmp_path / "unused-data-root"
    monkeypatch.setattr(server, "_data_root", lambda: data_root)
    monkeypatch.setattr(server, "_interpreter", lambda: "python")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-test"))
    monkeypatch.setattr(server, "_runtime_key", lambda *_args: "runtime-test")
    monkeypatch.setattr(server, "_read_marker", lambda *_args: True)
    monkeypatch.setattr(server, "_check_config", lambda: [])
    monkeypatch.setattr(server, "_media_tools", lambda: {
        "ffmpeg": {"path": None, "version": None, "available": False, "required_encoders": {}},
        "ffprobe": {"path": None, "version": None, "available": False},
    })

    report = server.check()

    assert report["ready"] is True  # Existing bootstrap meaning stays stable.
    assert report["runtime_ready"] is True
    assert report["preparation_ready"] is False
    assert report["media_tools"]["ffmpeg"]["available"] is False
    assert not data_root.exists()


def test_media_tools_prefers_working_path_over_stale_config_and_persists_valid_tools(
        tmp_path: Path, monkeypatch, capsys) -> None:
    server = _plugin_server_module()
    data_root = tmp_path / "plugin-data"
    ffmpeg = tmp_path / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    ffprobe = tmp_path / "bin" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    ffmpeg.parent.mkdir()
    ffmpeg.write_bytes(b"stub")
    ffprobe.write_bytes(b"stub")
    monkeypatch.setattr(server, "_data_root", lambda: data_root)
    monkeypatch.setattr(server, "_read_connection", lambda: {
        "ffmpeg_path": str(tmp_path / "stale-ffmpeg"), "ffprobe_path": str(ffprobe), "other": "kept",
    })
    monkeypatch.setenv("FFMPEG", str(tmp_path / "stale-ffmpeg"))
    monkeypatch.delenv("FFPROBE", raising=False)
    monkeypatch.setattr(server.shutil, "which", lambda name, path=None: str(ffmpeg if name == "ffmpeg" else ffprobe))

    def fake_run(args, **kwargs):
        if args[-1] == "-encoders":
            return subprocess.CompletedProcess(args, 0, stdout=" V..... libx264\n A..... libopus\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout=f"{Path(args[0]).name} version 7.0", stderr="")

    monkeypatch.setattr(server.subprocess, "run", fake_run)
    tools = server._media_tools()
    assert tools["ffmpeg"]["path"] == str(ffmpeg.resolve())
    assert tools["ffprobe"]["path"] == str(ffprobe.resolve())
    assert tools["ffmpeg"]["required_encoders"] == {"libx264": True, "libopus": True}

    monkeypatch.setattr(server, "_interpreter", lambda: "C:/Python313/python.exe")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-test"))
    monkeypatch.setattr(server, "_runtime_key", lambda *_args: "runtime-test")
    monkeypatch.setattr(server, "_install_runtime", lambda *_args: tmp_path / "runtime/python.exe")
    assert server.main(["--install"]) == 0
    capsys.readouterr()
    connection = json.loads((data_root / "connection.json").read_text(encoding="utf-8"))
    assert connection["ffmpeg_path"] == str(ffmpeg.resolve())
    assert connection["ffprobe_path"] == str(ffprobe.resolve())
    assert connection["other"] == "kept"


def test_mcp_restores_saved_tool_path_when_process_path_lacks_tool(tmp_path: Path, monkeypatch) -> None:
    server = _plugin_server_module()
    saved_tool = tmp_path / "ffmpeg bin" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    saved_tool.parent.mkdir()
    saved_tool.write_bytes(b"stub")
    working_path_tool = tmp_path / "path-bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    working_path_tool.parent.mkdir()
    working_path_tool.write_bytes(b"stub")
    monkeypatch.setattr(server, "_read_connection", lambda: {"ffprobe_path": str(saved_tool)})
    monkeypatch.setenv("FFMPEG", str(tmp_path / "stale-ffmpeg"))
    monkeypatch.setenv("FFPROBE", str(tmp_path / "stale-ffprobe"))
    monkeypatch.setenv("PATH", "system-path")
    monkeypatch.setattr(server.shutil, "which", lambda name, path=None:
                        str(working_path_tool) if name == "ffmpeg" else None)
    def fake_run(args, **kwargs):
        output = (" V..... libx264\n A..... libopus\n" if args[-1] == "-encoders"
                  else "ffmpeg version 7.0")
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")

    monkeypatch.setattr(server.subprocess, "run", fake_run)
    captured = []

    class Process:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def send_signal(self, _signal):
            pass

        def terminate(self):
            pass

    monkeypatch.setattr(server.subprocess, "Popen", lambda args, *, cwd, env:
                        captured.append(dict(env)) or Process())
    assert server._run_mcp(Path(sys.executable)) == 0
    environment = captured[0]
    assert environment["FFMPEG"] == str(working_path_tool.resolve())
    assert environment["FFPROBE"] == str(saved_tool.resolve())
    assert environment["PATH"].startswith(os.pathsep.join(
        [str(working_path_tool.parent.resolve()), str(saved_tool.parent.resolve())]) + os.pathsep)
    assert os.environ["PATH"] == "system-path"  # Parent PATH was never rewritten.


def test_check_and_mcp_choose_the_same_persisted_tools_over_broken_path(tmp_path: Path, monkeypatch) -> None:
    server = _plugin_server_module()
    persisted_ffmpeg = tmp_path / "saved tools" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    persisted_ffprobe = tmp_path / "saved tools" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    explicit_ffprobe = tmp_path / "explicit tools" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    path_ffmpeg = tmp_path / "old path" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    path_ffprobe = tmp_path / "old path" / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    persisted_ffmpeg.parent.mkdir()
    explicit_ffprobe.parent.mkdir()
    path_ffmpeg.parent.mkdir()
    for executable in (persisted_ffmpeg, persisted_ffprobe, explicit_ffprobe, path_ffmpeg, path_ffprobe):
        executable.write_bytes(b"stub")
    monkeypatch.delenv("FFMPEG", raising=False)
    monkeypatch.setenv("FFPROBE", str(explicit_ffprobe))
    monkeypatch.setenv("PATH", "old-system-path")
    monkeypatch.setattr(server, "_read_connection", lambda: {
        "ffmpeg_path": str(persisted_ffmpeg), "ffprobe_path": str(persisted_ffprobe),
    })
    monkeypatch.setattr(server.shutil, "which", lambda name, path=None:
                        str(path_ffmpeg if name == "ffmpeg" else path_ffprobe))

    def fake_run(args, **kwargs):
        if args[0] == str(path_ffmpeg.resolve()) and args[-1] == "-encoders":
            return subprocess.CompletedProcess(args, 0, stdout=" A..... libopus\n", stderr="")
        if args[-1] == "-encoders":
            return subprocess.CompletedProcess(args, 0, stdout=" V..... libx264\n A..... libopus\n", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout=f"{Path(args[0]).name} version 7.0", stderr="")

    monkeypatch.setattr(server.subprocess, "run", fake_run)
    monkeypatch.setattr(server, "_data_root", lambda: tmp_path / "unused-data")
    monkeypatch.setattr(server, "_interpreter", lambda: "python")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-test"))
    monkeypatch.setattr(server, "_runtime_key", lambda *_args: "runtime-test")
    monkeypatch.setattr(server, "_read_marker", lambda *_args: True)
    monkeypatch.setattr(server, "_check_config", lambda: [])

    report = server.check()
    assert report["media_tools"]["ffmpeg"]["path"] == str(persisted_ffmpeg.resolve())
    assert report["media_tools"]["ffprobe"]["path"] == str(explicit_ffprobe.resolve())
    assert report["preparation_ready"] is True
    captured = []

    class Process:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def send_signal(self, _signal):
            pass

        def terminate(self):
            pass

    monkeypatch.setattr(server.subprocess, "Popen", lambda args, *, cwd, env:
                        captured.append(dict(env)) or Process())
    assert server._run_mcp(Path(sys.executable)) == 0
    environment = captured[0]
    assert environment["FFMPEG"] == report["media_tools"]["ffmpeg"]["path"]
    assert environment["FFPROBE"] == report["media_tools"]["ffprobe"]["path"]
    assert environment["PATH"].startswith(str(persisted_ffmpeg.parent.resolve()) + os.pathsep)
    assert os.environ["PATH"] == "old-system-path"


def test_codec_limited_persisted_ffmpeg_falls_back_to_healthy_path_probe(tmp_path: Path, monkeypatch) -> None:
    server = _plugin_server_module()
    persisted_ffmpeg = tmp_path / "saved" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    path_ffmpeg = tmp_path / "path" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    persisted_ffmpeg.parent.mkdir()
    path_ffmpeg.parent.mkdir()
    persisted_ffmpeg.write_bytes(b"stub")
    path_ffmpeg.write_bytes(b"stub")
    monkeypatch.delenv("FFMPEG", raising=False)
    monkeypatch.delenv("FFPROBE", raising=False)
    monkeypatch.setattr(server, "_read_connection", lambda: {"ffmpeg_path": str(persisted_ffmpeg)})
    monkeypatch.setattr(server.shutil, "which", lambda name, path=None:
                        str(path_ffmpeg) if name == "ffmpeg" else None)

    def fake_run(args, **kwargs):
        if args[-1] == "-encoders":
            encoders = " A..... libopus\n" if args[0] == str(persisted_ffmpeg.resolve()) else (
                " V..... libx264\n A..... libopus\n")
            return subprocess.CompletedProcess(args, 0, stdout=encoders, stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="ffmpeg version 7.0", stderr="")

    monkeypatch.setattr(server.subprocess, "run", fake_run)

    limited = server._media_tool("ffmpeg", str(persisted_ffmpeg))
    assert limited["available"] is True
    assert limited["usable"] is False
    assert limited["required_encoders"] == {"libx264": False, "libopus": True}

    selected = server._media_tools()["ffmpeg"]
    assert selected["path"] == str(path_ffmpeg.resolve())
    assert selected["usable"] is True


def test_version_and_native_installers_are_packaged() -> None:
    import tomllib

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin = json.loads((PLUGIN / "plugin.json").read_text(encoding="utf-8"))
    assert metadata["project"]["version"] == plugin["version"] == "0.6.0"
    native_files = {"install.ps1", "install.sh"}
    assert native_files.issubset({path.name for path in PLUGIN.iterdir() if path.is_file()})
    # The plugin builder copies the complete plugin tree into its ZIP package.
    assert all((PLUGIN / name).is_file() for name in native_files)


def test_contextual_mcp_launch_clears_pinned_archive_and_passes_contextual_flag(tmp_path: Path, monkeypatch) -> None:
    server = _plugin_server_module()
    monkeypatch.setenv("VT_ARCHIVE_ROOT", str(tmp_path / "legacy-archive"))
    monkeypatch.setenv("VT_PLUGIN_DATA_ROOT", str(tmp_path / "isolated-plugin-data"))
    calls = []
    chdir_calls = []
    monkeypatch.setattr(server.os, "chdir", chdir_calls.append)

    class Process:
        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def send_signal(self, _signal):
            pass

        def terminate(self):
            pass

    def fake_popen(args, *, cwd, env):
        calls.append((list(args), cwd, dict(env)))
        return Process()

    monkeypatch.setattr(server, "_media_tools", lambda: {
        name: {"path": None, "version": None, "available": False, "usable": False,
               "error": f"{name} is unavailable in this test."}
        for name in ("ffmpeg", "ffprobe")
    })
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    assert server._run_mcp(Path(sys.executable)) == 0
    args, cwd, environment = calls[0]
    assert args[1:4] == ["-I", "-m", "video_transcribe.mcp"]
    assert "--contextual" in args[4:]
    assert "VT_ARCHIVE_ROOT" not in environment
    assert cwd == tmp_path / "isolated-plugin-data"
    assert cwd != server.PLUGIN_ROOT
    assert cwd.is_dir()
    assert server._data_root() == tmp_path / "isolated-plugin-data"
    if os.name == "nt":
        assert chdir_calls == [cwd]
    else:
        assert chdir_calls == []


@pytest.mark.parametrize("config_payload", [None, "[]", "{invalid"])
def test_invalid_plugin_config_fails_before_runtime_or_settings_change(
        tmp_path: Path, monkeypatch, capsys, config_payload: str | None) -> None:
    server = _plugin_server_module()
    data_root = tmp_path / "plugin-data"
    config_file = tmp_path / "bad-config.json"
    if config_payload is not None:
        config_file.write_text(config_payload, encoding="utf-8")
    monkeypatch.delenv("VT_CONFIG_FILE", raising=False)
    monkeypatch.delenv("VT_MODELS_CONFIG", raising=False)
    monkeypatch.delenv("VT_PLUGIN_PYTHON", raising=False)
    monkeypatch.setattr(server, "_data_root", lambda: data_root)
    monkeypatch.setattr(server, "_interpreter", lambda: "C:/Python313/python.exe")
    monkeypatch.setattr(server, "_installation_source", lambda: (tmp_path / "bundle.whl", None, "wheel-abc"))
    monkeypatch.setattr(server, "_runtime_key", lambda source_key, python: "runtime-test")
    installs = []
    monkeypatch.setattr(server, "_install_runtime", lambda *_args: installs.append(True))

    assert server.main(["--install", "--config", str(config_file)]) == 1
    capsys.readouterr()
    assert installs == []
    assert not data_root.exists()


def test_extracted_plugin_bootstraps_sdk_and_serves_read_only_archive(tmp_path: Path) -> None:
    from video_transcribe.archive import RecordingArchive
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    bundle = tmp_path / "plugin.zip"
    result = _run([sys.executable, str(ROOT / "scripts" / "build_agent_plugin.py"), "--output", str(bundle)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    extracted = tmp_path / "extracted-plugin"
    with zipfile.ZipFile(bundle) as package:
        package.extractall(extracted)

    archive_root = tmp_path / "archive"
    config_a = tmp_path / "config-a.json"
    config_b = tmp_path / "config-b.json"
    archive_b = tmp_path / "archive-b"
    config_a.write_text(json.dumps({"root": str(archive_root)}), encoding="utf-8")
    config_b.write_text(json.dumps({"root": str(archive_b)}), encoding="utf-8")
    RecordingArchive(archive_b)
    source = tmp_path / "sample.wav"
    source.write_bytes(b"not decoded because this exercises a read-only archive call")
    archive = RecordingArchive(archive_root)
    manifest = archive.import_file(source, title="Bootstrap smoke archive")
    archive.write_transcript(manifest["recording_id"], [
        {"id": 1, "start": 0.0, "end": 1.0, "text": "Retained speech is readable without models.", "speaker": None},
    ])

    bootstrap_data = Path(tempfile.mkdtemp(prefix="vtp-"))
    environment = os.environ.copy()
    for key in list(environment):
        if key.startswith("VT_"):
            environment.pop(key)
    environment["VT_PLUGIN_PYTHON"] = sys.executable
    if os.name == "nt":
        environment["LOCALAPPDATA"] = str(bootstrap_data)
    else:
        environment["XDG_DATA_HOME"] = str(bootstrap_data)
    installation = _run([sys.executable, str(extracted / "server.py"), "--install", "--config", str(config_a)],
                         cwd=tmp_path, env=environment, timeout=180)
    assert installation.returncode == 0, installation.stderr
    installed = json.loads(installation.stdout)
    assert installed["ready"] is True
    mcp_environment = environment.copy()
    mcp_environment.pop("VT_PLUGIN_PYTHON", None)
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(extracted / "server.py")],
        env=mcp_environment,
        cwd=str(tmp_path),
    )

    async def exercise() -> None:
        async with stdio_client(params, errlog=sys.stderr) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), timeout=20)
                tools = await session.list_tools()
                names = {tool.name for tool in tools.tools}
                assert {"archive_setup_status", "configure_archive", "relocate_archive",
                        "inspect_media_files", "prepare_media_files", "read_prepared_transcript",
                        "prepare_recording", "delete_recording", "list_recordings", "read_transcript",
                        "search_recordings"}.issubset(names)
                prepare_tool = next(tool for tool in tools.tools if tool.name == "prepare_recording")
                assert {"path", "paths", "recording_id", "options", "archive_root"}.issubset(prepare_tool.inputSchema["properties"])
                delete_tool = next(tool for tool in tools.tools if tool.name == "delete_recording")
                assert {"recording_id", "confirmed", "replacement_recording_id", "archive_root"}.issubset(
                    delete_tool.inputSchema["properties"])
                context = {"kind": "explicit", "archive_root": str(archive_root)}
                before = await session.call_tool("archive_setup_status", {"context": context})
                assert json.loads(before.content[0].text)["status"] in {"needs_setup", "needs_selection"}
                configured = await session.call_tool("configure_archive", {
                    "context": context, "archive_root": str(archive_root), "action": "connect", "confirmed": True,
                })
                assert not configured.isError
                after = await session.call_tool("archive_setup_status", {"context": context})
                assert json.loads(after.content[0].text)["status"] == "ready"
                listing = await session.call_tool("list_recordings", {
                    "archive_root": str(archive_root), "limit": 20, "sort": "desc",
                })
                assert manifest["recording_id"] in listing.content[0].text
                transcript = await session.call_tool("read_transcript", {
                    "recording_id": manifest["recording_id"], "archive_root": str(archive_root),
                    "limit": 20,
                })
                assert "Retained speech is readable without models." in transcript.content[0].text
                status = await session.call_tool("archive_status", {"archive_root": str(archive_root)})
                assert json.loads(status.content[0].text)["root"] == str(archive_root)

    async def verify_environment_override() -> None:
        environment_b = mcp_environment.copy()
        environment_b["VT_CONFIG_FILE"] = str(config_b)
        override_params = StdioServerParameters(
            command=sys.executable,
            args=[str(extracted / "server.py")],
            env=environment_b,
            cwd=str(tmp_path),
        )
        async with stdio_client(override_params) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), timeout=20)
                context = {"kind": "explicit", "archive_root": str(archive_b)}
                before = await session.call_tool("archive_setup_status", {"context": context})
                assert json.loads(before.content[0].text)["status"] in {"needs_setup", "needs_selection"}
                await session.call_tool("configure_archive", {
                    "context": context, "archive_root": str(archive_b), "action": "connect", "confirmed": True,
                })
                status = await session.call_tool("archive_status", {"archive_root": str(archive_b)})
                assert json.loads(status.content[0].text)["root"] == str(archive_b)

    try:
        asyncio.run(asyncio.wait_for(exercise(), timeout=60))
        asyncio.run(asyncio.wait_for(verify_environment_override(), timeout=30))
        environments = bootstrap_data / "video-transcribe-agent" / "environments"
        markers = list(environments.glob("*/.video-transcribe-bootstrap.json"))
        assert len(markers) == 1
        runtime = markers[0].parent
        cli = runtime / ("Scripts/video-transcribe.exe" if os.name == "nt" else "bin/video-transcribe")
        invocation = _run([str(cli), "--help"], cwd=tmp_path)
        assert invocation.returncode == 0, invocation.stderr
        assert "usage:" in invocation.stdout.lower()
    finally:
        shutil.rmtree(bootstrap_data, ignore_errors=True)
