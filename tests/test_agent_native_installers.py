"""Offline tests for the native plugin prerequisite installers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / ".agents" / "plugins" / "videarch"
PS_INSTALLER = PLUGIN / "install.ps1"
BASH_INSTALLER = PLUGIN / "install.sh"


def _powershell() -> str | None:
    return shutil.which("powershell.exe") or shutil.which("powershell") or shutil.which("pwsh")


def _bash() -> str | None:
    candidates = [
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        shutil.which("bash.exe"),
        shutil.which("bash"),
    ]
    return next((str(candidate) for candidate in candidates if candidate and Path(candidate).is_file()), None)


def _run(command: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, encoding="utf-8", errors="replace", capture_output=True, env=env, timeout=30, check=False)


def test_installer_scripts_are_present_and_ascii() -> None:
    assert PS_INSTALLER.is_file()
    assert BASH_INSTALLER.is_file()
    assert PS_INSTALLER.read_bytes().isascii()
    assert BASH_INSTALLER.read_bytes().isascii()


@pytest.mark.skipif(_powershell() is None, reason="Windows PowerShell is not installed")
@pytest.mark.parametrize("ffprobe_ok, expected_exit", [(True, 0), (False, 1)])
def test_powershell_check_is_json_and_never_installs(tmp_path: Path, ffprobe_ok: bool, expected_exit: int) -> None:
    shell = _powershell()
    assert shell
    python_path = str(tmp_path / "Пример путь" / "python.exe")
    ffmpeg_path = str(tmp_path / "медиа" / "ffmpeg.exe")
    ffprobe_path = str(tmp_path / "медиа" / "ffprobe.exe")
    wrapper = tmp_path / "check.ps1"
    wrapper.write_text(
        "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding\n"
        "$ErrorActionPreference = 'Stop'\n"
        f". '{PS_INSTALLER.as_posix()}'\n"
        "function Find-NativePython { [pscustomobject]@{ Executable = '"
        + python_path
        + "'; Prefix = @(); Version = '3.13.1' } }\n"
        "function Get-ExecutablePath([string]$Name) { if ($Name -eq 'python') { return '"
        + python_path
        + "' }; return $null }\n"
        "function Test-NativeFfmpeg([string]$Name) { if ($Name -eq 'ffmpeg') { return '"
        + ffmpeg_path
        + "' }; if ('"
        + str(ffprobe_ok).lower()
        + "' -eq 'true') { return '"
        + ffprobe_path
        + "' }; return $null }\n"
        "function Test-NativeCodec([string]$Executable, [string]$Codec) { return $true }\n"
        "$status = Invoke-NativeInstaller -CheckOnly\nexit $status\n",
        encoding="utf-8-sig",
    )
    result = _run([shell, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)])
    assert result.returncode == expected_exit, result.stderr
    report = json.loads(result.stdout.strip())
    assert report["ok"] is ffprobe_ok
    assert report["platform"] == "windows"
    assert report["python"] == "3.13.1"
    assert report["ffmpeg"] is True
    assert report["ffprobe"] is ffprobe_ok
    assert report["libx264"] is True and report["libopus"] is True
    assert ("ffmpeg" in report["missing"]) is (not ffprobe_ok)


@pytest.mark.skipif(_powershell() is None, reason="Windows PowerShell is not installed")
def test_powershell_file_entrypoint_returns_its_check_status() -> None:
    shell = _powershell()
    assert shell
    result = _run([shell, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS_INSTALLER), "-Check"])
    assert result.returncode in (0, 1)
    report = json.loads(result.stdout.strip())
    assert report["ok"] is (result.returncode == 0)
    assert report["platform"] == "windows"
    assert isinstance(report["missing"], list)
    assert report["python"] is not None
    assert "python" not in report["missing"]


@pytest.mark.skipif(_powershell() is None, reason="Windows PowerShell is not installed")
def test_powershell_python_probe_preserves_unicode_paths(tmp_path: Path) -> None:
    shell = _powershell()
    assert shell
    wrapper = tmp_path / "probe.ps1"
    wrapper.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{PS_INSTALLER.as_posix()}'\n"
        "function Invoke-InstallerCommand([string]$Executable, [string[]]$Arguments) { "
        "return [pscustomobject]@{ ExitCode = 0; Output = '{\"version\":\"3.13.2\",\"executable\":\"C:\\\\Users\\\\\u041f\\u0443\\u0442\\u044c \\\\python.exe\"}' } }\n"
        "$candidate = Test-PythonCandidate 'py.exe' @('-3.13')\n"
        "[Console]::Out.WriteLine($candidate.Executable)\n"
        "[Console]::Out.WriteLine($candidate.Version)\n",
        encoding="utf-8-sig",
    )
    result = _run([shell, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)])
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [r"C:\Users\Путь \python.exe", "3.13.2"]


@pytest.mark.skipif(_powershell() is None, reason="Windows PowerShell is not installed")
def test_powershell_python_probe_runs_with_python_5_native_argument_rules(tmp_path: Path) -> None:
    shell = _powershell()
    assert shell
    wrapper = tmp_path / "real-probe.ps1"
    wrapper.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{PS_INSTALLER.as_posix()}'\n"
        "$candidate = Test-PythonCandidate $env:VT_TEST_PYTHON\n"
        "if (-not $candidate) { exit 2 }\n"
        "[Console]::Out.WriteLine($candidate.Version)\n"
        "[Console]::Out.WriteLine([string]($candidate.Executable -eq $env:VT_TEST_PYTHON))\n",
        encoding="utf-8-sig",
    )
    env = os.environ.copy()
    env["VT_TEST_PYTHON"] = sys.executable
    result = _run([shell, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)], env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [".".join(map(str, sys.version_info[:3])), "True"]


@pytest.mark.skipif(_powershell() is None, reason="Windows PowerShell is not installed")
@pytest.mark.parametrize(
    "scenario, expected_exit, expected_install, expected_python, expected_ffmpeg",
    [
        ("missing-python", 0, "Python.Python.3.13", "3.13.2", "C:\\tools\\ffmpeg.exe"),
        ("missing-command", 0, "Python.Python.3.13", "3.13.2", "C:\\tools\\ffmpeg.exe"),
        ("missing-ffprobe", 0, "Gyan.FFmpeg", "3.12.8", "C:\\tools\\ffmpeg.exe"),
        ("healthy-312", 0, "none", "3.12.8", "C:\\tools\\ffmpeg.exe"),
        ("bad-codecs", 0, "Gyan.FFmpeg", "3.12.8", "C:\\WinGet\\Gyan\\bin\\ffmpeg.exe"),
        ("package-failure", 1, "Python.Python.3.13", "", ""),
    ],
)
def test_powershell_install_flow_uses_mocked_package_manager(
    tmp_path: Path,
    scenario: str,
    expected_exit: int,
    expected_install: str,
    expected_python: str,
    expected_ffmpeg: str,
) -> None:
    shell = _powershell()
    assert shell
    wrapper = tmp_path / "install-mock.ps1"
    wrapper.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{PS_INSTALLER.as_posix()}'\n"
        f"$script:scenario = '{scenario}'\n"
        "$script:packages = @()\n"
        "$script:bootstrapped = $false\n"
        "function Find-NativePython {\n"
        "  if ($script:scenario -in @('missing-python', 'package-failure') -and 'Python.Python.3.13' -notin $script:packages) { return $null }\n"
        "  if ($script:scenario -eq 'missing-command' -and 'Python.Python.3.13' -notin $script:packages) { return [pscustomobject]@{ Executable = 'C:\\Python312\\python.exe'; Prefix = @(); Version = '3.12.8' } }\n"
        "  $version = if ($script:scenario -in @('missing-python', 'missing-command')) { '3.13.2' } else { '3.12.8' }\n"
        "  return [pscustomobject]@{ Executable = 'C:\\Python\\python.exe'; Prefix = @(); Version = $version }\n"
        "}\n"
        "function Get-ExecutablePath([string]$Name) { if ($Name -eq 'python') { if ($script:scenario -in @('missing-python', 'package-failure', 'missing-command') -and 'Python.Python.3.13' -notin $script:packages) { return $null }; return 'C:\\Python\\python.exe' }; if ($Name -eq 'winget') { return 'winget.exe' }; return $null }\n"
        "function Test-NativeFfmpeg([string]$Name) {\n"
        "  if ($Name -eq 'ffmpeg') { return 'C:\\tools\\ffmpeg.exe' }\n"
        "  if ($script:scenario -eq 'missing-ffprobe' -and 'Gyan.FFmpeg' -notin $script:packages) { return $null }\n"
        "  return 'C:\\tools\\ffprobe.exe'\n"
        "}\n"
        "function Test-NativeCodec([string]$Executable, [string]$Codec) { if ($script:scenario -eq 'bad-codecs' -and $Executable -eq 'C:\\tools\\ffmpeg.exe') { return $false }; return $true }\n"
        "function Find-WingetFfmpeg { return 'C:\\WinGet\\Gyan\\bin\\ffmpeg.exe' }\n"
        "function Refresh-InstallerPath {}\n"
        "function Invoke-WingetInstall([string]$Winget, [string]$PackageId) {\n"
        "  $script:packages += $PackageId\n"
        "  if ($script:scenario -eq 'package-failure') { return [pscustomobject]@{ ExitCode = 1603; Output = 'simulated refusal' } }\n"
        "  return [pscustomobject]@{ ExitCode = 0; Output = '' }\n"
        "}\n"
        "function Invoke-NativeBootstrap([string]$Executable, [string[]]$Arguments) { $script:bootstrapped = $true; return [pscustomobject]@{ ExitCode = 0; Output = @('bootstrap-ok') } }\n"
        "try { $code = Invoke-NativeInstaller; [Console]::Error.WriteLine('BOOTSTRAPPED=' + $script:bootstrapped); exit $code } catch { [Console]::Error.WriteLine($_.Exception.Message); [Console]::Error.WriteLine('BOOTSTRAPPED=' + $script:bootstrapped); exit 1 }\n",
        encoding="utf-8-sig",
    )
    result = _run([shell, "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)])
    assert result.returncode == expected_exit, result.stderr
    assert ("BOOTSTRAPPED=True" in result.stderr) is (expected_exit == 0)
    if expected_exit:
        assert "BOOTSTRAPPED=False" in result.stderr
        assert "winget could not install Python" in result.stderr
        return
    report = json.loads(result.stdout.splitlines()[-1])
    expected_packages = [] if expected_install == "none" else [expected_install]
    expected_installed = ["python" if p == "Python.Python.3.13" else "ffmpeg" for p in expected_packages]
    assert report["installed"] == expected_installed
    assert report["reused"] == [name for name in ("python", "ffmpeg") if name not in expected_installed]
    if scenario == "missing-ffprobe":
        assert "ffprobe" not in report["reused"]
    assert report["python"] == expected_python
    assert report["ffmpeg"] == expected_ffmpeg
    assert expected_python == "3.12.8" or expected_install == "Python.Python.3.13"
    assert expected_install == "none" or expected_install in result.stderr + result.stdout or report["installed"]


def _fake_executable(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(_bash() is None, reason="Bash is not installed")
def test_bash_check_accepts_unicode_paths_and_does_not_write(tmp_path: Path) -> None:
    shell = _bash()
    assert shell
    bindir = tmp_path / "путь с пробелами"
    bindir.mkdir()
    sentinel = tmp_path / "installer-was-run"
    _fake_executable(
        bindir / "python",
        'if [ "$1" = "-B" ] && [ "$2" = "-c" ]; then echo "3.13.2"; else touch "' + str(sentinel) + '"; fi; exit 0',
    )
    _fake_executable(bindir / "ffmpeg", 'if [ "$1" = "-version" ]; then exit 0; fi; printf " V..... libx264\n V..... libopus\n"; exit 0')
    _fake_executable(bindir / "ffprobe", 'test "$1" = "-version"')
    env = os.environ.copy()
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    result = _run([shell, "--noprofile", "--norc", str(BASH_INSTALLER), "--check"], env=env)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] is True
    assert report["python"] == "3.13.2"
    assert report["ffmpeg"] and report["ffprobe"] and report["libx264"] and report["libopus"]
    assert report["missing"] == []
    assert not sentinel.exists()


def _linux_test_env(
    tmp_path: Path,
    *,
    initially_installed: tuple[str, ...] = (),
    package_manager_fails: bool = False,
) -> tuple[str, dict[str, str], Path]:
    shell = _bash()
    assert shell
    bindir = tmp_path / "fake bin"
    bindir.mkdir()
    states = {name: tmp_path / f"{name}-state" for name in ("python", "ffmpeg", "ffprobe", "encoders")}
    for name in initially_installed:
        states[name].touch()
    bootstrap_log = tmp_path / "bootstrap log"
    _fake_executable(
        bindir / "python",
        'if [ "$1" = "-B" ] && [ "$2" = "-c" ]; then test -f "'
        + str(states["python"])
        + '" || exit 1; echo "3.13.2"; exit 0; fi\nprintf "%s\\n" "$*|$VT_PLUGIN_PYTHON|$FFMPEG|$FFPROBE" > "'
        + str(bootstrap_log)
        + '"; exit 0',
    )
    _fake_executable(bindir / "python3", 'exec "' + str(bindir / "python") + '" "$@"')
    for name in ("ffmpeg", "ffprobe"):
        _fake_executable(
            bindir / name,
            'test -f "'
            + str(states[name])
            + '" || exit 1\nif [ "$1" = "-version" ]; then exit 0; fi\nprintf " V..... libx264\\n V..... libopus\\n"; exit 0',
        )
    # FFmpeg checks its executable and encoder listing as separate commands.
    _fake_executable(
        bindir / "ffmpeg",
        'test -f "'
        + str(states["ffmpeg"])
        + '" || exit 1\nif [ "$1" = "-version" ]; then exit 0; fi\ntest -f "'
        + str(states["encoders"])
        + '" || exit 1\nprintf " V..... libx264\\n V..... libopus\\n"; exit 0',
    )
    _fake_executable(
        bindir / "apt-get",
        'if [ "$1" = "update" ]; then exit 0; fi\n'
        + ("exit 8\n" if package_manager_fails else "")
        + 'for package in "$@"; do case "$package" in python3|python3-venv|python3-pip|python-is-python3) touch "'
        + str(states["python"])
        + '";; ffmpeg|ffmpeg-free) touch "'
        + str(states["ffmpeg"])
        + '" "'
        + str(states["ffprobe"])
        + '" "'
        + str(states["encoders"])
        + '";; esac; done; exit 0',
    )
    _fake_executable(
        bindir / "sudo",
        'printf "%s\\n" "$*" >> "$VT_TEST_SUDO_LOG"\nexec "$@"',
    )
    env = os.environ.copy()
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    env["VT_TEST_SUDO_LOG"] = str(tmp_path / "sudo calls")
    return shell, env, bootstrap_log


@pytest.mark.skipif(os.name != "posix" or not Path("/etc/os-release").is_file(), reason="Linux package manager simulation")
def test_bash_installs_missing_python_then_bootstraps(tmp_path: Path) -> None:
    shell, env, bootstrap_log = _linux_test_env(
        tmp_path, initially_installed=("ffmpeg", "ffprobe", "encoders")
    )
    os_release = Path("/etc/os-release").read_text(encoding="utf-8").lower()
    if not any(name in os_release for name in ("debian", "ubuntu", "linuxmint", "raspbian")):
        pytest.skip("Simulation uses the apt-get package-manager branch")
    result = _run([shell, "--noprofile", "--norc", str(BASH_INSTALLER)], env=env)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] is True
    assert report["installed"] == ["python"]
    assert report["reused"] == ["ffmpeg"]
    assert bootstrap_log.is_file()
    assert "--install" in bootstrap_log.read_text(encoding="utf-8")
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        assert "apt-get update" in Path(env["VT_TEST_SUDO_LOG"]).read_text(encoding="utf-8")


@pytest.mark.skipif(os.name != "posix" or not Path("/etc/os-release").is_file(), reason="Linux package manager simulation")
def test_bash_installs_ffmpeg_when_ffprobe_is_missing(tmp_path: Path) -> None:
    shell, env, bootstrap_log = _linux_test_env(tmp_path, initially_installed=("python", "ffmpeg", "encoders"))
    os_release = Path("/etc/os-release").read_text(encoding="utf-8").lower()
    if not any(name in os_release for name in ("debian", "ubuntu", "linuxmint", "raspbian")):
        pytest.skip("Simulation uses the apt-get package-manager branch")
    result = _run([shell, "--noprofile", "--norc", str(BASH_INSTALLER)], env=env)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["installed"] == ["ffmpeg"]
    assert report["reused"] == ["python"]
    assert bootstrap_log.is_file()
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        assert "apt-get install" in Path(env["VT_TEST_SUDO_LOG"]).read_text(encoding="utf-8")


@pytest.mark.skipif(os.name != "posix" or not Path("/etc/os-release").is_file(), reason="Linux package manager simulation")
def test_bash_package_manager_failure_never_bootstraps(tmp_path: Path) -> None:
    shell, env, bootstrap_log = _linux_test_env(tmp_path, package_manager_fails=True)
    os_release = Path("/etc/os-release").read_text(encoding="utf-8").lower()
    if not any(name in os_release for name in ("debian", "ubuntu", "linuxmint", "raspbian")):
        pytest.skip("Simulation uses the apt-get package-manager branch")
    result = _run([shell, "--noprofile", "--norc", str(BASH_INSTALLER)], env=env)
    assert result.returncode != 0
    assert "could not install" in result.stderr
    assert not bootstrap_log.exists()
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        assert "apt-get install" in Path(env["VT_TEST_SUDO_LOG"]).read_text(encoding="utf-8")


@pytest.mark.skipif(os.name != "posix" or not Path("/etc/os-release").is_file(), reason="Linux package manager simulation")
def test_bash_missing_manager_reports_actionable_requirements(tmp_path: Path) -> None:
    shell = _bash()
    assert shell
    bindir = tmp_path / "no package manager"
    bindir.mkdir()
    _fake_executable(bindir / "python", 'echo "3.11.9"; exit 0')
    env = os.environ.copy()
    env["PATH"] = str(bindir)
    result = _run([shell, "--noprofile", "--norc", str(BASH_INSTALLER)], env=env)
    assert result.returncode != 0
    assert "Unsupported Linux distribution or missing package manager" in result.stderr
    assert "Python 3.12+ with venv/ensurepip" in result.stderr
