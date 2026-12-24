#!/usr/bin/env python3
"""Assemble reproducible VideArch release archives from a built plugin ZIP and wheel."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
import email
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / ".agents" / "plugins" / "videarch"


def read_version(root: Path = ROOT) -> str:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = project["version"]
    manifest = json.loads((root / ".agents/plugins/videarch/plugin.json").read_text(encoding="utf-8"))
    if manifest.get("version") != version:
        raise ValueError(f"Version mismatch: pyproject.toml={version}, plugin.json={manifest.get('version')}")
    return version


def assemble_release(output_dir: Path, version: str, plugin_zip: Path, wheel: Path,
                     plugin_dir: Path = PLUGIN_DIR) -> list[Path]:
    manifest = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    if manifest.get("version") != version:
        raise ValueError(f"Version mismatch: requested={version}, plugin.json={manifest.get('version')}")
    if not plugin_zip.is_file() or not wheel.is_file():
        raise FileNotFoundError("Plugin ZIP and project wheel must both exist")
    expected_wheel = f"video_transcribe_agent-{version}-py3-none-any.whl"
    if wheel.name != expected_wheel:
        raise ValueError(f"Wheel filename/version mismatch: expected {expected_wheel}, got {wheel.name}")
    with zipfile.ZipFile(wheel) as archive:
        metadata_paths = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1:
            raise ValueError("Wheel must contain exactly one dist-info/METADATA")
        metadata = email.message_from_bytes(archive.read(metadata_paths[0]))
        if metadata.get("Version") != version or metadata.get("Name", "").lower().replace("_", "-") != "video-transcribe-agent":
            raise ValueError("Wheel metadata does not match the release version/distribution")
    allowed = {"plugin.json", "mcp.json", "server.py", "install.ps1", "install.sh",
               "references/archive-setup.md", "skills/add-recording/SKILL.md",
               "skills/search-meetings/SKILL.md", "skills/setup-archive/SKILL.md", "skills/update-plugin/SKILL.md"}
    optional_native = {"artifacts/frame_selector-x86_64.dll", "artifacts/frame_selector-x86_64.so"}
    with zipfile.ZipFile(plugin_zip) as package:
        names = package.namelist()
        entries = set(names)
        if len(names) != len(entries):
            raise ValueError("Plugin ZIP contains duplicate entries")
        wheel_path = f"artifacts/{expected_wheel}"
        wheel_entries = [name for name in names if name.endswith(".whl")]
        if allowed - entries or wheel_entries != [wheel_path]:
            raise ValueError("Plugin ZIP has an invalid root layout or wheel count")
        if any(name not in allowed and name != wheel_path and name not in optional_native for name in entries):
            raise ValueError("Plugin ZIP contains files outside the release allowlist")
        bundled = package.read(wheel_path)
        if bundled != wheel.read_bytes():
            raise ValueError("Plugin ZIP wheel does not match the standalone wheel")
        plugin_manifest = json.loads(package.read("plugin.json"))
        if plugin_manifest.get("version") != version:
            raise ValueError("Plugin ZIP version does not match the release version")
    output_dir.mkdir(parents=True, exist_ok=True)
    standalone = output_dir / f"video_transcribe_agent-{version}-py3-none-any.whl"
    shutil.copy2(wheel, standalone)
    plugin_target = output_dir / f"videarch-plugin-{version}.zip"
    shutil.copy2(plugin_zip, plugin_target)
    market_target = output_dir / f"videarch-marketplace-{version}.zip"
    install = """# Install VideArch

Extract this archive. From the extracted root, install native requirements:

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .agents\\plugins\\videarch\\install.ps1
```

Linux (Bash):

```sh
bash ./.agents/plugins/videarch/install.sh
```

Restart Codex after installing operating system dependencies. Then run:

```sh
codex plugin marketplace add .
codex plugin add videarch@videarch
```
"""
    with tempfile.TemporaryDirectory(prefix="videarch-marketplace-") as temp:
        stage = Path(temp)
        plugin_target_dir = stage / ".agents/plugins/videarch"
        plugin_target_dir.mkdir(parents=True)
        with zipfile.ZipFile(plugin_zip) as package:
            for name in sorted(package.namelist()):
                target = plugin_target_dir / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(package.read(name))
        shutil.copy2(ROOT / ".agents/plugins/marketplace.json", stage / ".agents/plugins/marketplace.json")
        (stage / "INSTALL.md").write_text(install, encoding="utf-8", newline="\n")
        with zipfile.ZipFile(market_target, "w", zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage).as_posix())
    artifacts = sorted([plugin_target, standalone, market_target], key=lambda p: p.name)
    sums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in artifacts)
    (output_dir / "SHA256SUMS").write_text(sums, encoding="ascii", newline="\n")
    return [plugin_target, market_target, standalone, output_dir / "SHA256SUMS"]


def build(output_dir: Path) -> list[Path]:
    version = read_version()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="videarch-release-") as temp:
        tempdir = Path(temp)
        plugin_zip = tempdir / f"videarch-plugin-{version}.zip"
        subprocess.run([sys.executable, str(ROOT / "scripts/build_agent_plugin.py"), "--output", str(plugin_zip)], cwd=ROOT, check=True)
        wheels = list((PLUGIN_DIR / "artifacts").glob("video_transcribe_agent-*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one staged project wheel, found {len(wheels)}")
        return assemble_release(output_dir, version, plugin_zip, wheels[0])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist", help="Release output directory (default: dist)")
    args = parser.parse_args(argv)
    try:
        for path in build(args.output_dir):
            print(path)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Release build failed: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
