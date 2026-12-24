#!/usr/bin/env python3
"""Build a portable Codex plugin ZIP containing the project wheel."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
try:
    from .build_frame_selector import build as build_frame_selector
except ImportError:  # Running this file directly from the scripts directory.
    from build_frame_selector import build as build_frame_selector


REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SOURCE = REPO_ROOT / ".agents" / "plugins" / "videarch"
DEFAULT_OUTPUT = REPO_ROOT / ".runtime" / "agent-plugin" / "videarch-plugin.zip"
PLUGIN_FILES = (
    "plugin.json", "mcp.json", "server.py", "install.ps1", "install.sh",
    "references/archive-setup.md", "skills/add-recording/SKILL.md",
    "skills/search-meetings/SKILL.md", "skills/setup-archive/SKILL.md", "skills/update-plugin/SKILL.md",
)


def build(output: Path) -> Path:
    if not (REPO_ROOT / "pyproject.toml").is_file():
        raise RuntimeError(f"Project metadata not found under {REPO_ROOT}")
    required = (PLUGIN_SOURCE / "plugin.json", PLUGIN_SOURCE / "mcp.json", PLUGIN_SOURCE / "server.py")
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Plugin package files are missing: " + ", ".join(str(path) for path in missing))

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="videarch-plugin-") as temporary:
        temporary_root = Path(temporary)
        native_outputs = build_frame_selector(
            require=os.environ.get("VIDEARCH_FRAME_TARGETS") is not None,
            output_dir=temporary_root / "frame-selector",
        )
        wheel_dir = temporary_root / "wheel"
        wheel_dir.mkdir()
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", ".",
                        "--wheel-dir", str(wheel_dir)], cwd=REPO_ROOT, check=True)
        wheels = sorted(wheel_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one project wheel, found {len(wheels)}")

        # A local marketplace install copies this source plugin outside the
        # checkout. Keep its launcher self-contained as well as bundling the ZIP.
        source_artifacts = PLUGIN_SOURCE / "artifacts"
        source_artifacts.mkdir(exist_ok=True)
        for stale_native in (*source_artifacts.glob("frame_selector-x86_64.dll"), *source_artifacts.glob("frame_selector-x86_64.so")):
            stale_native.unlink()
        for stale_wheel in source_artifacts.glob("video_transcribe_agent-*.whl"):
            if stale_wheel.name != wheels[0].name:
                stale_wheel.unlink()
        shutil.copy2(wheels[0], source_artifacts / wheels[0].name)
        for native in native_outputs:
            shutil.copy2(native, source_artifacts / native.name)

        package_root = temporary_root / "package"
        package_root.mkdir()
        for relative in PLUGIN_FILES:
            source = PLUGIN_SOURCE / relative
            if not source.is_file():
                raise RuntimeError(f"Plugin package file is missing: {source}")
            target = package_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        artifacts = package_root / "artifacts"
        artifacts.mkdir(exist_ok=True)
        shutil.copy2(wheels[0], artifacts / wheels[0].name)
        for native in native_outputs:
            shutil.copy2(native, artifacts / native.name)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
            for path in sorted(package_root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package_root).as_posix())
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="ZIP destination (default: .runtime/agent-plugin/videarch-plugin.zip)")
    args = parser.parse_args(argv)
    try:
        output = build(args.output)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Plugin build failed: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
