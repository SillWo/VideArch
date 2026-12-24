#!/usr/bin/env python3
"""Build optional native frame selector libraries with rustc."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "native" / "frame_selector.rs"
OUTPUT = ROOT / ".runtime" / "frame-selector"


def host_target(rustc: str | None = None) -> str | None:
    rustc = rustc or shutil.which("rustc")
    if not rustc:
        return None
    try:
        result = subprocess.run([rustc, "-vV"], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    host = next((line.partition(":")[2].strip() for line in result.stdout.splitlines()
                 if line.startswith("host:")), "")
    return host if host in {
        "x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu",
        "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnullvm",
    } else None


def build(targets: list[str] | None = None, *, require: bool = False,
          output_dir: Path | None = None) -> list[Path]:
    rustc = shutil.which("rustc")
    configured = os.environ.get("VIDEARCH_FRAME_TARGETS")
    explicit = targets is not None or configured is not None
    if not rustc:
        if require or explicit:
            raise RuntimeError("rustc is required for VIDEARCH_FRAME_TARGETS builds but was not found on PATH")
        return []
    if targets is None:
        if configured is not None:
            targets = [part.strip() for part in configured.split(",") if part.strip()]
        else:
            target = host_target(rustc)
            targets = [target] if target else []
    if not targets and not explicit and not require:
        return []
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Frame selector targets must be non-empty and unique")
    supported = {"x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu",
                 "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnullvm"}
    unsupported = [target for target in targets if target not in supported]
    if unsupported:
        raise ValueError(f"Unsupported frame selector target: {unsupported[0]}")
    output_names = ["frame_selector-x86_64.so" if "linux" in target else "frame_selector-x86_64.dll"
                    for target in targets]
    if len(set(output_names)) != len(output_names):
        raise ValueError("Frame selector targets cannot share an output filename")
    outputs = []
    output_dir = Path(output_dir or OUTPUT).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        suffix = ".so" if "linux" in target else ".dll"
        name = f"frame_selector-x86_64{suffix}"
        destination = output_dir / name
        command = [rustc, "--edition=2021", "-O", "-C", "strip=symbols", "--crate-type", "cdylib", "--target", target, str(SOURCE), "-o", str(destination)]
        if "windows" in target:
            command.extend(["-C", "panic=abort", "-C", "target-feature=+crt-static"])
        linker = os.environ.get("VIDEARCH_RUST_LINKER")
        if linker:
            command.extend(["-C", f"linker={linker}"])
        subprocess.run(command, cwd=ROOT, check=True)
        outputs.append(destination)
    return outputs


if __name__ == "__main__":
    for path in build(require=os.environ.get("VIDEARCH_FRAME_TARGETS") is not None):
        print(path)
