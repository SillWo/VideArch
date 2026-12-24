from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(command: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode})\nstdout:\n{result.stdout[-3000:]}\nstderr:\n{result.stderr[-3000:]}")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify frame selector port with rust-anything record/replay.")
    parser.add_argument("--original", required=True, type=Path, help="Independent baseline media.py copy")
    parser.add_argument("--library", required=True, type=Path, help="Absolute Rust selector DLL/SO")
    parser.add_argument("--rust-anything", default="rust-anything")
    parser.add_argument("--output", type=Path, required=True, help="Fresh work directory")
    args = parser.parse_args()
    original = args.original.resolve(strict=True)
    if not args.library.is_absolute():
        raise ValueError("--library must be an absolute path")
    library = args.library.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be a fresh or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg executable is required")
    repo = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="frame-port-", dir=output))
    fixtures = scratch / "fixtures"
    fixtures.mkdir()
    cases = [
        ("static", "color=c=gray:s=160x90:r=12:d=1.5", 1.0, 0.5),
        ("changes", "color=c=red:s=160x90:r=12:d=0.7 [a]; color=c=blue:s=160x90:r=12:d=0.8 [b]; [a][b]concat=n=2:v=1:a=0", 0.5, 0.5),
        ("fine-sampling", "testsrc=size=160x90:rate=15:duration=1.6", 0.2, 0.7),
        ("coarse-sampling", "testsrc2=size=128x72:rate=8:duration=1.8", 0.75, 1.1),
        ("single-frame", "color=c=green:s=160x90:r=1:d=1", 1.0, 3.0),
        ("checkpoint-boundaries", "testsrc=size=160x90:rate=10:duration=2.2", 0.4, 0.6),
        ("audio-first", "audio-first", 0.5, 0.75),
    ]
    jsonl = scratch / "inputs.jsonl"
    with jsonl.open("w", encoding="utf-8") as stream:
        for name, source, sample, checkpoint in cases:
            path = fixtures / f"{name}.mp4"
            if source == "audio-first":
                command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                           "sine=frequency=440:sample_rate=48000:duration=1.5", "-f", "lavfi", "-i",
                           "color=c=cyan:s=160x90:r=10:d=1.5", "-map", "0:a", "-map", "1:v",
                           "-c:a", "aac", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
            else:
                command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", source,
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
            run(command, cwd=scratch, env=os.environ.copy())
            case = {"case": name, "source": str(path), "sample_seconds": sample,
                    "checkpoint_seconds": checkpoint}
            stream.write(json.dumps({"name": name, "stdin": json.dumps(case, separators=(",", ":")) + "\n"},
                                    separators=(",", ":")) + "\n")
    baseline_copy = scratch / "baseline_media.py"
    shutil.copy2(original, baseline_copy)
    harness = scratch / "harness.py"
    harness.write_text('''from __future__ import annotations
import hashlib, importlib.util, json, os, sys
from pathlib import Path
from video_transcribe import media as production
original_path = Path(sys.argv[1])
mode = sys.argv[2]
spec = importlib.util.spec_from_file_location("baseline_media", original_path)
baseline = importlib.util.module_from_spec(spec); spec.loader.exec_module(baseline)
if mode == "ported":
    from video_transcribe.frame_selector import make_selector
    selector = make_selector(1, 1)
    if getattr(selector, "backend", None) != "rust": raise SystemExit("Rust selector backend unavailable")
for line in sys.stdin:
    case = json.loads(line); root = Path(case["source"]).parent / (case["case"] + "-" + mode)
    implementation = baseline if mode == "baseline" else production
    result = implementation.extract_frames(case["source"], root, sample_seconds=case["sample_seconds"],
                                           checkpoint_seconds=case["checkpoint_seconds"])
    digest = hashlib.sha256(); files = [root / "frames.json"] + sorted((root / "frames").glob("*.jpg"))
    for path in files: digest.update(path.name.encode()); digest.update(path.read_bytes())
    print(json.dumps({"case": case["case"], "frames": len(result["frames"]), "sha256": digest.hexdigest()},
                     sort_keys=True), flush=True)
''', encoding="utf-8")
    # Keep the requested interpreter first so the runner is simply `python`.
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["VIDEARCH_FRAME_SELECTOR_LIB"] = str(library)
    env["PYTHONPATH"] = str(repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    inputs = "".join(json.loads(line)["stdin"] for line in jsonl.read_text(encoding="utf-8").splitlines())
    baseline_out = scratch / "baseline.jsonl"
    baseline_cmd = [sys.executable, str(harness), "baseline_media.py", "baseline"]
    with baseline_out.open("w", encoding="utf-8") as out:
        p = subprocess.run(baseline_cmd, cwd=scratch, env=env, input=inputs, text=True, stdout=out, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr)
    ported_cmd = [sys.executable, str(harness), "baseline_media.py", "ported"]
    with (scratch / "ported.jsonl").open("w", encoding="utf-8") as out:
        p = subprocess.run(ported_cmd, cwd=scratch, env=env, input=inputs, text=True, stdout=out, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(p.stderr)
    if baseline_out.read_bytes() != (scratch / "ported.jsonl").read_bytes():
        raise RuntimeError("Baseline and Rust-backed production outputs differ")
    # Record/replay the exact reproducible CLI invocation as an additional hermetic check.
    recorded = run([args.rust_anything, "app", "record", ".", "--no-traps", "--inputs", "inputs.jsonl", "--",
                    "python", "harness.py", "baseline_media.py", "baseline"], cwd=scratch, env=env)
    replayed = run([args.rust_anything, "app", "replay", ".", "--build",
                    "python harness.py baseline_media.py ported"], cwd=scratch, env=env)
    if not recorded.strip() or not replayed.strip():
        raise RuntimeError("rust-anything did not report record/replay results")
    print(recorded, end="")
    print(replayed, end="")
    print(baseline_out.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
