"""JSON subprocess entry point for model profiles pinned to other Pythons."""
from __future__ import annotations

import json
import os
import sys
import contextlib
from pathlib import Path
from utils.runtime_entry import isolated_env, runtime_command


def _execute(payload):
    options = payload.get("options") or {}
    root = options.get("model_root")
    if root:
        os.environ["VT_MODEL_ROOT"] = str(Path(root).expanduser().resolve())
    # Resolve profile declaratively, then call adapter in this process without
    # re-dispatching to the same configured executable.
    from .registry import _profile, _call_adapter
    stage = payload["stage"]
    profile, _ = _profile(stage, options)
    options = {**options, "runtime_python": "current",
               "runtime_python_override": options.get("_resolved_runtime_python") or sys.executable}
    workdir = Path(payload.get("workdir") or ".").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(sys.stderr):
        return _call_adapter(profile, stage, payload.get("source"), str(workdir), options,
                             payload.get("input_data"), None, None)


def invoke_worker(python, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
    import subprocess
    import tempfile
    import time
    env = isolated_env()
    payload = {"stage": stage, "source": str(source) if source is not None else None,
               "workdir": str(workdir), "options": dict(options), "input_data": input_data}
    command = runtime_command(python, "video_transcribe.models.worker")
    process = None
    try:
        work = Path(workdir).resolve()
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(mode="w+b") as stdout_file, tempfile.TemporaryFile(mode="w+b") as stderr_file:
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout_file, stderr=stderr_file,
                                       cwd=str(work), env=env, creationflags=flags,
                                       start_new_session=(os.name != "nt"))
            process.stdin.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            process.stdin.close()
            while process.poll() is None:
                if callable(cancelled) and cancelled():
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                    else:
                        os.killpg(process.pid, 15)
                    try: process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name != "nt": os.killpg(process.pid, 9)
                        else: process.kill()
                        process.wait()
                    from .registry import StageUnavailable
                    raise StageUnavailable(stage, "cancelled", "Stage cancelled.", cpu_approval_required=False)
                time.sleep(0.05)
            stdout_file.seek(0); stderr_file.seek(0)
            stdout, stderr = stdout_file.read().decode("utf-8", "strict"), stderr_file.read().decode("utf-8", "replace")
            returncode = process.returncode
    except OSError as exc:
        from .registry import StageUnavailable
        raise StageUnavailable(stage, "runtime_unavailable", str(exc), cpu_approval_required=False) from exc
    try:
        result = json.loads(stdout)
    except ValueError as exc:
        from .registry import StageUnavailable
        raise StageUnavailable(stage, "worker_failed", (stderr or stdout)[-2000:]) from exc
    if returncode or not result.get("ok"):
        from .registry import StageUnavailable
        error = result.get("error") or {}
        raise StageUnavailable(error.get("stage", stage), error.get("code", "worker_failed"),
                               error.get("details", stderr or "Model worker failed."),
                               cpu_approval_required=error.get("cpu_approval_required", True))
    return result["result"]


def main():
    from .registry import StageUnavailable
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="strict")
    try:
        payload = json.loads(sys.stdin.read())
        result = _execute(payload)
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=True))
        return 0
    except StageUnavailable as exc:
        print(json.dumps({"ok": False, "error": exc.as_dict()}, ensure_ascii=True))
        return 2
    except Exception as exc:
        print(json.dumps({"ok": False, "error": {"stage": "worker", "code": "worker_failed",
              "details": f"{type(exc).__name__}: {exc}", "cpu_approval_required": True}}, ensure_ascii=True))
        return 1


if __name__ == "__main__": raise SystemExit(main())
