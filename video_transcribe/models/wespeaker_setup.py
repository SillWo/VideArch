"""Explicit preparation and read-only readiness checks for WeSpeaker."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path

from utils.runtime_entry import isolated_env
from .voice_adapter import WE_SPEAKER_SHA256

MODEL_URL = "https://huggingface.co/FinDIT-Studio/dia-models/resolve/6eef479c954ec180e79cee316af2f16d5f7720bd/wespeaker_resnet34_lm_packed.onnx"
MODEL_SIZE = 26775311
MODEL_NAME = "wespeaker_resnet34_lm_packed.onnx"


def _python(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def paths(model_dir: Path, runtime_root: Path, options: dict):
    model = Path(options.get("wespeaker_model") or model_dir / "wespeaker" / "wespeaker.onnx").expanduser().resolve()
    backend = "directml" if platform.system() == "Windows" else "cuda"
    runtime_value = options.get("wespeaker_runtime_python") or _python(runtime_root / "wespeaker" / backend)
    runtime = Path(runtime_value).expanduser().absolute()
    provider = options.get("wespeaker_provider") or ("DmlExecutionProvider" if backend == "directml" else "CUDAExecutionProvider")
    return model, runtime, provider


def _valid_model(model: Path) -> bool:
    try:
        return model.is_file() and model.stat().st_size == MODEL_SIZE and hashlib.sha256(model.read_bytes()).hexdigest() == WE_SPEAKER_SHA256
    except OSError:
        return False


def status(model_dir: Path, runtime_root: Path, options: dict) -> dict:
    model, python, provider = paths(model_dir, runtime_root, options)
    runtime_ok = False
    providers = []
    reason = "Runtime Python is not installed."
    if python.is_file():
        script = "import json,onnx,numpy,onnxruntime as ort; print(json.dumps({'providers':ort.get_available_providers(),'onnx':onnx.__version__,'numpy':numpy.__version__}))"
        try:
            result = subprocess.run([str(python), "-c", script], env=isolated_env(), capture_output=True, text=True, timeout=15, check=False)
            if result.returncode == 0:
                import json
                state = json.loads(result.stdout)
                providers = state["providers"]
                runtime_ok = provider in providers
                reason = "" if runtime_ok else f"Runtime does not provide {provider}."
            else: reason = result.stderr[-500:] or "WeSpeaker runtime probe failed."
        except (OSError, subprocess.SubprocessError, ValueError) as exc: reason = str(exc)
    model_ok = _valid_model(model)
    details = []
    if not model_ok: details.append("Pinned WeSpeaker model is missing or failed SHA-256 verification.")
    if not runtime_ok: details.append(reason)
    return {"profile":"wespeaker", "role":"wespeaker", "backend":provider, "status":"ready" if model_ok and runtime_ok else "setup_required",
            "runtime":{"available":runtime_ok,"python":str(python),"providers":providers}, "missing_assets":[] if model_ok else [str(model)],
            "details":details,"paths":{"weights":str(model),"runtime_python":str(python)}}


def prepare(model_dir: Path, runtime_root: Path, options: dict, progress=None) -> dict:
    model, python, provider = paths(model_dir, runtime_root, options)
    if provider not in {"DmlExecutionProvider", "CUDAExecutionProvider"}:
        return {"status":"unsupported", "details":["WeSpeaker requires DirectML on Windows or CUDA on Linux."]}
    if provider == "DmlExecutionProvider" and platform.system() != "Windows" or provider == "CUDAExecutionProvider" and platform.system() != "Linux":
        return {"status":"unsupported", "details":[f"{provider} is not supported on {platform.system()}."]}
    downloaded = False
    managed_model = (model_dir / "wespeaker" / "wespeaker.onnx").expanduser().resolve()
    custom_model = model != managed_model
    if not _valid_model(model):
        if custom_model:
            return {"status":"setup_required","details":[f"Configured WeSpeaker model is missing or invalid; it was not overwritten: {model}"]}
        model.parent.mkdir(parents=True, exist_ok=True)
        partial = model.with_suffix(model.suffix + ".part")
        digest, received = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response, partial.open("wb") as out:
                while True:
                    block = response.read(1024 * 1024)
                    if not block: break
                    out.write(block); digest.update(block); received += len(block)
                    if progress: progress({"role":"wespeaker","phase":"download","file":model.name,
                                           "file_completed_bytes":received,"file_total_bytes":MODEL_SIZE,
                                           "completed_bytes":received,"total_bytes":MODEL_SIZE})
            if received != MODEL_SIZE or digest.hexdigest() != WE_SPEAKER_SHA256:
                raise ValueError("Downloaded WeSpeaker model failed size or SHA-256 verification.")
            partial.replace(model)
            downloaded = True
        finally:
            partial.unlink(missing_ok=True)
    backend = "directml" if platform.system() == "Windows" else "cuda"
    default_env = runtime_root / "wespeaker" / backend
    if python == _python(default_env).absolute():
        if not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", str(default_env)], env=isolated_env(), check=True, capture_output=True, text=True)
        packages = ["numpy>=2,<3", "onnx>=1.20,<2", "onnxruntime-directml>=1.24,<2"] if platform.system() == "Windows" else ["numpy>=2,<3", "onnx>=1.20,<2", "onnxruntime-gpu>=1.24,<2"]
        result = subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", *packages], env=isolated_env(), capture_output=True, text=True, check=False)
        if result.returncode: return {"status":"setup_required","details":[f"Could not install WeSpeaker runtime dependencies: {result.stderr[-1000:]}"]}
    result = status(model_dir, runtime_root, options)
    if downloaded: result["downloaded_files"] = [model.name]
    return result
