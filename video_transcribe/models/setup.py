"""Explicit, portable preparation for the model profiles used by the archive.

Planning is read-only and imports no model code. Preparation is an explicit
operation; it may download pinned assets and create isolated runtimes, but never
transcribes or selects CPU as an automatic fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping
from utils.runtime_entry import isolated_env


DEFAULT_PROFILES = ("parakeet", "nemotron", "kontur_punctuation", "e5")
# Short, declarative descriptions for setup UIs. These describe the model's
# job, not a quality or speed ranking.
MODEL_INFO = {
    "parakeet": {"profile": "parakeet", "name": "Parakeet TDT 0.6B v3", "model_id": "parakeet-tdt-0.6b-v3",
                 "purpose": "Automatic speech recognition (ASR).",
                 "selection_help": "Default ASR profile; choose Qwen3 ASR as an alternative.",
                 "role": "asr", "default": True, "optional": False,
                 "auxiliary_models": ["VoxLingua107 language identification"]},
    "qwen": {"profile": "qwen", "name": "Qwen3 ASR 1.7B", "model_id": "qwen3-asr-1.7b",
             "purpose": "Automatic speech recognition (ASR).",
             "selection_help": "Alternative ASR profile; choose Parakeet for the default profile.",
             "role": "asr", "default": False, "optional": True,
             "auxiliary_models": ["Qwen3 forced aligner when diarization or word timestamps are enabled"]},
    "whisper": {"profile": "whisper", "name": "Whisper Small", "model_id": "whisper-small",
                "purpose": "Automatic speech recognition (ASR).",
                "selection_help": "Alternative registry entry; automatic setup is not supported.",
                "role": "asr", "default": False, "optional": True, "setup_supported": False},
    "nemotron": {"profile": "nemotron", "name": "Nemotron 3 Diarization", "model_id": "nvidia/Nemotron-3-Diarization",
                 "purpose": "Detects speaker turns in audio; it does not identify speakers by real name.",
                 "selection_help": "Used for speaker-turn diarization.", "role": "diarization",
                 "default": True, "optional": False},
    "kontur_punctuation": {"profile": "kontur_punctuation", "name": "Kontur SBERT punctuation and case", "model_id": "kontur-ai/sbert_punc_case_ru",
                            "purpose": "Adds punctuation and restores letter case to recognized text; it is not an ASR model.",
                            "selection_help": "Used for punctuation and case restoration.", "role": "punctuation",
                            "default": True, "optional": False},
    "e5": {"profile": "e5", "name": "Multilingual E5 Small", "model_id": "intfloat/multilingual-e5-small",
           "purpose": "Creates text embeddings for semantic search.",
           "selection_help": "Used for semantic search; runs on CPU.", "role": "semantic_search",
           "default": True, "optional": False},
}
ASR_PROFILES = ("parakeet", "qwen", "whisper")
MIGRAPHX_DOCS = "https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html"
KONTUR_REPO = "kontur-ai/sbert_punc_case_ru"
KONTUR_REVISION = "f778dc6c63bb0ec235a220488862509810e54583"
KONTUR_FILES = (
    ("config.json", 1558, "558fa8afa50c7e400d52d78fd7197daead41a0ddf2d4e08c093c2bf91d978a67"),
    ("model.safetensors", 851791402, "06173fe7aed01a3a58385f6e724502f634909bee0818f6a8514b9eb6eb869be8"),
    ("special_tokens_map.json", 125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
    ("tokenizer.json", 3714603, "3f4935f69ec3015a91a948e8e54e59aa61842dd2391be0714a6dfa673c7fb2fc"),
    ("tokenizer_config.json", 1271, "685f276a9c356fbef168ad33a8ebb5d62ceecd7766b55d58af23ead464dda14a"),
    ("vocab.txt", 1780720, "bbe5063cc3d7a314effd90e9c5099cf493b81f2b9552c155264e16eeab074237"),
)
NEMOTRON_MODEL = ("Nemotron-3-Diarization.q8_0.gguf", 107012128,
                 "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1")
PARAKEET_FILES = (
    ("config.json", 97, "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466"),
    ("encoder-model.onnx", 41770866, "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1"),
    ("encoder-model.onnx.data", 2435420160, "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36"),
    ("decoder_joint-model.onnx", 72520893, "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1"),
    ("nemo128.onnx", 139764, "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f"),
    ("vocab.txt", 93939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
)
LANGID_FILE = ("lang-id-voxlingua107-ecapa-F32.gguf", 84993184,
               "d0420e485112ca05e31aa06e1615556102083a9725e89b55a1f0963c0c0ead66")
QWEN_FILE = ("Qwen3-ASR-1.7B-F16.gguf", 4091390944,
             "edb09c29b8f73822c639168d5ef72aa2dccdf8b4e48fc4b8518885352ff62c71")
_EXPORT_PACKAGES = ("torch>=2.15,<3", "onnx>=1.20,<2", "transformers>=5.22,<6",
                    "safetensors>=0.8,<1", "onnxruntime>=1.24,<2")


def _value(config: Any, name: str, default=None):
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _config_values(config: Any) -> dict:
    values = _value(config, "values", {})
    if isinstance(values, Mapping):
        return dict(values)
    return dict(config) if isinstance(config, Mapping) else {}


def _paths(config: Any) -> tuple[Path, Path, Path]:
    values = _config_values(config)
    model_dir = Path(_value(config, "model_dir") or values.get("model_dir") or
                     Path.home() / ".local" / "share" / "video-transcribe" / "models").expanduser().resolve()
    cache_dir = Path(_value(config, "cache_dir") or values.get("cache_dir") or model_dir.parent / "cache").expanduser().resolve()
    runtime_root = Path(values.get("runtime_root") or _value(config, "runtime_root") or
                        cache_dir / "runtimes").expanduser().resolve()
    return model_dir, cache_dir, runtime_root


def _python_path(environment: Path) -> Path:
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _runtime_env(runtime_root: Path, kind: str, backend: str) -> Path:
    suffix = f"-{backend}" if kind in {"native", "parakeet"} or (kind == "aligner" and backend == "cuda") else ""
    return runtime_root / "asr" / f"{kind}{suffix}"


def _model_python(value, model_dir: Path, runtime_root: Path, backend: str, *, role: str) -> Path:
    if isinstance(value, Mapping):
        value = value.get(role) or value.get("asr") or value.get("default")
    if value and value not in {"native", "parakeet", "legacy", "current", "punctuation"}:
        return Path(value).expanduser().resolve()
    if role == "transcribe":
        kind = "native" if value == "native" else "parakeet"
        actual_backend = "vulkan" if kind == "native" and backend in {"directml", "migraphx"} else backend
        return _python_path(_runtime_env(runtime_root, kind, actual_backend))
    return _python_path(_runtime_env(runtime_root, "native", "vulkan"))


def _profiles(profiles) -> list[str]:
    if profiles is None:
        return list(DEFAULT_PROFILES)
    if isinstance(profiles, str):
        return [profiles]
    if isinstance(profiles, Mapping):
        return [str(value.get("profile", key) if isinstance(value, Mapping) else value)
                for key, value in profiles.items()]
    return [str(value) for value in profiles]


def _selected_profiles(config: Any, profiles) -> list[str]:
    selected = _profiles(profiles)
    if profiles is None:
        configured = _role_options(config, "asr").get("profile")
        if configured in ASR_PROFILES:
            selected = [configured if profile == "parakeet" else profile for profile in selected]
    return selected


def _platform_backend(role: str, explicit: str | None) -> str:
    if explicit:
        return explicit.casefold()
    system = platform.system()
    if role == "asr":
        return "directml" if system == "Windows" else "migraphx" if system == "Linux" else "cuda"
    if role == "punctuation":
        return "directml" if system == "Windows" else "migraphx" if system == "Linux" else "cuda"
    return "vulkan"


def _profile_backend(config: Any, role: str, profile: str, backend: str | None) -> str:
    values = _config_values(config)
    role_config = (values.get("roles") or {}).get(role, {})
    configured = role_config.get("backend") if isinstance(role_config, Mapping) else None
    fallback = "vulkan" if profile == "qwen" else _platform_backend(role, None)
    return backend or configured or fallback


def _check_runtime(python: Path, expected_provider: str | None = None) -> dict:
    if not python.is_file():
        return {"available": False, "python": str(python), "providers": [],
                "reason": "Runtime Python is not installed."}
    script = ("import importlib.util,json\n"
              "state={'providers': [], 'tokenizers': importlib.util.find_spec('tokenizers') is not None}\n"
              "try:\n import onnxruntime as ort; state['providers']=ort.get_available_providers()\n"
              "except Exception as exc: state['error']=str(exc)\n"
              "print(json.dumps(state))")
    result = None
    try:
        result = subprocess.run([str(python), "-c", script], env=isolated_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                timeout=15, check=False)
        state = json.loads(result.stdout) if result.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        state = {}
    returncode = result.returncode if result is not None else -1
    providers = state.get("providers") or []
    return {"available": returncode == 0 and expected_provider in providers if expected_provider else returncode == 0,
            "python": str(python), "providers": providers,
            "tokenizers": bool(state.get("tokenizers")),
            "reason": state.get("error") or (None if returncode == 0 and
                       (expected_provider is None or expected_provider in providers) else
                       f"Runtime does not provide {expected_provider}." if expected_provider else "Runtime probe failed.")}


def _asset_exists(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _asr_asset_paths(profile: str, model_dir: Path) -> list[Path]:
    root = model_dir / "asr"
    if profile == "parakeet":
        return [root / "parakeet-tdt-0.6b-v3" / name for name in
                ("config.json", "encoder-model.onnx", "encoder-model.onnx.data", "decoder_joint-model.onnx", "nemo128.onnx", "vocab.txt")] + [root / "lang-id-voxlingua107-ecapa-F32.gguf"]
    return [root / "Qwen3-ASR-1.7B-F16.gguf"]


def _kontur_snapshot(model_dir: Path) -> Path:
    return model_dir / "huggingface" / "hub" / f"models--{KONTUR_REPO.replace('/', '--')}" / "snapshots" / KONTUR_REVISION


def _kontur_fingerprint(source: Path) -> str | None:
    digest = hashlib.sha256(KONTUR_REVISION.encode("utf-8"))
    for name, size, expected in KONTUR_FILES:
        path = source / name
        if not path.is_file() or path.stat().st_size != size:
            return None
        actual = _sha256(path)
        if actual != expected:
            return None
        digest.update(name.encode("utf-8"))
        digest.update(actual.encode("ascii"))
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_onnx_export(path: Path, fingerprint: str | None = None, *, trust_marker: bool = False) -> bool:
    try:
        marker = json.loads((path / ".ready.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    files = (path / "model.onnx", path / "tokenizer.json", path / "config.json")
    if marker.get("model_id") != KONTUR_REPO or not all(file.is_file() for file in files):
        return False
    return trust_marker or bool(fingerprint and marker.get("input_fingerprint") == fingerprint
                                and marker.get("source_revision") == KONTUR_REVISION)


def _runtime_python_config(config: Any, role: str) -> str | None:
    values = _config_values(config)
    runtime_pythons = values.get("runtime_pythons") or {}
    if isinstance(runtime_pythons, Mapping) and runtime_pythons.get(role):
        return str(runtime_pythons[role])
    roles = values.get("roles") or {}
    role_key = "asr" if role in {"transcribe", "language-id", "devices", "aligner"} else role
    role_options = roles.get(role_key, {}) if isinstance(roles, Mapping) else {}
    if isinstance(role_options, Mapping):
        for name in ("runtime_python", "runtime_pythons"):
            value = role_options.get(name)
            if isinstance(value, Mapping):
                if value.get(role): return str(value[role])
                if value.get("default"): return str(value["default"])
            if isinstance(value, str): return value
    return None


def _configured_python(config: Any, phase: str, default: Path) -> Path:
    value = _runtime_python_config(config, phase)
    if not value:
        return default
    if value in {"current", "legacy"}:
        return Path(sys.executable).resolve()
    return Path(value).expanduser().resolve()


def _role_options(config: Any, role: str) -> dict:
    roles = _config_values(config).get("roles") or {}
    value = roles.get(role, {}) if isinstance(roles, Mapping) else {}
    return dict(value) if isinstance(value, Mapping) else {}


def _configured_override(role_options: Mapping, name: str):
    direct = role_options.get(name)
    if direct is not None:
        return direct
    profile_overrides = role_options.get("profile_overrides")
    if isinstance(profile_overrides, Mapping):
        return profile_overrides.get(name)
    return None


def _pinned_file(path: Path, expected: tuple[str, int, str]) -> bool:
    _name, size, digest = expected
    try:
        return path.is_file() and path.stat().st_size == size and _sha256(path) == digest
    except OSError:
        return False


def _nemotron_doctor(executable: Path, backend: str) -> tuple[bool, str | None]:
    if not executable.is_file():
        return False, "Configured NeMo-Speech executable is missing."
    try:
        result = subprocess.run([str(executable), "--json", "doctor"], env=isolated_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, check=False)
        doctor = json.loads(result.stdout) if result.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return False, f"Could not inspect configured NeMo-Speech executable: {exc}"
    feature = {"cuda": "backend_cuda", "vulkan": "backend_vulkan"}.get(backend)
    ready = bool(doctor.get("features", {}).get("diarization") and
                 (feature is None or doctor.get("features", {}).get(feature)))
    return ready, None if ready else f"Configured NeMo-Speech executable does not provide {backend} diarization."


def _role_status(profile: str, config: Any, model_dir: Path, runtime_root: Path,
                 backend: str) -> dict:
    if profile in {"parakeet", "qwen"}:
        role_options = _role_options(config, "asr")
        model_name = profile
        runtime_kind = "parakeet" if profile == "parakeet" else "native"
        runtime_backend = backend
        expected = {"directml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider",
                    "migraphx": "MIGraphXExecutionProvider"}.get(backend)
        python = _configured_python(config, "transcribe", _python_path(_runtime_env(runtime_root, runtime_kind, runtime_backend)))
        runtime = _check_runtime(python, expected) if expected else {"available": python.is_file(), "python": str(python), "providers": []}
        phases = {
            "transcribe": python,
            "language-id": _configured_python(config, "language-id", _python_path(_runtime_env(runtime_root, "native", "vulkan"))),
            "devices": _configured_python(config, "devices", _python_path(_runtime_env(runtime_root, "native", "vulkan"))),
            "aligner": _configured_python(config, "aligner", _python_path(_runtime_env(runtime_root, "aligner", "cuda" if backend == "cuda" else "cpu"))),
        }
        phase_status = {name: {"available": path.is_file(), "python": str(path)} for name, path in phases.items()}
        # A supplied compatible runtime path is authoritative, even when it is
        # outside the canonical runtime directory selected by this installer.
        missing_assets = []
        custom_weights = _configured_override(role_options, "weights")
        custom_language = _configured_override(role_options, "language_model")
        if custom_weights and str(custom_weights) not in {"Qwen3-ASR-1.7B-F16.gguf", "parakeet-tdt-0.6b-v3"}:
            custom_path = Path(custom_weights).expanduser().resolve()
            exists = custom_path.is_dir() if profile == "parakeet" else custom_path.is_file()
            if not exists: missing_assets.append(str(custom_path))
            assets = [custom_path]
            if profile == "parakeet" and not custom_language:
                language_path = model_dir / "asr" / LANGID_FILE[0]
                assets.append(language_path)
                if not _pinned_file(language_path, LANGID_FILE): missing_assets.append(str(language_path))
        elif profile == "parakeet":
            assets = [model_dir / "asr" / "parakeet-tdt-0.6b-v3" / name for name, _size, _digest in PARAKEET_FILES]
            assets.append(model_dir / "asr" / LANGID_FILE[0])
            missing_assets = [str(path) for path, expected_file in
                              [(assets[i], PARAKEET_FILES[i]) for i in range(len(PARAKEET_FILES))] +
                              [(assets[-1], LANGID_FILE)] if not _pinned_file(path, expected_file)]
        else:
            custom_path = Path(custom_weights).expanduser().resolve() if custom_weights and custom_weights != QWEN_FILE[0] else None
            assets = [custom_path or (model_dir / "asr" / QWEN_FILE[0])]
            if custom_path:
                if not custom_path.is_file(): missing_assets.append(str(custom_path))
            elif not _pinned_file(assets[0], QWEN_FILE):
                missing_assets.append(str(assets[0]))
        for override_name in ("model_path", "model_dir", "language_model", "aligner_dir"):
            override = _configured_override(role_options, override_name)
            if not override:
                continue
            path = Path(override).expanduser().resolve()
            valid = path.is_dir() if override_name in {"model_dir", "aligner_dir"} else path.is_file()
            if not valid:
                missing_assets.append(str(path))
            assets.append(path)
        if custom_language:
            language_path = Path(custom_language).expanduser().resolve()
            assets.append(language_path)
            missing_assets = [missing for missing in missing_assets if not missing.endswith(LANGID_FILE[0])]
            if not language_path.is_file(): missing_assets.append(str(language_path))
        supported = backend in ({"directml", "cuda", "migraphx"} if profile == "parakeet" else {"vulkan", "cuda"})
        require_phases = ("transcribe", "language-id") if profile == "parakeet" else ("transcribe",)
        missing_phases = [name for name in require_phases if not phase_status[name]["available"]]
        status = "ready" if supported and runtime["available"] and not missing_phases and not missing_assets else "setup_required" if supported else "unsupported"
        details = []
        if missing_assets: details.append("Pinned model weights are missing.")
        if not runtime["available"]:
            details.append(runtime.get("reason") or f"Install a runtime that provides {expected or backend}.")
        if missing_phases:
            details.append("Configured runtime paths are missing for phases: " + ", ".join(missing_phases))
        if profile == "parakeet" and backend == "migraphx" and not runtime["available"]:
            details.append(f"Install an AMD MIGraphX ONNX Runtime for the target Linux/ROCm combination; see {MIGRAPHX_DOCS}. No wheel is selected automatically.")
        return {"profile": profile, "backend": backend, "status": status, "runtime": runtime,
                "phase_runtimes": phase_status,
                "missing_assets": missing_assets, "details": details,
                "paths": {"weights": [str(path) for path in assets], "runtime_python": str(python),
                          "runtime_pythons": {name: str(path) for name, path in phases.items()}}}
    if profile == "nemotron":
        role_options = _role_options(config, "diarization")
        name, _size, _digest = NEMOTRON_MODEL
        configured_model = _configured_override(role_options, "weights")
        configured_executable = _configured_override(role_options, "executable")
        model_path = Path(configured_model).expanduser().resolve() if configured_model and configured_model != name else model_dir / "diarization" / name
        runtime_dir = runtime_root / "nemo-speech" / backend
        names = ("nemo-speech.exe", "nemo-speech-cli.exe") if os.name == "nt" else ("nemo-speech", "nemo-speech-cli")
        executable = (Path(configured_executable).expanduser().resolve() if configured_executable and configured_executable != "diarization"
                      else next((path for candidate in names for path in runtime_dir.rglob(candidate) if path.is_file()), runtime_dir / names[0])
                      if runtime_dir.is_dir() else runtime_dir / names[0])
        custom_model = configured_model and configured_model != name
        custom_executable = configured_executable and configured_executable != "diarization"
        model_ready = model_path.is_file() if custom_model else _pinned_file(model_path, NEMOTRON_MODEL)
        executable_ready, executable_reason = (_nemotron_doctor(executable, backend) if custom_executable
                                               else (executable.is_file(), None if executable.is_file() else "Pinned backend runtime is missing."))
        ready = model_ready and executable_ready
        return {"profile": profile, "backend": backend,
                "status": "ready" if ready else "setup_required",
                "runtime": {"available": executable_ready, "executable": str(executable)},
                "missing_assets": [] if model_ready else [str(model_path)],
                "details": [] if ready else ([executable_reason] if not executable_ready else ["Pinned Nemotron weights are missing."]),
                "paths": {"weights": str(model_path), "executable": str(executable)}}
    if profile in {"kontur_punctuation", "kontur-punctuation"}:
        provider = {"directml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider",
                    "migraphx": "MIGraphXExecutionProvider"}.get(backend)
        supplied = _runtime_python_config(config, "punctuation")
        python = Path(supplied).expanduser().resolve() if supplied else _python_path(_runtime_env(runtime_root, "parakeet", backend))
        runtime = _check_runtime(python, provider) if provider else {"available": False, "python": str(python), "providers": []}
        values = _config_values(config)
        role = (values.get("roles") or {}).get("punctuation", {})
        supplied_export = role.get("punctuation_model_dir") if isinstance(role, Mapping) else None
        output = Path(supplied_export).expanduser().resolve() if supplied_export else model_dir / "kontur-punctuation-onnx"
        fingerprint = _kontur_fingerprint(_kontur_snapshot(model_dir))
        export_ready = _valid_onnx_export(output, fingerprint, trust_marker=bool(supplied_export))
        snapshot = _kontur_snapshot(model_dir)
        missing = [str(snapshot / name) for name, size, _digest in KONTUR_FILES
                   if not (snapshot / name).is_file() or (snapshot / name).stat().st_size != size]
        status = "ready" if export_ready and runtime["available"] and runtime.get("tokenizers") else "setup_required"
        details = []
        if not export_ready: details.append("Pinned Kontur weights and ONNX export are required.")
        if not runtime["available"]:
            details.append(runtime.get("reason") or f"Selected inference runtime must provide {provider} and tokenizers.")
        if backend == "migraphx" and not runtime["available"]:
            details.append(f"Provide a compatible external MIGraphX runtime; see {MIGRAPHX_DOCS}. No wheel is selected automatically.")
        return {"profile": "kontur_punctuation", "backend": backend, "status": status,
                "runtime": runtime, "missing_assets": missing if not export_ready else [], "details": details,
                "paths": {"model_dir": str(output), "weights_dir": str(snapshot), "runtime_python": str(python)}}
    if profile in {"e5", "multilingual-e5-small"}:
        from services import meeting_assets
        root = model_dir / meeting_assets.MODEL_NAME
        files = [{"path": root / item["path"], "available": meeting_assets._valid(root / item["path"], item)}
                 for item in meeting_assets._FILES]
        available = all(item["available"] for item in files)
        return {"profile": "multilingual-e5-small", "backend": None,
                "status": "ready" if available else "setup_required", "runtime": {},
                "missing_assets": [str(item["path"]) for item in files if not item["available"]],
                "details": [] if available else ["Pinned E5 ONNX assets are required."],
                "paths": {"model_dir": str(root / "onnx")}}
    if profile == "whisper":
        return {"profile": profile, "backend": backend, "status": "unsupported", "runtime": {},
                "missing_assets": [], "details": ["Whisper is not auto-prepared. Supply a compatible whisper.cpp executable and model path, or a configured faster-whisper runtime and weights."], "paths": {}}
    return {"profile": profile, "backend": backend, "status": "unsupported", "runtime": {},
            "missing_assets": [], "details": [f"No setup workflow is defined for profile {profile!r}."], "paths": {}}


def plan_setup(config: Any, profiles=None, backend: str | None = None) -> dict:
    """Return a read-only setup plan and AppConfig-compatible roles patch."""
    model_dir, cache_dir, runtime_root = _paths(config)
    selected = _selected_profiles(config, profiles)
    role_specs = []
    patch_roles = {}
    for profile in selected:
        if profile in {"parakeet", "qwen"}:
            role = "asr"
            effective_backend = backend or _profile_backend(config, role, profile, None)
            status = _role_status(profile, config, model_dir, runtime_root, effective_backend)
            patch_roles[role] = {**_role_options(config, role), "profile": profile, "backend": effective_backend,
                                 "runtime_pythons": status.get("paths", {}).get("runtime_pythons", {})}
        elif profile == "nemotron":
            role = "diarization"
            effective_backend = backend if backend in {"cuda", "vulkan"} else _profile_backend(config, role, profile, None)
            status = _role_status(profile, config, model_dir, runtime_root, effective_backend)
            patch_roles[role] = {**_role_options(config, role), "profile": "nemotron", "backend": effective_backend,
                                 "weights": status["paths"]["weights"], "executable": status["paths"]["executable"]}
        elif profile in {"kontur_punctuation", "kontur-punctuation"}:
            role = "punctuation"
            effective_backend = backend or _profile_backend(config, role, profile, None)
            status = _role_status(profile, config, model_dir, runtime_root, effective_backend)
            patch_roles[role] = {**_role_options(config, role), "profile": "kontur_punctuation", "backend": effective_backend,
                                 "punctuation_model_dir": status["paths"]["model_dir"],
                                 "runtime_python": status["paths"]["runtime_python"]}
        elif profile in {"e5", "multilingual-e5-small"}:
            role, effective_backend = "semantic_search", None
            status = _role_status(profile, config, model_dir, runtime_root, "")
        else:
            role, effective_backend = profile, backend or ""
            status = _role_status(profile, config, model_dir, runtime_root, effective_backend)
        status["role"] = role
        status["model_info"] = dict(MODEL_INFO.get(profile, {
            "profile": profile, "name": profile, "model_id": profile, "purpose": "No model description is available.",
            "selection_help": "This profile has no automatic setup workflow.",
            "role": role, "default": False, "optional": True, "setup_supported": False,
        }))
        role_specs.append(status)
    configured_asr = _role_options(config, "asr").get("profile")
    # Match the profile that will actually be persisted when multiple ASR
    # profiles are planned; role patch assignment follows the same order.
    patched_asr = patch_roles.get("asr", {}).get("profile")
    asr_selected = patched_asr or next((row["profile"] for row in role_specs if row["role"] == "asr"),
                                       configured_asr if configured_asr in ASR_PROFILES else "parakeet")
    if asr_selected not in ASR_PROFILES:
        asr_selected = "parakeet"
    selected_reason = ("Configured ASR profile override." if profiles is None and configured_asr == asr_selected else
                       "ASR profile selected for this setup plan." if any(row["role"] == "asr" for row in role_specs)
                       else "Default ASR profile.")
    config_patch = {"model_dir": str(model_dir), "cache_dir": str(cache_dir),
                    "runtime_root": str(runtime_root), "roles": patch_roles}
    return {"status": "ready" if all(row["status"] == "ready" for row in role_specs) else "setup_required",
            "profiles": selected, "roles": role_specs, "config_patch": config_patch,
            "model_catalog": [dict(MODEL_INFO[profile]) for profile in
                              ("parakeet", "qwen", "whisper", "nemotron", "kontur_punctuation", "e5")],
            "selected_asr": {**MODEL_INFO[asr_selected], "selection_reason": selected_reason},
            "state_paths": {"model_dir": str(model_dir), "cache_dir": str(cache_dir), "runtime_root": str(runtime_root)}}


def _emit(progress, role: str, phase: str, **details):
    if progress:
        progress({"role": role, "phase": phase, **details})


def _prepare_asr(profile: str, backend: str, model_dir: Path, runtime_root: Path,
                 runtime_override: str | None, progress=None) -> dict:
    from services.asr_resources import (_ensure_files, _manifest_for, _ensure_runtime,
                                         ensure_asr_resources, runtime_python)
    model_id = "parakeet-tdt-0.6b-v3" if profile == "parakeet" else "qwen3-asr-1.7b"
    if profile == "parakeet" and backend == "migraphx":
        expected_python = Path(runtime_override).expanduser().resolve() if runtime_override else runtime_python("parakeet", backend)
        runtime = _check_runtime(expected_python, "MIGraphXExecutionProvider")
        total, groups = _manifest_for(model_id, True, backend)
        completed = 0
        for repo, revision, manifest, directory, source_model in groups:
            completed = _ensure_files(repo, revision, manifest, directory, source_model, progress, completed, total)
        _ensure_runtime("native", "vulkan", progress)
        if runtime["available"] and runtime["tokenizers"]:
            return {"status": "ready", "runtime_python": str(expected_python), "backend": backend}
        return {"status": "setup_required", "runtime_python": str(expected_python), "backend": backend,
                "details": [f"Provide an ONNX Runtime with MIGraphXExecutionProvider and tokenizers; see {MIGRAPHX_DOCS}."]}
    if backend not in {"directml", "cuda", "vulkan"}:
        return {"status": "unsupported", "details": [f"No pinned automatic ASR runtime exists for backend {backend!r}."]}
    ensure_asr_resources(model_id, backend, diarization=True,
                         on_progress=(lambda event: _emit(progress, profile, "assets", **event)) if progress else None)
    return {"status": "ready", "backend": backend,
            "runtime_python": str(runtime_python("parakeet" if profile == "parakeet" else "native", backend))}


def _prepare_nemotron(backend: str, progress=None) -> dict:
    from services import diarization_runtime as runtime
    if backend not in {"cuda", "vulkan"}:
        return {"status": "unsupported", "details": ["Nemotron requires an explicitly selected CUDA or Vulkan runtime; CPU is never auto-selected."]}
    _emit(progress, "nemotron", "runtime", backend=backend)
    executable = runtime._install_runtime(backend)
    runtime._install_model()
    doctor = runtime._doctor(executable, refresh=True)
    if doctor.get("_error") or not runtime._runtime_valid(doctor, backend):
        return {"status": "setup_required", "details": [doctor.get("_error") or f"Selected {backend} runtime failed its doctor check."]}
    model = runtime.resolve_diarization_model()
    return {"status": "ready", "backend": backend, "executable": executable, "weights": str(model)}


def _download_kontur_files(snapshot: Path, progress=None) -> None:
    snapshot.mkdir(parents=True, exist_ok=True)
    for index, (name, size, digest) in enumerate(KONTUR_FILES):
        target = snapshot / name
        if target.is_file() and target.stat().st_size == size and _sha256(target) == digest:
            continue
        partial = target.with_name(target.name + ".part")
        url = f"https://huggingface.co/{KONTUR_REPO}/resolve/{KONTUR_REVISION}/{name}?download=true"
        sha, received = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block: break
                    received += len(block)
                    if received > size: raise ValueError(f"Pinned Kontur file {name} exceeded expected size")
                    output.write(block); sha.update(block)
                    if progress: progress({"file": name, "completed_bytes": received, "file_total_bytes": size})
            if received != size or sha.hexdigest() != digest:
                raise ValueError(f"Pinned Kontur SHA-256/size check failed for {name}")
            os.replace(partial, target)
        except Exception:
            partial.unlink(missing_ok=True)
            raise


def _export_environment(cache_dir: Path, progress=None) -> Path:
    env = cache_dir / "runtimes" / "kontur-export"
    python = _python_path(env)
    if not python.is_file():
        env.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([sys.executable, "-m", "venv", str(env)], env=isolated_env(), stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, check=False)
        if result.returncode:
            raise RuntimeError(f"Could not create isolated Kontur export environment: {result.stderr[-1000:]}")
    _emit(progress, "kontur_punctuation", "export_dependencies", python=str(python))
    result = subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", *_EXPORT_PACKAGES],
                            env=isolated_env(),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"Could not install Kontur export dependencies: {result.stderr[-1200:]}")
    return python


def _prepare_kontur(backend: str, model_dir: Path, cache_dir: Path, runtime_root: Path,
                    runtime_override: str | None, supplied_export: str | None, progress=None) -> dict:
    snapshot = _kontur_snapshot(model_dir)
    output = Path(supplied_export).expanduser().resolve() if supplied_export else model_dir / "kontur-punctuation-onnx"
    source_fingerprint = _kontur_fingerprint(snapshot)
    if supplied_export and not _valid_onnx_export(output, source_fingerprint, trust_marker=True):
        raise RuntimeError(f"Configured punctuation_model_dir is not a verified ONNX export: {output}")
    if not _valid_onnx_export(output, source_fingerprint, trust_marker=bool(supplied_export)):
        _download_kontur_files(snapshot, progress)
        source_fingerprint = _kontur_fingerprint(snapshot)
        if not source_fingerprint:
            raise RuntimeError("Kontur source weights failed their pinned verification.")
        if not _valid_onnx_export(output, source_fingerprint):
            python = _export_environment(cache_dir, progress)
            script = Path(__file__).with_name("export_punctuation.py")
            result = subprocess.run([str(python), str(script), "--model-dir", str(snapshot), "--output-dir", str(output)],
                                    env=isolated_env(),
                                    cwd=str(Path(__file__).resolve().parents[2]), stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, check=False)
            if result.returncode:
                raise RuntimeError(f"Kontur ONNX export failed: {result.stderr[-1600:]}")
            marker = {"model_id": KONTUR_REPO, "opset": 17, "source_revision": KONTUR_REVISION,
                      "input_fingerprint": source_fingerprint}
            temp = output / ".ready.json.tmp"
            temp.write_text(json.dumps(marker, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, output / ".ready.json")
    provider = {"directml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider",
                "migraphx": "MIGraphXExecutionProvider"}.get(backend)
    if not provider:
        return {"status": "unsupported", "model_dir": str(output),
                "details": [f"No supported Kontur inference provider for {backend!r}."]}
    if runtime_override:
        python = Path(runtime_override).expanduser().resolve()
    elif backend == "migraphx":
        from services.asr_resources import runtime_python
        python = runtime_python("parakeet", "migraphx")
    else:
        from services.asr_resources import _ensure_runtime, runtime_python
        _ensure_runtime("parakeet", backend, progress)
        python = runtime_python("parakeet", backend)
    runtime = _check_runtime(python, provider)
    if runtime["available"] and not runtime["tokenizers"] and backend in {"directml", "cuda"}:
        result = subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "tokenizers>=0.23,<1"],
                                env=isolated_env(),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            runtime = _check_runtime(python, provider)
    if not runtime["available"] or not runtime["tokenizers"]:
        details = [runtime.get("reason") or "Selected inference runtime must provide tokenizers."]
        if backend == "migraphx": details.append(f"Provide a compatible external MIGraphX runtime; see {MIGRAPHX_DOCS}. No wheel is selected automatically.")
        return {"status": "setup_required", "model_dir": str(output), "runtime_python": str(python), "details": details}
    return {"status": "ready", "model_dir": str(output), "weights_dir": str(snapshot),
            "runtime_python": str(python), "backend": backend}


def _prepare_e5(model_dir: Path, progress=None) -> dict:
    from services import meeting_assets
    root = model_dir / meeting_assets.MODEL_NAME
    root.mkdir(parents=True, exist_ok=True)
    files = meeting_assets._FILES
    completed = 0
    for item in files:
        path = root / item["path"]
        if meeting_assets._valid(path, item):
            completed += item["size"]
            continue
        meeting_assets._download_one(path, item, progress, completed)
        completed += item["size"]
    status = all(meeting_assets._valid(root / item["path"], item) for item in files)
    return {"status": "ready" if status else "setup_required",
            "model_dir": str(root / "onnx"), "details": [] if status else ["Pinned E5 ONNX assets are incomplete."]}


def prepare_setup(config: Any, profiles=None, backend: str | None = None,
                  progress: Callable[[dict], None] | None = None) -> dict:
    """Explicitly download and prepare selected model assets and runtimes."""
    model_dir, cache_dir, runtime_root = _paths(config)
    # These are the only writable state roots and are set before importing any
    # legacy resource module that imports services.model_paths.
    os.environ["VT_MODEL_ROOT"] = str(model_dir)
    os.environ["VT_RUNTIME_ROOT"] = str(runtime_root)
    os.environ["HF_HOME"] = str(model_dir / "huggingface")
    os.environ["HF_HUB_CACHE"] = str(model_dir / "huggingface" / "hub")
    os.environ["PIP_CACHE_DIR"] = str(cache_dir / "pip")
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    initial = plan_setup(config, profiles, backend)
    selected = initial["profiles"]
    values = _config_values(config)
    outputs = []
    patch_roles = initial["config_patch"]["roles"]
    for planned in initial["roles"]:
        profile, role = planned["profile"], planned["role"]
        effective_backend = planned.get("backend")
        helper_called = False
        downloaded_files = set()
        download_attempts = set()
        completed_transfers = set()

        def role_progress(event):
            if isinstance(event, Mapping):
                # These signals are emitted only while bytes arrive from the
                # network. Cache copies, export work, and runtime setup do not
                # count as model downloads.
                message = str(event.get("message", ""))
                if message.startswith("Загрузка ") and event.get("completedBytes"):
                    name = message.removeprefix("Загрузка ")
                    if name != "fleurs-en.wav":
                        download_attempts.add(name)
                elif message.startswith("Проверен файл "):
                    name = message.removeprefix("Проверен файл ")
                    if name != "fleurs-en.wav":
                        downloaded_files.add(name)
                if (event.get("file_completed_bytes", 0) and not event.get("skipped")
                        and event.get("file")):
                    if str(event["file"]) != "fleurs-en.wav":
                        download_attempts.add(str(event["file"]))
                # Kontur's transfer callback has no skipped flag or separate
                # per-file byte field; it reports completed_bytes only while
                # reading response chunks.
                if (event.get("file_total_bytes") and event.get("completed_bytes")
                        and event.get("file") and "file_completed_bytes" not in event):
                    if str(event["file"]) != "fleurs-en.wav":
                        download_attempts.add(str(event["file"]))
                    if (str(event["file"]) != "fleurs-en.wav" and
                            event.get("completed_bytes") >= event.get("file_total_bytes")):
                        completed_transfers.add(str(event["file"]))
                if (event.get("file") and event.get("file_total_bytes")
                        and event.get("file_completed_bytes") == event.get("file_total_bytes")
                        and not event.get("skipped") and str(event["file"]) != "fleurs-en.wav"):
                    completed_transfers.add(str(event["file"]))
            if progress:
                progress(event)

        try:
            _emit(role_progress, profile, "started", backend=effective_backend)
            if planned.get("status") == "ready":
                result = {"status": "ready", "reused": True, "details": []}
            elif profile in {"parakeet", "qwen"}:
                override = _runtime_python_config(config, "transcribe")
                role_settings = _role_options(config, role)
                custom_weights = _configured_override(role_settings, "weights")
                default_weight = "parakeet-tdt-0.6b-v3" if profile == "parakeet" else QWEN_FILE[0]
                if custom_weights and custom_weights != default_weight:
                    result = {"status": "setup_required", "details": planned.get("details") or
                              ["Custom weights were not overwritten; resolve their missing configured runtime or path."]}
                else:
                    helper_called = True
                    result = _prepare_asr(profile, effective_backend, model_dir, runtime_root, override, role_progress)
                    if result.get("runtime_python") and not override:
                        patch_roles[role]["runtime_pythons"]["transcribe"] = result["runtime_python"]
            elif profile == "nemotron":
                role_settings = _role_options(config, role)
                custom = any(_configured_override(role_settings, key) and
                             _configured_override(role_settings, key) not in {"diarization", NEMOTRON_MODEL[0]}
                             for key in ("weights", "executable"))
                if custom:
                    result = {"status": "setup_required", "details": planned.get("details") or
                              ["Custom Nemotron paths were not overwritten; resolve their configured runtime or model path."]}
                else:
                    helper_called = True
                    result = _prepare_nemotron(effective_backend, role_progress)
                    if result.get("executable"): patch_roles[role]["executable"] = result["executable"]
                    if result.get("weights"): patch_roles[role]["weights"] = result["weights"]
            elif profile in {"kontur_punctuation", "kontur-punctuation"}:
                role_settings = (values.get("roles") or {}).get("punctuation", {})
                runtime_override = _runtime_python_config(config, "punctuation")
                helper_called = True
                result = _prepare_kontur(effective_backend, model_dir, cache_dir, runtime_root, runtime_override,
                                         role_settings.get("punctuation_model_dir") if isinstance(role_settings, Mapping) else None,
                                         role_progress)
                if result.get("runtime_python"): patch_roles[role]["runtime_python"] = result["runtime_python"]
                if result.get("model_dir"): patch_roles[role]["punctuation_model_dir"] = result["model_dir"]
            elif profile in {"e5", "multilingual-e5-small"}:
                helper_called = True
                result = _prepare_e5(model_dir, role_progress)
            else:
                result = {"status": "unsupported", "details": planned.get("details", [])}
        except Exception as exc:
            result = {"status": "setup_required", "details": [f"{type(exc).__name__}: {exc}"]}
        action = "reused" if planned.get("status") == "ready" else "prepared" if helper_called and result.get("status") == "ready" else "incomplete"
        before_missing = list(planned.get("missing_assets", []))
        after_missing = list(before_missing)
        if helper_called:
            try:
                after = _role_status(profile, config, model_dir, runtime_root, effective_backend or "")
                after_missing = list(after.get("missing_assets", []))
            except Exception:
                pass
        for name in completed_transfers:
            if not any(Path(missing).name == name for missing in after_missing):
                downloaded_files.add(name)
        explicit_downloads = result.get("downloaded_files")
        if explicit_downloads:
            downloaded_files.update(map(str, explicit_downloads))
        if helper_called and result.get("status") == "ready":
            downloaded_files.update(download_attempts)
        if action == "reused":
            assets_downloaded = False
        elif downloaded_files:
            assets_downloaded = True
        elif not before_missing:
            assets_downloaded = False
        else:
            assets_downloaded = None
        report = {**planned, **result, "role": role, "profile": planned["profile"],
                  "model_info": dict(MODEL_INFO.get(profile, planned.get("model_info", {}))),
                  "setup_action": action, "assets_downloaded": assets_downloaded,
                  "downloaded_files": sorted(downloaded_files),
                  "assets_before": list(planned.get("paths", {}).get("weights", [])) if isinstance(planned.get("paths", {}).get("weights", []), list)
                  else [planned.get("paths", {}).get("weights")] if planned.get("paths", {}).get("weights") else [],
                  "missing_before": before_missing, "missing_after": after_missing}
        outputs.append(report)
        _emit(progress, profile, result.get("status", "setup_required"), **{k: v for k, v in result.items() if k != "status"})
    statuses = [row["status"] for row in outputs]
    selected_asr = initial.get("selected_asr", dict(MODEL_INFO["parakeet"], selection_reason="Default ASR profile."))
    setup_summary = {"selected_asr": selected_asr["name"],
                     "selection_reason": selected_asr["selection_reason"],
                     "roles": [{"role": row["role"], "model": row.get("model_info", {}).get("name", row["profile"]),
                               "setup_action": row["setup_action"], "status": row["status"]}
                              for row in outputs]}
    return {"status": "ready" if statuses and all(status == "ready" for status in statuses) else "setup_required",
            "profiles": selected, "roles": outputs, "setup_summary": setup_summary,
            "selected_asr": selected_asr, "model_catalog": initial.get("model_catalog", []),
            "config_patch": {**initial["config_patch"], "roles": patch_roles},
            "state_paths": initial["state_paths"]}
