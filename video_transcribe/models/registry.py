"""Configuration and dispatch for lazy, isolated inference stages."""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path


class StageUnavailable(RuntimeError):
    def __init__(self, stage: str, code: str, details: str, *, cpu_approval_required: bool = True):
        super().__init__(details)
        self.stage, self.code, self.details = stage, code, details
        self.cpu_approval_required = bool(cpu_approval_required)

    def as_dict(self):
        return {"stage": self.stage, "code": self.code, "details": self.details,
                "cpu_approval_required": self.cpu_approval_required}


# Values deliberately contain only declarative paths and IDs. No model/runtime
# modules are imported while listing or selecting a profile.
PROFILES = {
    "qwen": {"stage": "asr", "model_id": "qwen3-asr-1.7b", "adapter": "qwen",
             "weights": "Qwen3-ASR-1.7B-F16.gguf", "runtime_python": "native", "executable": None, "backend": "vulkan"},
    "parakeet": {"stage": "asr", "model_id": "parakeet-tdt-0.6b-v3", "adapter": "parakeet",
                 "weights": "parakeet-tdt-0.6b-v3", "runtime_python": "parakeet", "executable": None, "backend": "directml"},
    "whisper": {"stage": "asr", "model_id": "small", "adapter": "whisper", "weights": "small", "runtime_python": "legacy", "executable": None, "backend": "cuda"},
    "nemotron": {"stage": "diarization", "model_id": "nvidia/Nemotron-3-Diarization", "adapter": "nemotron",
                 "weights": "Nemotron-3-Diarization.q8_0.gguf", "runtime_python": "legacy", "executable": "diarization", "backend": "vulkan"},
    "kontur_punctuation": {"stage": "punctuation", "model_id": "kontur-ai/sbert_punc_case_ru", "adapter": "kontur_punctuation",
                            "weights": "kontur-ai/sbert_punc_case_ru", "runtime_python": "punctuation", "executable": None, "backend": "cuda"},
}


def _configuration(options):
    config = (options or {}).get("model_config") or {}
    if isinstance(config, (str, os.PathLike)):
        try:
            config = json.loads(Path(config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StageUnavailable("configuration", "configuration_invalid", str(exc), cpu_approval_required=False) from exc
    return config if isinstance(config, dict) else {}


def _profile(stage, options):
    config = _configuration(options)
    profiles = {**PROFILES, **config.get("profiles", {})}
    selected = (options or {}).get("profile") or {"asr": "parakeet", "diarization": "nemotron", "punctuation": "kontur_punctuation"}[stage]
    if selected not in profiles:
        raise StageUnavailable(stage, "model_unavailable", f"Unknown model profile: {selected}", cpu_approval_required=False)
    profile = {**profiles[selected]}
    if profile.get("stage") != stage:
        raise StageUnavailable(stage, "configuration_invalid", f"Profile {selected} is not for stage {stage}.", cpu_approval_required=False)
    # Per-profile compatible weight/model selection is configuration-only.
    profile.update(config.get("overrides", {}).get(selected, {}))
    profile.update((options or {}).get("profile_overrides", {}))
    profile["profile"] = selected
    return profile, config


def list_profiles(config=None):
    """Return declarative profiles without importing ML libraries."""
    options = {"model_config": config} if config is not None else {}
    cfg = _configuration(options)
    profiles = {**PROFILES, **cfg.get("profiles", {})}
    return {key: dict(value) for key, value in profiles.items()}


def _runtime(profile, options, role=None):
    options = options or {}
    configured = options.get("runtime_pythons") or options.get("runtime_python")
    profile_runtime = profile.get("runtime_python")
    value = None
    for candidate in (configured, profile_runtime):
        if isinstance(candidate, dict):
            value = candidate.get(role) if role else None
            if value is None: value = candidate.get(profile.get("stage"))
            if value is None and role == "transcribe": value = candidate.get("asr")
            if value is None: value = candidate.get("default")
        elif candidate is not None and candidate != "":
            value = candidate
        if value is not None:
            break
    if value is None and profile.get("stage") == "punctuation":
        value = "punctuation"
    if role == "aligner" and value is None:
        value = "aligner"
    if role in {"language-id", "devices"} and value is None:
        value = "native"
    if value in (None, "current"):
        return sys.executable
    if value == "legacy":
        return sys.executable
    from services.asr_resources import runtime_python
    if value in {"native", "parakeet", "aligner", "punctuation"}:
        backend = (options.get("runtime_backends") or {}).get(role) or options.get("backend") or options.get("device")
        if backend in (None, "gpu"):
            backend = profile.get("backend") or "cpu"
        if backend == "gpu":
            backend = profile.get("backend") or "cpu"
        if (profile.get("stage") == "asr" and profile.get("model_id") == "parakeet-tdt-0.6b-v3"
                and backend == "directml" and sys.platform.startswith("linux")):
            backend = "migraphx"
        if role == "aligner":
            backend = "cuda" if backend == "cuda" else "cpu"
            value = "aligner"
        elif role in {"language-id", "devices"}:
            value = "native"
            backend = "vulkan" if backend in {"directml", "migraphx", "vulkan"} else "cpu"
        if value == "punctuation":
            from services.model_paths import MODEL_STORAGE_ROOT
            runtime_root = Path(os.environ.get("VT_RUNTIME_ROOT", str(MODEL_STORAGE_ROOT.parent))).resolve()
            candidate = runtime_root / "asr-evaluation" / "punctuation-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            return str(candidate if candidate.is_file() else sys.executable)
        kind = "aligner" if value == "aligner" and backend == "cuda" else value
        resolved = runtime_python(kind, backend if kind != "aligner" else "cuda")
        return str(resolved)
    return str(value)


def _call_adapter(profile, stage, source, workdir, options, input_data, progress, cancelled):
    try:
        if (options or {}).get("model_root"):
            os.environ["VT_MODEL_ROOT"] = str(Path(options["model_root"]).expanduser().resolve())
        if (options or {}).get("runtime_root"):
            os.environ["VT_RUNTIME_ROOT"] = str(Path(options["runtime_root"]).expanduser().resolve())
        from . import adapters
        adapter = profile.get("adapter")
        adapter_path = profile.get("adapter_import")
        if adapter_path:
            module, _, attr = adapter_path.partition(":")
            factory = getattr(importlib.import_module(module), attr or "create_adapter")
            instance = factory(profile)
        else:
            instance = adapters.create_adapter(adapter, profile)
        if callable(progress): progress({"stage": stage, "state": "started"})
        result = instance.run_stage(stage, source, workdir, options, input_data=input_data,
                                    progress=progress, cancelled=cancelled)
        result.setdefault("execution", {})
        result["execution"].setdefault("requested", {"backend": (options or {}).get("backend", profile.get("backend")),
                                                       "device": (options or {}).get("device", "gpu")})
        result["execution"].setdefault("effective", {"backend": profile.get("backend"), "device": (options or {}).get("device", "gpu")})
        result["execution"].setdefault("model", profile.get("model_id"))
        result["execution"].setdefault("runtime", _runtime(profile, options))
        if callable(progress): progress({"stage": stage, "state": "completed"})
        return result
    except StageUnavailable:
        raise
    except Exception as exc:
        legacy_code = getattr(exc, "code", None)
        if legacy_code in {"model_unavailable", "dependency_missing", "configuration_invalid", "model_download_failed", "diarization_failed", "cancelled"}:
            code, approval = legacy_code, False
        elif isinstance(exc, (ImportError, ModuleNotFoundError)):
            code, approval = "dependency_missing", False
        elif isinstance(exc, FileNotFoundError):
            code, approval = "model_unavailable", False
        else:
            code, approval = "device_unavailable", True
        raise StageUnavailable(stage, code, f"{type(exc).__name__}: {exc}", cpu_approval_required=approval) from exc


def run_stage(stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
    if stage not in {"asr", "diarization", "punctuation"}:
        raise StageUnavailable(str(stage), "stage_unsupported", f"Unsupported stage: {stage}", cpu_approval_required=False)
    options = dict(options or {})
    # Storage settings must be in the environment before runtime/resource modules
    # are imported and before a selected child Python starts.
    for option, variable in (("model_root", "VT_MODEL_ROOT"), ("runtime_root", "VT_RUNTIME_ROOT")):
        if options.get(option):
            os.environ[variable] = str(Path(options[option]).expanduser().resolve())
    profile, _config = _profile(stage, options or {})
    if (stage == "asr" and profile.get("model_id") == "parakeet-tdt-0.6b-v3"
            and sys.platform.startswith("linux")):
        backend = options.get("backend") or profile.get("backend")
        if backend == "directml":
            profile["backend"] = "migraphx"
            options["backend"] = "migraphx"
    if stage == "asr":
        roles = ("transcribe", "aligner", "language-id", "devices")
        resolved_roles = {role: _runtime(profile, options, role) for role in roles}
        python = resolved_roles["transcribe"]
        options["_resolved_runtime_pythons"] = resolved_roles
    else:
        python = _runtime(profile, options)
    options["_resolved_runtime_python"] = str(python)
    if Path(python).resolve() != Path(sys.executable).resolve():
        from .worker import invoke_worker
        if callable(progress): progress({"stage": stage, "state": "started"})
        result = invoke_worker(python, stage, source, workdir, options or {}, input_data=input_data,
                               progress=progress, cancelled=cancelled)
        if callable(progress): progress({"stage": stage, "state": "completed"})
        return result
    return _call_adapter(profile, stage, source, workdir, options or {}, input_data, progress, cancelled)
