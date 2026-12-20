"""Fail-closed adapter for local WeSpeaker voice vectors."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path

from .registry import StageUnavailable

WE_SPEAKER_SHA256 = "4c15c6be4235318d092c9d347e00c68ba476136d6172f675f76ad6b0c2661f01"


def run_voice_vectors(stage, source, input_data, model_path, options, cancelled=None):
    model = Path(model_path).expanduser()
    if not model.is_file():
        raise StageUnavailable(
            stage,
            "model_unavailable",
            f"WeSpeaker model file does not exist: {model}",
            cpu_approval_required=False,
        )
    try:
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
    except OSError as exc:
        raise StageUnavailable(
            stage, "model_unavailable", str(exc), cpu_approval_required=False
        ) from exc
    if digest.lower() != WE_SPEAKER_SHA256:
        raise StageUnavailable(
            stage,
            "configuration_invalid",
            "WeSpeaker model SHA256 does not match the approved model.",
            cpu_approval_required=False,
        )
    requested = options.get("wespeaker_provider")
    default_provider = (
        "DmlExecutionProvider"
        if platform.system() == "Windows"
        else "CUDAExecutionProvider"
    )
    provider = (
        "CPUExecutionProvider"
        if options.get("device") == "cpu"
        else (requested or default_provider)
    )
    if (
        provider not in {"DmlExecutionProvider", "CUDAExecutionProvider"}
        and options.get("device") != "cpu"
    ):
        raise StageUnavailable(
            stage,
            "configuration_invalid",
            "WeSpeaker provider must be DmlExecutionProvider or CUDAExecutionProvider.",
            cpu_approval_required=False,
        )
    device_id = options.get("wespeaker_device_id", 0)
    try:
        spans = (input_data or {}).get("spans", {})
        normalized = {int(key): value for key, value in spans.items()}
        from video_transcribe.diarization.wespeaker import extract_vectors

        vectors = extract_vectors(
            source,
            normalized,
            str(model.resolve()),
            provider=provider,
            device_id=device_id,
            cancelled=cancelled,
        )
    except InterruptedError as exc:
        raise StageUnavailable(
            stage, "cancelled", str(exc), cpu_approval_required=False
        ) from exc
    except StageUnavailable:
        raise
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise StageUnavailable(
            stage, "configuration_invalid", str(exc), cpu_approval_required=False
        ) from exc
    return {
        "vectors": vectors,
        "execution": {
            "model": "WeSpeaker ResNet34-LM",
            "provider": provider,
            "requested": {"backend": "cpu" if options.get("device") == "cpu" else ("directml" if provider == "DmlExecutionProvider" else "cuda")},
            "effective": {"backend": "cpu" if provider == "CPUExecutionProvider" else ("directml" if provider == "DmlExecutionProvider" else "cuda")},
            "device_id": device_id,
            "sha256": digest,
        },
    }
