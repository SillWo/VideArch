"""Small lazy adapters over the application's existing inference implementations."""
from __future__ import annotations

import sys
import platform
from pathlib import Path

from .registry import StageUnavailable


def _cancelled(cancelled):
    if callable(cancelled) and cancelled():
        raise StageUnavailable("inference", "cancelled", "Stage cancelled.", cpu_approval_required=False)


def _segments(rows):
    result = []
    for i, row in enumerate(rows or []):
        # Keep caller metadata intact; adapters that transform punctuation may
        # change text while preserving attribution and relation evidence.
        normalized = dict(row)
        normalized.setdefault("id", str(i))
        normalized.setdefault("start", None)
        normalized.setdefault("end", None)
        normalized["text"] = str(row.get("text", ""))
        normalized.setdefault("speaker", None)
        result.append(normalized)
    return result


class Adapter:
    def __init__(self, profile): self.profile = profile


class AsrAdapter(Adapter):
    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        _cancelled(cancelled)
        model_id = self.profile["model_id"]
        requested_device = (options or {}).get("device", "gpu")
        device = requested_device
        if device == "gpu":
            device = (options or {}).get("backend") or self.profile.get("backend")
            if device == "directml" and platform.system() == "Linux":
                device = "migraphx"
            if model_id == "small" and platform.system() == "Windows" and device == "cuda" and not (options or {}).get("backend"):
                # The Vulkan whisper.cpp path supports the AMD/Intel Windows GPU
                # route; select it when prepared, without an inference retry.
                from services.runtime_devices import get_device_details
                vulkan = next((row for row in get_device_details() if row.get("id") == "vulkan"), None)
                if vulkan and vulkan.get("available"):
                    device = "vulkan"
        if device not in {"cpu", "cuda", "vulkan", "directml", "migraphx"}:
            raise StageUnavailable(stage, "device_unavailable", f"Unsupported requested device {device!r}.")
        if model_id in {"qwen3-asr-1.7b", "parakeet-tdt-0.6b-v3"}:
            if self.profile.get("executable"):
                raise StageUnavailable(stage, "configuration_invalid", "This ASR adapter does not accept a custom executable; configure runtime_python instead.", cpu_approval_required=False)
            if device == "migraphx" and model_id != "parakeet-tdt-0.6b-v3":
                raise StageUnavailable(stage, "device_unavailable", "Qwen GGUF uses the Vulkan native runtime; MIGraphX is available for Parakeet ONNX only.")
            weight = self.profile.get("weights")
            expected_weight = {"qwen3-asr-1.7b": "Qwen3-ASR-1.7B-F16.gguf",
                               "parakeet-tdt-0.6b-v3": "parakeet-tdt-0.6b-v3"}[model_id]
            weight_path = Path(weight).expanduser() if weight and weight != expected_weight else None
            if weight_path is not None:
                if model_id == "qwen3-asr-1.7b":
                    model_path_override = str(weight_path.resolve())
                    model_dir_override = None
                else:
                    model_path_override = None
                    model_dir_override = str(weight_path.resolve())
            else:
                model_path_override = None
                model_dir_override = None
            from services.asr_engine import NewAsrModel
            native_device = "directml" if device == "directml" else device
            def on_progress(event):
                _cancelled(cancelled)
                if callable(progress): progress(event)
            model = NewAsrModel(model_id, native_device, progress=on_progress if progress or cancelled else None,
                                allow_cpu_fallback=(device == "cpu"),
                                verify_gpu=(device != "cpu"),
                                model_path_override=model_path_override,
                                model_dir_override=model_dir_override,
                                language_model_override=self.profile.get("language_model"),
                                aligner_dir_override=self.profile.get("aligner_dir"),
                                runtime_pythons_override=(options or {}).get("_resolved_runtime_pythons"),
                                runtime_python_override=(options or {}).get("runtime_python_override") or
                                                         (options or {}).get("_resolved_runtime_python"))
            segments, stats = model.transcribe(str(source), language=(options or {}).get("language"),
                                                word_timestamps=bool((options or {}).get("word_timestamps")))
            rows = [{"start": item.start, "end": item.end, "text": item.text,
                     "words": item.words} for item in segments]
            return {"segments": _segments(rows), "language": stats.language,
                    "duration_seconds": stats.duration,
                    "execution": {"requested": {"device": requested_device, "backend": (options or {}).get("backend", self.profile.get("backend"))},
                                  "effective": {"device": model.effective_device, "backend": model.effective_backend},
                                  "model": model_id, "runtime": (options or {}).get("runtime_python_override") or
                                  (options or {}).get("_resolved_runtime_python") or sys.executable,
                                  "diagnostics": model.diagnostics}}
        if model_id == "whisper-cpp" or device == "vulkan":
            from services.whisper_cpp import WhisperCppModel
            def on_whisper_progress(event):
                _cancelled(cancelled)
                if callable(progress): progress(event)
            model_path = self.profile.get("model_path")
            model_name = self.profile.get("weights") or "small"
            if model_path is None and model_name not in {"tiny", "tiny.en", "base", "base.en", "small", "small.en",
                                                          "medium", "medium.en", "large", "large-v1", "large-v2",
                                                          "large-v3", "large-v3-turbo"}:
                model_path, model_name = str(Path(model_name).expanduser().resolve()), "small"
            model = WhisperCppModel(model_name, progress=progress,
                                    model_path=model_path,
                                    executable=self.profile.get("executable_path") or self.profile.get("executable"),
                                    transcription_progress=on_whisper_progress if progress or cancelled else None)
            native, stats = model.transcribe(str(source), language=(options or {}).get("language"),
                                              word_timestamps=bool((options or {}).get("word_timestamps")))
            rows = [{"start": x.start, "end": x.end, "text": x.text, "words": x.words} for x in native]
            return {"segments": _segments(rows), "language": stats.language,
                    "duration_seconds": None,
                "execution": {"requested": {"device": requested_device, "backend": (options or {}).get("backend", self.profile.get("backend"))},
                                  "effective": {"device": "vulkan", "backend": "whisper.cpp Vulkan"},
                                  "model": self.profile.get("model_id"), "runtime": model.executable}}
        if self.profile.get("executable"):
            raise StageUnavailable(stage, "configuration_invalid", "faster-whisper does not use a custom executable; configure runtime_python instead.", cpu_approval_required=False)
        if device not in {"cuda", "cpu"}:
            raise StageUnavailable(stage, "device_unavailable", f"Whisper profile does not support {device}.")
        # faster-whisper's documented constructor and transcribe API. Load only
        # inside the selected adapter, in the profile's Python runtime.
        from faster_whisper import WhisperModel
        weights = self.profile.get("weights") or model_id
        model = WhisperModel(weights, device=device, compute_type="float16" if device == "cuda" else "int8")
        native, info = model.transcribe(str(source), language=(options or {}).get("language"),
                                        beam_size=int((options or {}).get("beam_size", 5)),
                                        word_timestamps=bool((options or {}).get("word_timestamps")))
        rows = []
        for item in native:
            rows.append({"start": item.start, "end": item.end, "text": item.text.strip(),
                         "words": ([{"text": w.word, "start": w.start, "end": w.end} for w in item.words]
                                   if getattr(item, "words", None) else None)})
        return {"segments": _segments(rows), "language": getattr(info, "language", None),
                "duration_seconds": getattr(info, "duration", None),
                "execution": {"requested": {"device": requested_device, "backend": (options or {}).get("backend", self.profile.get("backend"))},
                "effective": {"device": device, "backend": f"faster-whisper {device.upper()}"},
                              "model": self.profile.get("model_id"), "runtime": sys.executable}}


class NemotronAdapter(Adapter):
    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        _cancelled(cancelled)
        options = options or {}
        voice_model = options.get("wespeaker_model")
        if options.get("output_kind") == "voice_vectors" and voice_model:
            from .voice_adapter import run_voice_vectors
            return run_voice_vectors(stage, source, input_data or {}, voice_model, options, cancelled)
        weight = self.profile.get("weights")
        executable = self.profile.get("executable")
        custom_model = Path(weight).expanduser() if weight else None
        custom_executable = Path(executable).expanduser() if executable else None
        if custom_model is not None and custom_model.name == weight and weight == "Nemotron-3-Diarization.q8_0.gguf":
            custom_model = None
        if custom_executable is not None and executable == "diarization":
            custom_executable = None
        if custom_model is not None and not custom_model.is_file():
            raise StageUnavailable(stage, "model_unavailable", f"Configured Nemotron model file does not exist: {custom_model}", cpu_approval_required=False)
        if custom_executable is not None and not custom_executable.is_file():
            raise StageUnavailable(stage, "dependency_missing", f"Configured Nemotron executable does not exist: {custom_executable}", cpu_approval_required=False)
        from services.diarization import assign_speakers, run_diarization
        interval_mode = options.get("output_kind") == "intervals"
        device = (options or {}).get("device", "gpu")
        if device in {"gpu", "cuda", "vulkan"}:
            from services.diarization_runtime import diarization_options, resolve_diarization_device
            requested = (options or {}).get("device_id")
            expected_backend = (options or {}).get("backend") or (device if device in {"cuda", "vulkan"} else self.profile.get("backend"))
            if custom_executable is not None:
                interval_requested = requested
                selected = resolve_diarization_device(interval_requested or "auto", model_path=custom_model,
                                                      executable_override=custom_executable,
                                                      backend=expected_backend)
                if interval_mode and selected.get("backend") == "cpu":
                    raise StageUnavailable(stage, "device_unavailable", "Nemotron did not resolve to a GPU device.")
            elif requested:
                selected = resolve_diarization_device(requested, model_path=custom_model)
            elif device == "gpu" and expected_backend:
                choices = diarization_options().get("devices", [])
                match = next((row for row in choices if row.get("backend") == expected_backend and row.get("available")), None)
                if not match:
                    raise StageUnavailable(stage, "device_unavailable", f"Nemotron {expected_backend} GPU is unavailable.")
                selected = resolve_diarization_device(match["id"], model_path=custom_model)
            elif interval_mode:
                choices = diarization_options().get("devices", [])
                match = next((row for row in choices if row.get("backend") == expected_backend and row.get("available")), None)
                if not match:
                    raise StageUnavailable(stage, "device_unavailable", f"Nemotron {expected_backend} GPU is unavailable.")
                selected = resolve_diarization_device(match["id"], model_path=custom_model)
            else:
                selected = resolve_diarization_device("auto", model_path=custom_model)
            if selected.get("backend") == "cpu" or (expected_backend in {"cuda", "vulkan"} and selected.get("backend") != expected_backend):
                raise StageUnavailable(stage, "device_unavailable", "Nemotron did not resolve to the requested GPU backend.")
            requested = selected["id"]
        else:
            from services.diarization_runtime import resolve_diarization_device
            selected = resolve_diarization_device("cpu", model_path=custom_model,
                                                  executable_override=custom_executable,
                                                  backend="cpu")
            requested = selected["id"]
        if device not in {"gpu", "cpu", "cuda", "vulkan"}:
            raise StageUnavailable(stage, "device_unavailable", f"Unsupported Nemotron device {device}.")
        # This contract is deliberately independent of ASR and turn assembly.
        if interval_mode:
            from services.diarization import _run_diarization_device
            from services.diarization_runtime import resolve_diarization_model
            model_resolver = (lambda: custom_model.resolve()) if custom_model is not None else resolve_diarization_model
            if custom_executable is not None:
                selected = {**selected, "executable": str(custom_executable.resolve())}
            if voice_model:
                from video_transcribe.diarization.windows import run_windows
                def infer(path):
                    _cancelled(cancelled)
                    return _run_diarization_device(path, selected, model_resolver,
                                                   cancelled=cancelled, full_attention=True)["intervals"]
                try:
                    windows = run_windows(source, workdir, infer, cancelled=cancelled, progress=progress)
                except InterruptedError as exc:
                    raise StageUnavailable(stage, "cancelled", str(exc), cpu_approval_required=False) from exc
                effective = selected
            else:
                result = _run_diarization_device(str(Path(source).expanduser().resolve()), selected,
                                                 model_resolver, cancelled=cancelled)
                effective = result.get("effectiveDevice", {})
            from services.diarization_runtime import MODEL_REVISION, VERSION as runtime_version
            execution = {"model": self.profile.get("model_id"), "runtime": selected.get("executable"),
                         "requested": {"device": device, "device_id": selected.get("id"),
                                       "backend": (options or {}).get("backend", self.profile.get("backend"))},
                         "effective": {"device": effective.get("id"), "backend": effective.get("backend")},
                         "profile": (options or {}).get("profile"),
                         "model_revision": MODEL_REVISION if custom_model is None else None,
                         "weights": str(custom_model) if custom_model is not None else weight,
                         "runtime_version": runtime_version}
            if voice_model:
                execution.update({"window_speaker_limit": 8, "window_seconds": 90, "full_attention": True})
                return {"windows": windows, "execution": execution, "schema_version": 3}
            execution["speaker_limit"] = 8
            return {"intervals": result["intervals"], "execution": execution, "schema_version": 2}
        segments = _segments((input_data or {}).get("segments", []))
        from services.asr_engine import _prepare_audio
        workspace = Path(workdir or ".").resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        audio = _prepare_audio(Path(source).expanduser().resolve(), workspace)
        from services.diarization_runtime import resolve_diarization_model
        model_resolver = (lambda: custom_model.resolve()) if custom_model is not None else resolve_diarization_model
        if custom_executable is not None:
            selected = {**selected, "executable": str(custom_executable.resolve())}
            requested = selected["id"]
        if custom_model is not None or custom_executable is not None:
            from services.diarization import _run_diarization_device
            result = _run_diarization_device(str(audio), selected, model_resolver)
        else:
            result = run_diarization(str(audio), requested_device=requested)
        turns = assign_speakers(segments, result["intervals"])
        updated = []
        if not turns:
            updated = [dict(segment) for segment in segments]
        else:
            id_counts = {}
            for index, turn in enumerate(turns):
                midpoint = ((turn.get("start") or 0) + (turn.get("end") or 0)) / 2
                source_segment = next((s for s in segments if s.get("start") is not None and s.get("end") is not None
                                       and s["start"] <= midpoint <= s["end"]), None)
                ids = turn.get("speakerIds", [])
                source_id = (source_segment or {}).get("id", f"turn-{index}")
                occurrence = id_counts.get(source_id, 0)
                id_counts[source_id] = occurrence + 1
                row = {"id": source_id if occurrence == 0 else f"{source_id}:turn-{occurrence}",
                                "start": turn.get("start"), "end": turn.get("end"), "text": turn.get("text", ""),
                                "speaker": f"speaker_{ids[0]}" if len(ids) == 1 else None,
                                "speaker_ids": ids}
                turn_start, turn_end = turn.get("start"), turn.get("end")
                row["words"] = [word for segment in segments for word in segment.get("words", [])
                                if turn_start is not None and turn_end is not None
                                and word.get("start") is not None and word.get("end") is not None
                                and turn_start <= (float(word["start"]) + float(word["end"])) / 2 < turn_end]
                if not row["words"]: row.pop("words")
                updated.append(row)
        effective = result.get("effectiveDevice", {})
        return {"segments": updated, "execution": {"requested": {"device": device, "backend": self.profile.get("backend")},
                "effective": {"device": effective.get("id"), "backend": effective.get("backend")},
                "model": self.profile.get("model_id"), "runtime": (selected or {}).get("executable")}}


class KonturPunctuationAdapter(Adapter):
    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        _cancelled(cancelled)
        rows = _segments((input_data or {}).get("segments", []))
        device = (options or {}).get("device", "gpu")
        if device == "gpu":
            # Prefer ONNX Runtime: AMD DirectML on Windows and MIGraphX on Linux;
            # CUDA remains a valid NVIDIA route. Import only in selected stage.
            from .punctuation_onnx import available_provider, punctuation_input, provider_proof, reset_provider_proof, run_punctuation_onnx
            reset_provider_proof()
            provider = available_provider((options or {}).get("backend"))
            if not (options or {}).get("backend"):
                provider = available_provider()
            if provider is None:
                raise StageUnavailable(stage, "device_unavailable", "No supported GPU provider for Kontur punctuation.")
            profile_dir = Path(workdir or ".").resolve() / ".tmp" / "model-profiles"
            for index, row in enumerate(rows):
                _cancelled(cancelled)
                normalized = punctuation_input(row["text"]).strip()
                row["text"] = run_punctuation_onnx(normalized, device=provider,
                                                   model_dir=(options or {}).get("punctuation_model_dir"),
                                                   profile_dir=profile_dir)
                if progress: progress({"stage": stage, "completed": index + 1, "total": len(rows)})
            effective = provider
            proof = provider_proof()
        elif device == "cpu":
            from .punctuation_onnx import punctuation_input, provider_proof, reset_provider_proof, run_punctuation_onnx
            reset_provider_proof()
            profile_dir = Path(workdir or ".").resolve() / ".tmp" / "model-profiles"
            for row in rows:
                normalized = punctuation_input(row["text"]).strip()
                row["text"] = run_punctuation_onnx(normalized, device="CPUExecutionProvider",
                                                   model_dir=(options or {}).get("punctuation_model_dir"),
                                                   profile_dir=profile_dir)
            effective = "CPUExecutionProvider"
            proof = provider_proof()
        else:
            raise StageUnavailable(stage, "device_unavailable", f"Unsupported punctuation device {device}.")
        return {"segments": rows, "execution": {"requested": {"device": device},
                "effective": {"device": effective, "backend": effective},
                "model": self.profile.get("model_id"), "runtime": (options or {}).get("runtime_python_override") or
                (options or {}).get("_resolved_runtime_python") or sys.executable,
                "provider_proof": proof}}


def create_adapter(adapter, profile):
    table = {"qwen": AsrAdapter, "parakeet": AsrAdapter, "whisper": AsrAdapter,
             "nemotron": NemotronAdapter, "kontur_punctuation": KonturPunctuationAdapter}
    try:
        return table[adapter](profile)
    except KeyError as exc:
        raise ValueError(f"Unknown adapter: {adapter}") from exc
