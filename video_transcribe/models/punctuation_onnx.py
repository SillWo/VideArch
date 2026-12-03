"""ONNX Runtime inference for the same Kontur token-classification weights."""
from __future__ import annotations

import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

_LAST_PROVIDER_PROOF = {}


def _model_dir(value=None):
    if value:
        return Path(value)
    from services.model_paths import HF_HUB_CACHE
    # Existing setup downloads the pinned repository into the standard hub cache.
    candidates = list(Path(HF_HUB_CACHE).glob("models--kontur-ai--sbert_punc_case_ru/snapshots/*"))
    return candidates[0] if candidates else Path()


def available_provider(requested=None):
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception:
        return None
    if requested:
        candidates = {"directml": "DmlExecutionProvider", "migraphx": "MIGraphXExecutionProvider",
                      "migraphexecutionprovider": "MIGraphXExecutionProvider",
                      "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
        provider = candidates.get(str(requested).lower(), str(requested))
        return provider if provider in providers and provider != "CPUExecutionProvider" else None
    if os.name == "nt" and "DmlExecutionProvider" in providers:
        return "DmlExecutionProvider"
    if "MIGraphXExecutionProvider" in providers:
        return "MIGraphXExecutionProvider"
    if "CUDAExecutionProvider" in providers:
        return "CUDAExecutionProvider"
    return None


def _punctuate(text, ids, id2label):
    labels = [id2label.get(str(x), "O") for x in ids]
    punctuation = {"PERIOD": ".", "COMMA": ",", "QUESTION": "?"}
    out = []
    for token, label in zip(text, labels):
        if label == "O":
            out.append(token)
            continue
        try:
            case, punc = label.rsplit("_", 1)
        except ValueError:
            out.append(token)
            continue
        protected = _is_protected_literal(token)
        if not protected and case == "UPPER": token = token.capitalize()
        elif not protected and case == "UPPER_TOTAL": token = token.upper()
        out.append(token + punctuation.get(punc, ""))
    return " ".join(out)


def _is_protected_literal(token: str) -> bool:
    """Keep numeric literals, acronyms and identifiers intact during casing."""
    value = token.strip(".,;:!?()[]{}\"'“”‘’")
    if any(char.isdigit() for char in value):
        return True
    if re.fullmatch(r"[A-Z]{2,}", value):
        return True
    return bool(re.fullmatch(r"[A-Za-z0-9]+(?:[.+/#-][A-Za-z0-9]+)+|[A-Za-z0-9]+\+{1,2}", value))


def punctuation_input(text: str) -> str:
    """Strip ordinary source punctuation while preserving semantic literals."""
    words = []
    for token in text.split():
        if _is_protected_literal(token):
            words.append(token)
        else:
            words.extend(part.lower() for part in re.sub(r"[^\w\s]", " ", token, flags=re.UNICODE).split())
    return " ".join(words)


def _split_long_batches(words, tokenizer):
    # Match SbertPuncCase's recursive split at its 512-token limit.
    def split(batch):
        if len(tokenizer.encode(" ".join(word.lower() for word in batch)).ids) <= 512:
            return [batch]
        if len(batch) <= 1:
            from .registry import StageUnavailable
            raise StageUnavailable("punctuation", "input_too_long",
                                   "A single input word exceeds Kontur's 512-token limit.",
                                   cpu_approval_required=False)
        middle = len(batch) // 2
        return split(batch[:middle]) + split(batch[middle:])
    return split(words)


def run_punctuation_onnx(text, *, device, model_dir=None, profile_dir=None):
    import numpy as np
    import onnxruntime as ort
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("tokenizers package is required for ONNX punctuation") from exc
    folder = _model_dir(model_dir)
    model_path, tokenizer_path = folder / "model.onnx", folder / "tokenizer.json"
    if not (folder / ".ready.json").is_file() or not model_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(f"Kontur ONNX export is missing under {folder}; run the model export step first")
    if device not in ort.get_available_providers():
        raise RuntimeError(f"Requested ONNX provider {device} is unavailable")
    runtime, tokenizer = _cached_runtime(str(model_path), str(tokenizer_path), device, profile_dir)
    session = runtime["session"]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    id2label = config.get("id2label", {})
    # Keep source spellings for reconstruction; normalize only the model input.
    words = text.strip().split()
    if not words:
        return ""
    batches = _split_long_batches(words, tokenizer)
    restored = []
    for batch in batches:
        encoded = tokenizer.encode(" ".join(word.lower() for word in batch))
        ids = encoded.ids
        # Match the model library: classify the first subword for each word ID.
        word_positions = []
        word_ids = encoded.word_ids
        for wi, word in enumerate(batch):
            position = next((j for j, word_id in enumerate(word_ids) if word_id == wi), None)
            if position is None: raise RuntimeError(f"Tokenizer failed to align input word {word!r}")
            word_positions.append(position)
        inputs = {"input_ids": np.asarray([ids], dtype=np.int64),
                  "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64)}
        if "token_type_ids" in {x.name for x in session.get_inputs()}:
            inputs["token_type_ids"] = np.asarray([encoded.type_ids], dtype=np.int64)
        try:
            logits = session.run(None, inputs)[0]
        except Exception:
            _cached_runtime.cache_clear()
            raise
        if not runtime.get("proof"):
            try:
                proof = _execution_proof(runtime, device, profile_dir)
            except Exception:
                _cached_runtime.cache_clear()
                raise
            runtime["proof"] = proof
            _LAST_PROVIDER_PROOF.update(proof)
        predicted = logits[0].argmax(axis=-1)
        restored.append(_punctuate(batch, [int(predicted[i]) for i in word_positions], id2label))
    return " ".join(restored)


@lru_cache(maxsize=8)
def _cached_runtime(model_path, tokenizer_path, provider, profile_dir=None):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    options = ort.SessionOptions()
    options.enable_profiling = True
    # Keep ORT's CPU EP available for legitimate shape/index ops. Runtime EP
    # fallback is disabled below so a failed GPU kernel cannot retry on CPU.
    profile_root = Path(profile_dir) if profile_dir else Path(tempfile.gettempdir()) / "video-transcribe-onnx-profile"
    profile_root.mkdir(parents=True, exist_ok=True)
    options.profile_file_prefix = str(profile_root / f"kontur-{provider}")
    if provider == "DmlExecutionProvider":
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
    session = ort.InferenceSession(model_path, sess_options=options, providers=[provider])
    if provider not in session.get_providers() or session.get_providers()[0] != provider:
        raise RuntimeError(f"ONNX Runtime did not activate requested provider {provider}: {session.get_providers()}")
    disable_fallback = getattr(session, "disable_fallback", None)
    if callable(disable_fallback):
        disable_fallback()
    runtime = {"session": session, "tokenizer": Tokenizer.from_file(tokenizer_path),
               "proof": None, "provider": provider}
    return runtime, runtime["tokenizer"]


_HEAVY_OPS = {"MatMul", "FusedMatMul", "Gemm", "LayerNormalization", "Softmax", "BiasGelu"}


def summarize_profile(events, provider):
    """Count actual execution providers for model-heavy ONNX kernels."""
    gpu_ops, cpu_ops = {}, {}
    for event in events:
        args = event.get("args") or {}
        op = args.get("op_name") or event.get("name", "").split("_")[0]
        is_migraphx_fused = provider == "MIGraphXExecutionProvider" and "migraphxkernel" in str(op).casefold()
        if op not in _HEAVY_OPS and not is_migraphx_fused:
            continue
        active = args.get("provider")
        counts = gpu_ops if active == provider else cpu_ops if active == "CPUExecutionProvider" else None
        if counts is not None:
            counts[op] = counts.get(op, 0) + 1
    return {"requested_provider": provider, "gpu_heavy_ops": gpu_ops,
            "cpu_heavy_ops": cpu_ops, "gpu_heavy_op_count": sum(gpu_ops.values()),
            "cpu_heavy_op_count": sum(cpu_ops.values()),
            "active_providers": sorted({(e.get("args") or {}).get("provider") for e in events
                                         if (e.get("args") or {}).get("provider")})}


def validate_profile(events, provider):
    proof = summarize_profile(events, provider)
    if provider != "CPUExecutionProvider" and proof["gpu_heavy_op_count"] <= 0:
        raise RuntimeError(f"ONNX profile contains no model-heavy operations on {provider}")
    if provider != "CPUExecutionProvider" and proof["cpu_heavy_op_count"]:
        raise RuntimeError(f"ONNX profile shows model-heavy operations on CPU: {proof['cpu_heavy_ops']}")
    return proof


def _execution_proof(runtime, provider, profile_dir=None):
    session = runtime["session"]
    path = session.end_profiling()
    try:
        events = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"ONNX Runtime did not produce an execution profile: {exc}") from exc
    proof = validate_profile(events, provider)
    # Preserve the measured profile next to writable task data, never in the
    # immutable model snapshot. Keep metrics in execution even if file is removed.
    if profile_dir:
        destination = Path(profile_dir)
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"kontur-{provider}-profile.json"
        os.replace(path, target)
        proof["profile_path"] = str(target)
    else:
        Path(path).unlink(missing_ok=True)
    proof["active_session_providers"] = session.get_providers()
    return proof


def provider_proof():
    return dict(_LAST_PROVIDER_PROOF)


def reset_provider_proof():
    _LAST_PROVIDER_PROOF.clear()
