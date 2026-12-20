"""Offline, lazy GigaAM v4 CTC adapter."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import wave
import warnings
from pathlib import Path

from .registry import StageUnavailable


def _require_gpu(stage, device, available):
    if device == "cuda" and not available:
        raise StageUnavailable(stage, "device_unavailable", "CUDA is unavailable.")


def _clip_token(token, duration):
    if token["start"] >= duration:
        return None
    return {**token, "end": min(float(token["end"]), duration)}


def _rope_apply(att, inner):
    """Resolve apply_rope only from the already-loaded model's module."""
    for obj in (att, inner):
        module = sys.modules.get(type(obj).__module__)
        if module is not None and hasattr(module, "apply_rope"):
            return module.apply_rope
    raise RuntimeError("Loaded GigaAM module does not expose apply_rope")


def dense30(inner, features, feature_lengths):
    """Dense 30 second GigaAM encoder pass validated on DirectML."""
    import torch
    import torch.nn.functional as F

    enc = inner.encoder
    if (
        tuple(features.shape) != (1, 64, 2999)
        or feature_lengths.numel() != 1
        or int(feature_lengths[0]) != 2999
    ):
        raise ValueError(
            f"dense30 expects features [1,64,2999], got {tuple(features.shape)} / {feature_lengths}"
        )
    x = features.transpose(1, 2).contiguous().unsqueeze(1)
    for i, conv in enumerate((enc.encoder_embed.conv1, enc.encoder_embed.conv2, enc.encoder_embed.conv3)):
        if i == 0 and enc.causal_frontend:
            x = F.pad(x, (1, 1, 2, 0))
        x = F.conv2d(
            x.contiguous(), conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups
        )
        x = enc.encoder_embed.activation(x).contiguous()
    x = enc.encoder_embed.convnext(x).contiguous()
    x = enc.encoder_embed.out(x.transpose(1, 2).flatten(2)).contiguous()
    for ds, qdim, stack in zip(enc.downsampling_factor, enc.qdims, enc.encoder.encoders):
        x = x.reshape(1, x.shape[1] // ds, x.shape[-1] * ds).contiguous()
        table = next(v for key, v in enc.encoder.rope_bank.tables.items() if key.startswith(f"ed{qdim}_"))
        t = x.shape[1]
        cos = table.cos[:, :, :t, :].contiguous()
        sin = table.sin[:, :, :t, :].contiguous()
        residual = x
        x = stack.proj(x)
        bypass = stack.residual_scales[0] * x
        x = stack.input_scale * x
        for li, layer in enumerate(stack.layers):
            old = x
            qk = x
            x = x + layer.feed_forward1(x)
            att = layer.self_attn
            b, t, _ = qk.shape
            h = att.heads
            qd = att.qdim
            vd = att.vdim
            q, k = att.qk_in_proj(att.in_norm(qk)).chunk(2, -1)
            apply_rope = _rope_apply(att, inner)
            q, k = [apply_rope(z.reshape(b, t, h, qd).transpose(1, 2).contiguous(), cos, sin) for z in (q, k)]
            v, gi, go = att.vg_in_proj(x).chunk(3, -1)
            v = (v * gi.sigmoid()).reshape(b, t, h, vd).transpose(1, 2).contiguous()
            q = q.contiguous().reshape(b * h, t, qd)
            k = k.transpose(-1, -2).contiguous().reshape(b * h, qd, t)
            weights = F.softmax(torch.bmm(q, k) * (qd**-0.5), dim=-1)
            out = (
                torch.bmm(weights, v.reshape(b * h, t, vd))
                .reshape(b, h, t, vd)
                .transpose(1, 2)
                .reshape(b, t, h * vd)
            )
            x = x + att.out_proj(out * go.sigmoid())
            if layer.conv_module is not None:
                cm = layer.conv_module
                xx, gate = cm.in_proj(x).chunk(2, -1)
                mean = xx.mean(dim=1, keepdim=True) * cm.weighted_mean.weights
                yy = (
                    F.conv1d(
                        xx.transpose(1, 2).contiguous(),
                        cm.depthwise_conv.weight,
                        cm.depthwise_conv.bias,
                        padding=cm.context,
                        groups=xx.shape[-1],
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
                x = x + cm.out_proj((yy + mean) * gate.sigmoid())
            if layer.feed_forward2 is not None:
                x = x + layer.feed_forward2(x)
            x = layer.norm(old + 0.25 * (x - old))
            bypass = bypass + stack.residual_scales[li + 1] * x
        x = residual + stack.proj(bypass, transpose=True)
        x = x.reshape(1, -1, x.shape[-1] // ds).contiguous()
    x = enc.encoder.out_norm(x).transpose(1, 2).contiguous()
    if tuple(x.shape) != (1, 768, 750):
        raise RuntimeError(f"dense30 output shape {tuple(x.shape)}, expected (1,768,750)")
    return x, torch.tensor([750], dtype=torch.long)


def _cancel(stage, cancelled):
    if callable(cancelled) and cancelled():
        raise StageUnavailable(stage, "cancelled", "Stage cancelled.", cpu_approval_required=False)


def _audio(source, workdir, stage, cancelled):
    """Convert input to mono 16 kHz PCM in the stage workspace."""
    source = Path(source).expanduser().resolve()
    workdir = Path(workdir or ".").expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / "gigaam-input-16k-mono.wav"
    try:
        with wave.open(str(source), "rb") as wav:
            ready = wav.getnchannels() == 1 and wav.getframerate() == 16000 and wav.getsampwidth() == 2
    except (wave.Error, OSError):
        ready = False
    if ready:
        return source
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise StageUnavailable(
            stage,
            "dependency_missing",
            "FFmpeg is required to prepare GigaAM audio.",
            cpu_approval_required=False,
        )
    _cancel(stage, cancelled)
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(source),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=None,
        )
    except OSError as exc:
        raise StageUnavailable(stage, "source_invalid", str(exc), cpu_approval_required=False) from exc
    if proc.returncode:
        raise StageUnavailable(
            stage,
            "source_invalid",
            (proc.stderr or "FFmpeg could not decode the source.")[-1500:],
            cpu_approval_required=False,
        )
    return target


class GigaAMAdapter:
    """Run local GigaAM v4 E2E CTC with explicitly selected runtime device."""

    def __init__(self, profile):
        self.profile = profile

    def run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        options = options or {}
        cache = Path(options.get("cache_dir") or workdir or ".").expanduser().resolve() / "isolated-gigaam"
        old_env = {key: os.environ.get(key) for key in ("HF_HOME", "HF_MODULES_CACHE")}
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_MODULES_CACHE"] = str(cache / "modules")
        try:
            return self._run_stage(
                stage, source, workdir, options, input_data=input_data, progress=progress, cancelled=cancelled
            )
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _run_stage(self, stage, source, workdir, options, *, input_data=None, progress=None, cancelled=None):
        options = options or {}
        _cancel(stage, cancelled)
        requested = options.get("device", "gpu")
        backend = (
            options.get("backend")
            or self.profile.get("backend")
            or ("directml" if platform.system() == "Windows" else "cuda")
        )
        if requested == "cpu":
            device = "cpu"
        elif requested in {"gpu", "cuda", "directml"}:
            device = (
                ("directml" if requested == "directml" else backend)
                if requested in {"gpu", "directml"}
                else "cuda"
            )
            if device == "directml" and platform.system() != "Windows":
                raise StageUnavailable(stage, "device_unavailable", "DirectML is supported only on Windows.")
            if device not in {"directml", "cuda"}:
                raise StageUnavailable(stage, "device_unavailable", f"Unsupported GigaAM device {device!r}.")
        else:
            raise StageUnavailable(stage, "device_unavailable", f"Unsupported GigaAM device {requested!r}.")

        model_id = self.profile.get("model_id", "gigaam-v4-ctc")
        weight = self.profile.get("weights") or model_id
        if self.profile.get("weights") and str(weight) != model_id:
            directory = Path(weight).expanduser().resolve()
        else:
            root = Path(options.get("model_root")).expanduser() if options.get("model_root") else None
            if root is None:
                from services.model_paths import MODEL_STORAGE_ROOT

                root = MODEL_STORAGE_ROOT
            directory = (root / "asr" / "gigaam-v4-ctc").resolve()
        try:
            from .gigaam_assets import verify_snapshot

            if not verify_snapshot(directory):
                raise StageUnavailable(
                    stage,
                    "model_unavailable",
                    f"GigaAM snapshot is incomplete: {directory}",
                    cpu_approval_required=False,
                )
        except StageUnavailable:
            raise
        except Exception as exc:
            raise StageUnavailable(stage, "model_unavailable", str(exc), cpu_approval_required=False) from exc
        cache = Path(options.get("cache_dir") or workdir or ".").expanduser().resolve() / "isolated-gigaam"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "modules").mkdir(parents=True, exist_ok=True)
        audio = _audio(source, workdir, stage, cancelled)
        language = options.get("language")
        if language == "auto":
            language = None
        if language not in (None, "", "ru", "en"):
            raise StageUnavailable(
                stage,
                "configuration_invalid",
                f"Unsupported GigaAM language {language!r}; use ru, en, or automatic.",
                cpu_approval_required=False,
            )
        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise StageUnavailable(
                stage, "dependency_missing", str(exc), cpu_approval_required=False
            ) from exc
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "error",
                    message=r".*(fallback|fall back|not currently supported on the DML backend).*",
                    category=Warning,
                )
                model = AutoModel.from_pretrained(
                    str(directory), trust_remote_code=True, local_files_only=True, use_safetensors=True
                )
                model.eval()
            inner = model.model
            if device == "directml":
                import torch_directml

                selected = torch_directml.device(0)
                device_name = torch_directml.device_name(0).rstrip("\x00")
                # GigaAM's E2E graph is split deliberately, so validate the
                # encoder and CTC head after placement instead of trusting .to().
                inner.encoder.to(selected)
                inner.heads.to(selected)
                if next(inner.encoder.parameters()).device.type != "privateuseone":
                    raise RuntimeError("GigaAM encoder did not move to DirectML")
                if any(p.device.type != "privateuseone" for p in inner.heads["e2e"].parameters()):
                    raise RuntimeError("GigaAM E2E CTC head did not move to DirectML")
                effective = "directml"
            else:
                _require_gpu(stage, device, device != "cuda" or torch.cuda.is_available())
                device_name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
                inner.encoder.to(device)
                inner.heads.to(device)
                effective = device
        except StageUnavailable:
            raise
        except (ImportError, ModuleNotFoundError) as exc:
            raise StageUnavailable(
                stage, "dependency_missing", str(exc), cpu_approval_required=False
            ) from exc
        except Exception as exc:
            raise StageUnavailable(stage, "device_unavailable", str(exc)) from exc

        # A 30 second window bounds memory use; only real samples are decoded.
        rows = []
        vocab = inner.decodings["e2e"].tokenizer
        frame_shift = float(inner.encoder.frame_shift_ms) / 1000.0
        with wave.open(str(audio), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2:
                raise StageUnavailable(
                    stage,
                    "source_invalid",
                    "Prepared GigaAM audio is not PCM16 mono 16 kHz.",
                    cpu_approval_required=False,
                )
            total = wav.getnframes()
            duration = total / 16000
            offset = 0
            while offset < total:
                _cancel(stage, cancelled)
                count = min(30 * 16000, total - offset)
                raw = wav.readframes(count)
                samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div_(32768.0)
                real = samples.numel()
                if real < 30 * 16000:
                    samples = torch.nn.functional.pad(samples, (0, 30 * 16000 - real))
                try:
                    with warnings.catch_warnings(), torch.no_grad():
                        warnings.filterwarnings(
                            "error",
                            message=r".*(fallback|fall back|not currently supported on the DML backend).*",
                            category=Warning,
                        )
                        waveform = samples.unsqueeze(0)
                        lengths = torch.tensor([waveform.shape[-1]], dtype=torch.long)
                        features, feature_lengths = inner.preprocessor(waveform, lengths)
                        features = features.contiguous().to(selected if device == "directml" else device)
                        if device == "directml":
                            encoded, encoded_lengths = dense30(inner, features, feature_lengths)
                        else:
                            encoded, encoded_lengths = inner.encoder(features, feature_lengths.to(device))
                        logits = inner.heads["e2e"](encoded)
                        if device == "directml" and (
                            encoded.device.type != "privateuseone" or logits.device.type != "privateuseone"
                        ):
                            raise RuntimeError("GigaAM inference escaped DirectML")
                        cpu_logits = logits.detach().cpu()
                        if not torch.isfinite(cpu_logits).all():
                            raise RuntimeError("non-finite GigaAM CTC logits")
                        labels = cpu_logits.argmax(-1)[0, : int(encoded_lengths[0])].tolist()
                        decoded = inner.decodings["e2e"].decode_labels(
                            torch.tensor([labels], dtype=torch.long), encoded_lengths.detach().cpu()
                        )
                    text, token_ids, frames = decoded[0]
                    tokens = []
                    for token_id, frame in zip(token_ids, frames):
                        last = frame
                        while last + 1 < len(labels) and labels[last + 1] == token_id:
                            last += 1
                        piece = (
                            vocab.id_to_piece(token_id)
                            if hasattr(vocab, "id_to_piece")
                            else vocab.decode([token_id])
                        )
                        start = offset / 16000 + frame * frame_shift
                        end = offset / 16000 + (last + 1) * frame_shift
                        clipped = _clip_token({"text": piece, "start": start, "end": end}, duration)
                        if clipped is not None:
                            tokens.append(clipped)
                    words = _refine_words(tokens)
                    if words:
                        rows.append(
                            {
                                "id": f"block-{offset // (30 * 16000):05d}",
                                "start": words[0]["start"],
                                "end": words[-1]["end"],
                                "text": "".join(w["text"] for w in words).strip(),
                                "words": words,
                            }
                        )
                except StageUnavailable:
                    raise
                except Exception as exc:
                    raise StageUnavailable(stage, "device_unavailable", str(exc)) from exc
                offset += count
                if callable(progress):
                    progress({"stage": stage, "completed": offset, "total": total})
        runtime = {"python": sys.executable, "torch": getattr(torch, "__version__", None)}
        return {
            "segments": rows,
            "language": language or None,
            "duration_seconds": duration,
            "execution": {
                "requested": {
                    "device": requested,
                    "backend": options.get("backend", self.profile.get("backend")),
                },
                "effective": {"device": effective, "backend": effective, "device_name": device_name},
                "model": model_id,
                "runtime": runtime,
            },
        }


def _refine_words(tokens):
    """Port of the validated refine_words token grouping."""
    groups = []
    pending = ""
    for token in tokens:
        value = str(token.get("text", ""))
        if value.isspace():
            pending += value
        else:
            groups.append((pending, token))
            pending = ""
    runs = []
    for prefix, token in groups:
        if prefix or not runs:
            runs.append({"prefix": prefix, "tokens": [token]})
        else:
            runs[-1]["tokens"].append(token)
    words = []
    pending_prefix = ""
    for run in runs:
        chars = run["tokens"]
        value = "".join(str(t.get("text", "")) for t in chars)
        lexical = [t for t in chars if any(ch.isalnum() for ch in str(t.get("text", "")))]
        prefix = run["prefix"]
        if not lexical:
            if words:
                words[-1]["text"] += prefix + value
            else:
                pending_prefix += prefix + value
            continue
        start = float(lexical[0]["start"])
        end = float(lexical[-1]["end"])
        words.append({"text": pending_prefix + prefix + value, "start": start, "end": end})
        pending_prefix = ""
    return words
