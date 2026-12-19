"""Shared, resumable speech stages for recordings and composite audio."""

from __future__ import annotations

import hashlib
import json
from .models.registry import _configuration, PROFILES

from .archive import _atomic, _read


def _fp(source_sha, stage, options, upstream=None, version=None):
    raw = json.dumps(
        [source_sha, stage, options, upstream, version], sort_keys=True, default=str
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def run_speech(
    archive,
    recording_id,
    audio_path,
    options,
    *,
    source_sha,
    parts=None,
    stage_runner=None,
    progress=None,
    cancelled=None,
    preliminary=False,
) -> dict:
    """Run/reuse ASR, voice activity, attribution and punctuation checkpoints.

    ``audio_path=None`` is valid when the needed compatible checkpoints exist.
    """
    from .config import resolve_config
    from . import pipeline

    options = dict(options or {})
    config = resolve_config(
        archive.root,
        options.get("config_file"),
        options.get("_runtime_config", {}).get("values")
        if isinstance(options.get("_runtime_config"), dict)
        else None,
    )
    root = archive.directory(recording_id) / "work" / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    emit = progress or (lambda _: None)
    is_cancelled = cancelled or (lambda: False)
    runner = stage_runner
    if runner is None:
        from .models import run_stage

        runner = run_stage
    roles = options.get("roles") or config.values.get("roles") or {}
    runtime = (
        options.get("_runtime_config")
        if isinstance(options.get("_runtime_config"), dict)
        else {}
    )
    values = runtime.get("values", {})
    model_config = (
        options.get("_frozen_model_config")
        or runtime.get("model_config")
        or options.get("model_config")
        or (str(config.config_file) if config.config_file else None)
    )
    allow_cpu = set(options.get("cpu_approved_stages", []))
    defaults = {
        "asr": "parakeet",
        "diarization": "nemotron",
        "punctuation": "kontur_punctuation",
    }

    def stage_options(stage, *, output_kind=None):
        role = (
            dict(roles.get(stage, {})) if isinstance(roles.get(stage, {}), dict) else {}
        )
        overrides = dict(role.get("profile_overrides") or {})
        for key in (
            "model_id",
            "weights",
            "executable",
            "executable_path",
            "model_path",
            "language_model",
            "aligner_dir",
            "adapter_import",
        ):
            if key in role:
                overrides[key] = role[key]
        result = {
            "device": "cpu" if stage in allow_cpu else "gpu",
            "profile": role.get("profile", defaults[stage]),
            "model_root": str(runtime.get("model_dir") or config.model_dir),
            "cache_dir": str(runtime.get("cache_dir") or config.cache_dir),
            "runtime_root": str(
                values.get("runtime_root")
                or config.values.get("runtime_root")
                or config.cache_dir / "runtimes"
            ),
            "model_config": model_config,
            "word_timestamps": stage == "asr"
            and bool(options.get("diarization", True)),
            **{
                k: v
                for k, v in options.items()
                if k in {"language", "threads", "batch_size", "compute_type", "backend"}
            },
            **{
                k: v
                for k, v in role.items()
                if k not in {"profile", "profile_overrides"}
            },
        }
        if overrides:
            result["profile_overrides"] = overrides
        if output_kind:
            result["output_kind"] = output_kind
        result["device"] = "cpu" if stage in allow_cpu else "gpu"
        return result

    def cache_key(stage, opts):
        config = _configuration(opts)
        name = opts["profile"]
        selected = config.get("profiles", {}).get(name, PROFILES.get(name, {}))
        return {
            **{k: v for k, v in opts.items() if k != "model_config"},
            "selected_profile": selected,
            "overrides": config.get("overrides", {}).get(name, {}),
            "audio_options": options.get("audio_options")
            if stage != "punctuation"
            else None,
        }

    def run(stage, audio, input_data, opts):
        if is_cancelled():
            raise pipeline.PipelineFailure(
                "cancelled",
                {"code": "cancelled", "details": "Job cancellation requested."},
            )
        emit({"phase": stage, "status": "started"})
        try:
            result = runner(
                stage,
                str(audio or ""),
                str(root.parent / stage),
                opts,
                input_data=input_data,
                progress=emit,
                cancelled=is_cancelled,
            )
        except Exception as exc:
            if isinstance(exc, InterruptedError):
                raise pipeline.PipelineFailure(
                    "cancelled",
                    {
                        "code": "cancelled",
                        "details": str(exc) or "Job cancellation requested.",
                    },
                ) from exc
            error = {
                "code": getattr(exc, "code", "stage_failed"),
                "details": str(exc),
                "cpu_approval_required": bool(
                    getattr(exc, "cpu_approval_required", False)
                ),
            }
            manifest_now = archive.get(recording_id)
            stages = dict(manifest_now.get("stages", {}))
            stages[stage] = {
                "status": "awaiting_cpu_approval"
                if error["cpu_approval_required"]
                else "failed",
                "error": error,
            }
            archive.update(recording_id, stages=stages)
            if error["cpu_approval_required"] and stage not in allow_cpu:
                raise pipeline.CPUApprovalRequired(stage, error) from exc
            raise pipeline.PipelineFailure(stage, error) from exc
        return result

    def mark_ready(stage, fingerprint):
        m = archive.get(recording_id)
        st = dict(m.get("stages", {}))
        st[stage] = {"status": "ready", "fingerprint": fingerprint}
        archive.update(recording_id, stages=st)

    execution, diag = {}, {}
    asr = _read(root / "asr.json", {})
    asr_opts = stage_options("asr")
    asr_key = cache_key("asr", asr_opts)
    asr_fp = _fp(source_sha, "asr", asr_key, version="speech-v2")
    if asr.get("fingerprint") != asr_fp or not isinstance(
        (asr.get("result") or {}).get("segments"), list
    ):
        if audio_path is None:
            raise pipeline.PipelineFailure(
                "asr",
                {
                    "code": "checkpoint_unavailable",
                    "details": "Compatible ASR checkpoint unavailable and audio is missing.",
                },
            )
        if is_cancelled():
            raise pipeline.PipelineFailure(
                "cancelled",
                {"code": "cancelled", "details": "Job cancellation requested."},
            )
        result = run("asr", audio_path, None, asr_opts)
        if not isinstance(result, dict) or not isinstance(result.get("segments"), list):
            raise pipeline.PipelineFailure(
                "asr",
                {
                    "code": "invalid_stage_output",
                    "details": "ASR did not return segments.",
                },
            )
        _atomic(root / "asr.json", {"fingerprint": asr_fp, "result": result})
        emit({"phase": "asr", "status": "checkpoint_saved"})
    else:
        result = asr["result"]
    mark_ready("asr", asr_fp)
    asr_result = result
    execution["asr"] = result.get("execution", {})
    if preliminary:
        archive.write_transcript(recording_id, result["segments"], execution=execution)
        archive.update(
            recording_id,
            stages={
                **archive.get(recording_id).get("stages", {}),
                "pipeline": {"status": "preliminary_ready"},
            },
        )
        return {
            "segments": result["segments"],
            "execution": execution,
            "fingerprint": asr_fp,
            "diagnostics": {},
            "language": result.get("language"),
            "duration_seconds": result.get("duration_seconds"),
        }
    # Legacy diarization profiles return segments; the intervals contract is
    # used by updated runners and attributed by the independent CPU package.
    diar_opts = stage_options("diarization", output_kind="intervals")
    diar_key = cache_key("diarization", diar_opts)
    from .diarization.candidates import index

    def validate_tracks(result):
        if "intervals" not in result:
            return
        try:
            if not isinstance(result["intervals"], list):
                raise ValueError("Expected a list of intervals")
            tracks = index(result["intervals"])[0]
            exclusive = index(result.get("exclusive_intervals") or [])[0]
            if set(exclusive) - set(tracks):
                raise ValueError("Unknown speaker in exclusive intervals")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise pipeline.PipelineFailure(
                "diarization",
                {
                    "code": "invalid_stage_output",
                    "details": f"Invalid diarization intervals: {exc}",
                },
            ) from exc

    dpath = root / "intervals.json"
    dfp = _fp(source_sha, "diarization", diar_key)
    cached = _read(dpath, {})
    dresult = cached.get("result") if cached.get("fingerprint") == dfp else None
    if not isinstance(dresult, dict) or not any(
        isinstance(dresult.get(k), list) for k in ("intervals", "segments")
    ):
        dresult = None
    if (
        isinstance(dresult, dict)
        and isinstance(dresult.get("segments"), list)
        and not isinstance(dresult.get("intervals"), list)
        and cached.get("asr_fingerprint") != asr_fp
    ):
        dresult = None
    if dresult is not None:
        try:
            validate_tracks(dresult)
        except pipeline.PipelineFailure:
            if audio_path is None:
                raise pipeline.PipelineFailure(
                    "diarization",
                    {
                        "code": "checkpoint_unavailable",
                        "details": "Invalid intervals checkpoint.",
                    },
                )
            dresult = None
    if dresult is None:
        if audio_path is None:
            raise pipeline.PipelineFailure(
                "diarization",
                {
                    "code": "checkpoint_unavailable",
                    "details": "Compatible intervals checkpoint unavailable and audio is missing.",
                },
            )
        if is_cancelled():
            raise pipeline.PipelineFailure(
                "cancelled",
                {"code": "cancelled", "details": "Job cancellation requested."},
            )
        dresult = run(
            "diarization", audio_path, {"segments": asr_result["segments"]}, diar_opts
        )
        if not isinstance(dresult, dict) or not (
            isinstance(dresult.get("intervals"), list)
            or isinstance(dresult.get("segments"), list)
        ):
            raise pipeline.PipelineFailure(
                "diarization",
                {
                    "code": "invalid_stage_output",
                    "details": "Diarization must return intervals or legacy segments.",
                },
            )
        validate_tracks(dresult)
        _atomic(
            dpath,
            {
                "fingerprint": dfp,
                "asr_fingerprint": asr_fp
                if isinstance(dresult.get("segments"), list)
                else None,
                "result": dresult,
            },
        )
        emit({"phase": "diarization", "status": "checkpoint_saved"})
    mark_ready("diarization", dfp)
    if isinstance(dresult.get("segments"), list) and not isinstance(
        dresult.get("intervals"), list
    ):
        segments = dresult["segments"]
    else:
        from .diarization import process, POLICY_VERSION

        afp = _fp(
            source_sha,
            "speaker_attribution",
            {"policy": options.get("attribution_policy"), "parts": parts},
            [asr_fp, dfp, asr_result["segments"], dresult],
            POLICY_VERSION,
        )
        ap = root / "speaker_attribution.json"
        saved = _read(ap, {})
        attributed = saved.get("result") if saved.get("fingerprint") == afp else None
        if not isinstance(attributed, dict) or not all(
            isinstance(attributed.get(k), list) for k in ("segments", "decisions")
        ):
            emit({"phase": "speaker_attribution", "status": "started"})
            try:
                attributed = process(
                    asr_result["segments"],
                    dresult.get("intervals", []),
                    parts=parts,
                    policy=options.get("attribution_policy"),
                    exclusive_intervals=dresult.get("exclusive_intervals"),
                    speaker_limit=dresult.get("execution", {}).get("speaker_limit"),
                    cancelled=is_cancelled,
                )
            except InterruptedError as exc:
                raise pipeline.PipelineFailure(
                    "cancelled", {"code": "cancelled", "details": str(exc)}
                ) from exc
            except Exception as exc:
                raise pipeline.PipelineFailure(
                    "speaker_attribution",
                    {
                        "code": getattr(exc, "code", "attribution_failed"),
                        "details": str(exc),
                    },
                ) from exc
            if (
                not isinstance(attributed, dict)
                or not isinstance(attributed.get("segments"), list)
                or not isinstance(attributed.get("decisions"), list)
            ):
                raise pipeline.PipelineFailure(
                    "speaker_attribution",
                    {
                        "code": "invalid_stage_output",
                        "details": "Attribution returned an invalid result.",
                    },
                )
            _atomic(ap, {"fingerprint": afp, "result": attributed})
        segments = attributed["segments"]
        diag["speaker_attribution"] = attributed.get("diagnostics", [])
        execution["speaker_attribution"] = {
            "fingerprint": afp,
            "policy_version": POLICY_VERSION,
            "diagnostics": attributed.get("diagnostics", []),
        }
        mark_ready("speaker_attribution", afp)
    execution["diarization"] = dresult.get("execution", {})
    # Punctuation runner compatibility is maintained; original ASR metadata is retained by id.
    punct_opts = stage_options("punctuation")
    ppath = root / "punctuation.json"
    cached = _read(ppath, {})
    role_key = cache_key("punctuation", punct_opts)
    punct_fp = _fp(source_sha, "punctuation", role_key)
    old = (
        (cached.get("result") or {}).get("segments", [])
        if cached.get("fingerprint") == punct_fp
        else []
    )
    # Kontur consumes one text at a time. Cache text only, never the old
    # attribution, coordinates, or segment ID. Other adapters may use context.
    independent = punct_opts["profile"] == "kontur_punctuation"
    by_text = {
        x["input_text"]: x["text"]
        for x in old
        if isinstance(x, dict)
        and isinstance(x.get("input_text"), str)
        and isinstance(x.get("text"), str)
    }
    if not independent:
        by_text.clear()
    ids = [s.get("id") for s in segments]
    if len(set(ids)) != len(ids):
        raise pipeline.PipelineFailure(
            "punctuation",
            {
                "code": "invalid_stage_output",
                "details": "Duplicate turn IDs before punctuation.",
            },
        )
    pending = [s for s in segments if s.get("text") not in by_text]
    text_results = {
        s["id"]: {"id": s["id"], "input_text": s["text"], "text": by_text[s["text"]]}
        for s in segments
        if s.get("text") in by_text
    }
    if pending:
        punct = run("punctuation", audio_path, {"segments": pending}, punct_opts)
        returned_part = punct.get("segments") if isinstance(punct, dict) else None
        if (
            not isinstance(returned_part, list)
            or not all(
                isinstance(x, dict) and isinstance(x.get("text"), str)
                for x in returned_part
            )
            or [s.get("id") for s in returned_part if isinstance(s, dict)]
            != [s.get("id") for s in pending]
        ):
            raise pipeline.PipelineFailure(
                "punctuation",
                {
                    "code": "invalid_stage_output",
                    "details": "Punctuation changed segment IDs, order, or count.",
                },
            )
        for original, item in zip(pending, returned_part):
            text_results[original.get("id")] = {
                "id": original.get("id"),
                "text": item["text"],
                "input_text": original.get("text"),
            }
        punct = {
            "segments": [text_results[s.get("id")] for s in segments],
            "execution": punct.get("execution", {}),
        }
        _atomic(ppath, {"fingerprint": punct_fp, "result": punct})
        emit({"phase": "punctuation", "status": "checkpoint_saved"})
    else:
        punct = {
            "segments": [text_results[s.get("id")] for s in segments],
            "execution": (cached.get("result") or {}).get("execution", {}),
        }
        _atomic(ppath, {"fingerprint": punct_fp, "result": punct})
    returned = punct.get("segments") if isinstance(punct, dict) else None
    expected = [s.get("id") for s in segments]
    actual = (
        [s.get("id") for s in returned]
        if isinstance(returned, list) and all(isinstance(s, dict) for s in returned)
        else None
    )
    if actual != expected:
        raise pipeline.PipelineFailure(
            "punctuation",
            {
                "code": "invalid_stage_output",
                "details": "Punctuation checkpoint IDs, order, or count are invalid.",
            },
        )
    if is_cancelled():
        raise pipeline.PipelineFailure(
            "cancelled", {"code": "cancelled", "details": "Job cancellation requested."}
        )
    output = []
    for original, item in zip(segments, returned):
        merged = dict(original)
        if item.get("text") is not None:
            merged["text"] = item["text"]
        output.append(merged)
    execution["punctuation"] = punct.get("execution", {})
    mark_ready("punctuation", punct_fp)
    return {
        "segments": output,
        "execution": execution,
        "fingerprint": dfp,
        "diagnostics": diag,
        "language": asr_result.get("language"),
        "duration_seconds": asr_result.get("duration_seconds"),
    }
