"""Shared, resumable speech stages for recordings and composite audio."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
    explicit_roles = isinstance(options.get("roles"), dict)
    roles = dict(config.values.get("roles") or {})
    persisted_asr = roles.get("asr")
    if isinstance(persisted_asr, dict) and persisted_asr.get("profile") not in (None, "gigaam"):
        roles.pop("asr", None)
    request_asr = (options.get("roles") or {}).get("asr") if isinstance(options.get("roles"), dict) else None
    if isinstance(request_asr, dict) and request_asr.get("profile") not in (None, "gigaam"):
        raise pipeline.PipelineFailure("asr", {"code": "configuration_invalid", "details": "Only GigaAM is supported for ASR."})
    if explicit_roles:
        for key, value in options["roles"].items():
            if isinstance(value, dict) and isinstance(roles.get(key), dict):
                roles[key] = {**roles[key], **value}
            else:
                roles[key] = value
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
        "asr": "gigaam",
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
            "adapter_import",
        ):
            if key in role:
                overrides[key] = role[key]
        selected_asr = (roles.get("asr", {}) or {}).get("profile", defaults["asr"])
        punctuation_default = "kontur_punctuation"
        # GigaAM's E2E transcript already carries punctuation. Keep the
        # punctuation stage and its checkpoint contract, using the identity
        # adapter unless a punctuation role was explicitly configured.
        if selected_asr == "gigaam" and not roles.get("punctuation"):
            punctuation_default = "gigaam_e2e"
        result = {
            "device": "cpu" if stage in allow_cpu else "gpu",
            "profile": role.get("profile", punctuation_default if stage == "punctuation" else defaults[stage]),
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
                and not (stage == "diarization" and role.get("wespeaker_enabled") is False and k == "wespeaker_model")
                and (stage != "asr" or k in {"model_id", "weights", "runtime_pythons", "runtime_python", "backend"})
            },
        }
        if overrides:
            result["profile_overrides"] = overrides
        if output_kind:
            result["output_kind"] = output_kind
        if stage == "diarization" and output_kind == "intervals" and role.get("wespeaker_enabled") is not False:
            if "wespeaker_model" in role and not str(role["wespeaker_model"]).strip():
                raise pipeline.PipelineFailure("diarization", {"code": "configuration_invalid", "details": "Configured WeSpeaker model path is empty."})
            result["wespeaker_model"] = role.get("wespeaker_model") or str(Path(result["model_root"]) / "wespeaker" / "wespeaker.onnx")
        if stage == "diarization" and output_kind == "voice_vectors" and role.get("wespeaker_runtime_python"):
            result["wespeaker_runtime_python"] = role["wespeaker_runtime_python"]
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
        except (pipeline.PipelineFailure, pipeline.CPUApprovalRequired):
            raise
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
    windowed = "wespeaker_model" in diar_opts
    wespeaker_path = diar_opts.get("wespeaker_model")
    if windowed and (not isinstance(wespeaker_path, str) or not wespeaker_path.strip()):
        raise pipeline.PipelineFailure(
            "diarization",
            {
                "code": "configuration_invalid",
                "details": "roles.diarization.wespeaker_model must be a non-empty local model path.",
            },
        )
    diar_key = cache_key("diarization", diar_opts)
    if windowed:
        diar_key["windowed_diarization"] = "wespeaker-060-v1"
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

    def validate_windows(result, *, initial=0.0):
        try:
            if (
                not isinstance(result, dict)
                or result.get("schema_version") != 3
                or not isinstance(result.get("windows"), list)
                or not result["windows"]
                or any(key in result for key in ("segments", "intervals", "vectors"))
            ):
                raise ValueError(
                    "Expected schema_version 3 and a non-empty windows list"
                )
            import math

            previous = float(initial)
            for i, win in enumerate(result["windows"]):
                if not isinstance(win, dict) or win.get("i") != i:
                    raise ValueError("Window indices must be consecutive")
                raw = [win[k] for k in ("l", "start", "end", "h")]
                if any(type(x) not in (int, float) for x in raw):
                    raise ValueError("Window bounds must be numbers")
                l, start, end, h = raw
                if not all(math.isfinite(x) for x in (l, start, end, h)) or not (
                    0 <= l <= start < end <= h
                ):
                    raise ValueError("Invalid window bounds")
                if abs(start - previous) > 1e-8:
                    raise ValueError("Central regions must be contiguous")
                previous = end
                ts = win.get("ts")
                if not isinstance(ts, list):
                    raise ValueError("Window ts must be a list")
                for t in ts:
                    if (
                        not isinstance(t, dict)
                        or type(t.get("speaker")) is not int
                        or not 1 <= t["speaker"] <= 8
                    ):
                        raise ValueError("Invalid window turn")
                    if type(t.get("start")) not in (int, float) or type(
                        t.get("end")
                    ) not in (int, float):
                        raise ValueError("Turn bounds must be numbers")
                    a, b = t["start"], t["end"]
                    if (
                        not math.isfinite(a)
                        or not math.isfinite(b)
                        or not l <= a < b <= h
                    ):
                        raise ValueError("Invalid absolute turn bounds")
            if abs(previous - float(result["windows"][-1]["h"])) > 1e-8:
                raise ValueError("Invalid final central boundary")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise pipeline.PipelineFailure(
                "diarization",
                {
                    "code": "invalid_stage_output",
                    "details": f"Invalid diarization windows: {exc}",
                },
            ) from exc

    dpath = root / "intervals.json"
    dfp = _fp(source_sha, "diarization", diar_key)
    cached = _read(dpath, {})
    dresult = cached.get("result") if cached.get("fingerprint") == dfp else None
    if windowed:
        if not isinstance(dresult, dict) or not isinstance(
            dresult.get("windows"), list
        ):
            dresult = None
    elif not isinstance(dresult, dict) or not any(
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
            validate_windows(dresult) if windowed else validate_tracks(dresult)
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
            "diarization",
            audio_path,
            None if windowed else {"segments": asr_result["segments"]},
            diar_opts,
        )
        if windowed:
            if (
                not isinstance(dresult, dict)
                or set(("windows", "execution", "schema_version")) - dresult.keys()
            ):
                raise pipeline.PipelineFailure(
                    "diarization",
                    {
                        "code": "invalid_stage_output",
                        "details": "Windowed diarization must return windows, execution and schema_version.",
                    },
                )
            validate_windows(dresult)
        elif not isinstance(dresult, dict) or not (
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
        if not windowed:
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
    if (
        not windowed
        and isinstance(dresult.get("segments"), list)
        and not isinstance(dresult.get("intervals"), list)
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
            if windowed and audio_path is None:
                raise pipeline.PipelineFailure(
                    "speaker_attribution",
                    {
                        "code": "checkpoint_unavailable",
                        "details": "Voice vectors are required but audio is missing.",
                    },
                )
            emit({"phase": "speaker_attribution", "status": "started"})
            try:
                if windowed:
                    from .diarization.meeting import process_windowed

                    vector_execution = {}
                    local_window_count = 0

                    def vectorize(spans):
                        response = run(
                            "diarization",
                            audio_path,
                            {"spans": spans},
                            {**diar_opts, "output_kind": "voice_vectors"},
                        )
                        vector_execution.update(
                            response.get("execution", {})
                            if isinstance(response, dict)
                            else {}
                        )
                        vectors = (
                            response.get("vectors")
                            if isinstance(response, dict)
                            else None
                        )
                        if not isinstance(vectors, dict) or set(
                            map(int, vectors)
                        ) != set(spans):
                            raise ValueError(
                                "Voice vector keys must match requested spans"
                            )
                        return {int(k): v for k, v in vectors.items()}

                    def rerun_window(center, duration):
                        nonlocal local_window_count
                        if is_cancelled():
                            raise InterruptedError("Diarization cancelled.")
                        if type(duration) not in (int, float) or duration not in (16, 30):
                            raise ValueError("Local diarization duration must be 16 or 30 seconds")
                        duration = int(duration)
                        import math

                        if type(center) not in (int, float) or not math.isfinite(center):
                            raise ValueError("Local diarization center must be finite")
                        total_duration = max(float(win["h"]) for win in dresult["windows"])
                        if not 0 <= center <= total_duration:
                            raise ValueError("Local diarization center is outside the meeting")
                        response = run(
                            "diarization",
                            audio_path,
                            {"center": center, "duration": duration},
                            {**diar_opts, "output_kind": "voice_window"},
                        )
                        if not isinstance(response, dict) or not isinstance(
                            response.get("window"), dict
                        ):
                            raise ValueError(
                                "Local diarization must return one window and execution metadata"
                            )
                        window = response["window"]
                        if set(window) != {"i", "l", "h", "start", "end", "ts"}:
                            raise ValueError("Local diarization returned unexpected window fields")
                        l, h = window.get("l"), window.get("h")
                        expected_length = min(float(duration), total_duration)
                        expected_start = min(
                            max(float(center) - expected_length / 2, 0.0),
                            total_duration - expected_length,
                        )
                        if (
                            type(l) not in (int, float)
                            or type(h) not in (int, float)
                            or not math.isfinite(l)
                            or not math.isfinite(h)
                            or l < 0
                            or h > total_duration
                            or abs((h - l) - expected_length) > 1 / 16000
                            or abs(l - expected_start) > 1 / 16000
                            or window.get("start") != l
                            or window.get("end") != h
                        ):
                            raise ValueError("Local diarization returned invalid window bounds")
                        turns = window.get("ts")
                        if not isinstance(turns, list):
                            raise ValueError("Local diarization window must contain a turn list")
                        validate_windows(
                            {
                                "schema_version": 3,
                                "windows": [window],
                            },
                            initial=l,
                        )
                        local_window_count += 1
                        return window

                    attributed = process_windowed(
                        asr_result["segments"],
                        dresult["windows"],
                        parts=parts,
                        policy=options.get("attribution_policy"),
                        cancelled=is_cancelled,
                        vectorize=vectorize,
                        rerun=rerun_window,
                    )
                    if isinstance(attributed, dict):
                        attributed.setdefault("execution", {})["wespeaker"] = (
                            vector_execution
                        )
                        attributed["execution"]["local_diarization"] = {
                            "windows": local_window_count,
                            "full_attention": True,
                        }
                else:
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
            except (pipeline.PipelineFailure, pipeline.CPUApprovalRequired):
                raise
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
        if windowed:
            execution["speaker_attribution"]["wespeaker"] = attributed.get(
                "execution", {}
            ).get("wespeaker", {})
            local_diarization = attributed.get("execution", {}).get(
                "local_diarization"
            )
            if isinstance(local_diarization, dict):
                execution["speaker_attribution"]["local_diarization"] = {
                    "windows": int(local_diarization.get("windows", 0)),
                    "full_attention": local_diarization.get("full_attention") is True,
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
    # Kontur and GigaAM's built-in punctuation process each text independently
    # of the other segments. Cache their text outputs only, never old
    # attribution, coordinates, or IDs. Other adapters may use segment context.
    independent = punct_opts["profile"] in {"kontur_punctuation", "gigaam_e2e"}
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
