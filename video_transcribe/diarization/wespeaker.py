"""Local, fail-closed WeSpeaker embedding extraction."""

import math
import wave


def fbank(samples):
    """Compute the fixed 80-bin WeSpeaker filterbank for one 6-second crop."""
    import numpy as np

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    if x.size != 96000:
        raise ValueError("fbank expects exactly 96000 samples")
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames = frames - np.float32(0.97) * np.concatenate(
        (frames[:, :1], frames[:, :-1]), axis=1
    )
    frames *= np.hamming(400).astype("f")
    spec = np.abs(np.fft.rfft(frames, n=512, axis=1)) ** 2
    freq = np.arange(257) * 16000 / 512
    mel = lambda f: 1127.0 * np.log1p(f / 700.0)
    lo = mel(20.0)
    width = (mel(8000.0) - lo) / 81.0
    bank = np.maximum(
        0, 1 - np.abs((mel(freq[:, None]) - lo) / width - np.arange(1, 81))
    ).astype("f")
    bank[-1, :] = 0
    out = np.log(np.maximum(spec @ bank, np.finfo(np.float32).eps))
    out -= out.mean(axis=0, keepdims=True)
    return out.astype(np.float32, copy=False)


def _session(model_path, provider, device_id):
    import onnx
    import onnxruntime as ort

    if provider not in {
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    }:
        raise ValueError("unsupported execution provider")
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"execution provider unavailable: {provider}")
    if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
        raise ValueError("device_id must be a non-negative integer")
    providers = (
        [(provider, {"device_id": str(device_id)})]
        if provider != "CPUExecutionProvider"
        else [provider]
    )
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    if provider != "CPUExecutionProvider":
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    model = onnx.load(str(model_path), load_external_data=False)
    graph_inputs = list(model.graph.input)
    graph_outputs = list(model.graph.output)
    if len(graph_inputs) != 2 or len(graph_outputs) != 1:
        raise ValueError("unexpected WeSpeaker model signature")
    if (
        not graph_inputs[0].name
        or not graph_inputs[1].name
        or graph_inputs[0].name == graph_inputs[1].name
        or not graph_outputs[0].name
    ):
        raise ValueError("invalid WeSpeaker tensor names")
    input_dims = [tensor.type.tensor_type.shape.dim for tensor in graph_inputs]
    output_dims = graph_outputs[0].type.tensor_type.shape.dim
    if [len(dims) for dims in input_dims] != [3, 2] or len(output_dims) != 2:
        raise ValueError("unexpected WeSpeaker tensor ranks")
    for dims, values in zip(input_dims, ((4, 598, 80), (4, 75))):
        for dim, value in zip(dims, values):
            dim.dim_param = ""
            dim.dim_value = value
    output_dims[0].dim_param = ""
    output_dims[0].dim_value = 4
    packed = model.SerializeToString()
    session = ort.InferenceSession(packed, sess_options=opts, providers=providers)
    if provider != "CPUExecutionProvider":
        session.disable_fallback()
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError("requested execution provider was not selected")
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 2 or len(outputs) != 1:
        raise ValueError("unexpected WeSpeaker model signature")
    actual = tuple(tuple(d for d in x.shape) for x in inputs) + (
        tuple(outputs[0].shape),
    )
    if actual != ((4, 598, 80), (4, 75), (4, 256)):
        raise ValueError("unexpected WeSpeaker model dimensions")
    return session, inputs


def extract_vectors(
    audio_path,
    spans: dict[int, list[tuple[int, int]]],
    model_path,
    *,
    provider,
    device_id=0,
    cancelled=None,
) -> dict[int, list]:
    import numpy as np

    session, inputs = _session(model_path, provider, device_id)
    result = {}
    with wave.open(str(audio_path), "rb") as wav:
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() != 2
            or wav.getframerate() != 16000
            or wav.getcomptype() != "NONE"
        ):
            raise ValueError("audio must be mono PCM16 at 16000 Hz")
        for key, chain in spans.items():
            if not chain:
                continue
            pieces = []
            for start, end in chain:
                if cancelled is not None and cancelled():
                    raise InterruptedError("embedding extraction cancelled")
                if start < 0 or end <= start:
                    raise ValueError("invalid span")
                wav.setpos(start * 160)
                pieces.append(
                    np.frombuffer(wav.readframes((end - start) * 160), dtype="<i2")
                )
            audio = np.concatenate(pieces).astype(np.float32, copy=False)
            chunks = np.array_split(audio, max(1, math.ceil(len(audio) / 96000)))
            feats = [fbank(np.resize(c, 96000)) for c in chunks]
            vectors = []
            for base in range(0, len(feats), 4):
                batch = feats[base : base + 4]
                n = len(batch)
                while len(batch) < 4:
                    batch.append(batch[-1].copy())
                fb = np.stack(batch).astype(np.float32, copy=False)
                weights = np.ones((4, 75), dtype=np.float32)
                if cancelled is not None and cancelled():
                    raise InterruptedError("embedding extraction cancelled")
                out = session.run(None, {inputs[0].name: fb, inputs[1].name: weights})[
                    0
                ]
                out = np.asarray(out)
                if (
                    out.ndim != 2
                    or out.shape[0] != 4
                    or out.shape[1] == 0
                    or not np.isfinite(out).all()
                ):
                    raise ValueError("invalid WeSpeaker output")
                vectors.extend(out[:n].tolist())
            result[key] = vectors
    return result
