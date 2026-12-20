from video_transcribe.models.gigaam import _clip_token, _refine_words, _require_gpu
from video_transcribe.models.gigaam import GigaAMAdapter
from video_transcribe.models.registry import StageUnavailable
import sys
import wave
import pytest


@pytest.fixture(autouse=True)
def _remove_optional_ml_modules_after_test():
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if (
            name == "torch"
            or name.startswith("torch.")
            or name == "transformers"
            or name.startswith("transformers.")
        ):
            sys.modules.pop(name, None)


def test_refine_preserves_case_punctuation_and_word_timing():
    tokens = [
        {"text": "H", "start": 0.1, "end": 0.2},
        {"text": "i", "start": 0.2, "end": 0.3},
        {"text": ",", "start": 0.3, "end": 0.4},
        {"text": " ", "start": 0.4, "end": 0.5},
        {"text": "X", "start": 0.5, "end": 0.6},
        {"text": "!", "start": 0.6, "end": 0.7},
    ]
    words = _refine_words(tokens)
    assert [w["text"] for w in words] == ["Hi,", " X!"]
    assert words[0]["start"] == 0.1
    assert words[0]["end"] == 0.3
    assert words[1]["start"] == 0.5
    assert words[1]["end"] == 0.6


def test_clip_drops_tail_and_caps_last_token():
    assert _clip_token({"text": "late", "start": 3.1, "end": 3.2}, 3.0) is None
    assert _clip_token({"text": "end", "start": 2.9, "end": 3.2}, 3.0) == {
        "text": "end",
        "start": 2.9,
        "end": 3.0,
    }


def test_gpu_unavailable_never_selects_cpu():
    with pytest.raises(StageUnavailable) as error:
        _require_gpu("asr", "cuda", False)
    assert error.value.code == "device_unavailable"


def test_cpu_is_not_rejected_by_gpu_guard():
    _require_gpu("asr", "cpu", False)


def test_snapshot_validation_precedes_transformers_import(tmp_path, monkeypatch):
    import video_transcribe.models.gigaam_assets as assets

    monkeypatch.setattr(assets, "verify_snapshot", lambda _path: False)
    monkeypatch.setitem(sys.modules, "transformers", None)
    adapter = GigaAMAdapter({"model_id": "gigaam-v4-ctc", "weights": "gigaam-v4-ctc"})
    with pytest.raises(StageUnavailable) as error:
        adapter.run_stage(
            "asr", tmp_path / "missing.wav", tmp_path, {"device": "cpu", "model_root": str(tmp_path)}
        )
    assert error.value.code == "model_unavailable"


def test_cpu_mocked_ctc_blocks_clips_padded_tail_and_skips_empty(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    import video_transcribe.models.gigaam_assets as assets

    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(assets, "verify_snapshot", lambda _path: True)

    class Encoder:
        frame_shift_ms = 40

        def parameters(self):
            return iter([torch.nn.Parameter(torch.zeros(1))])

        def to(self, *_):
            return self

        def __call__(self, _features, _lengths):
            return torch.zeros((1, 750, 768)), torch.tensor([750])

    class Head:
        def parameters(self):
            return iter([])

        def to(self, *_):
            return self

        def __call__(self, encoded):
            logits = torch.zeros((1, 750, 4))
            logits[:, :, 0] = 4
            logits[:, 0:2, 1] = 8
            logits[:, 10:12, 2] = 8
            return logits

    class Decoder:
        tokenizer = type("Vocab", (), {"id_to_piece": lambda _, i: {1: "A", 2: "!", 0: ""}[i]})()
        calls = 0

        def decode_labels(self, _labels, _lengths):
            self.calls += 1
            return [("", [], [])] if self.calls == 2 else [("A!", [1, 2], [0, 10])]

    class Heads(dict):
        def to(self, *_):
            return self

    class Inner:
        def __init__(self):
            self.encoder = Encoder()
            self.heads = Heads({"e2e": Head()})
            self.decodings = {"e2e": Decoder()}
            self.calls = 0

        def preprocessor(self, _waveform, _lengths):
            return torch.zeros((1, 64, 2999)), torch.tensor([2999])

    inner = Inner()

    class FakeModel:
        model = inner

        def eval(self):
            return self

    class Auto:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            assert kwargs["use_safetensors"] is True and kwargs["local_files_only"] is True
            return FakeModel()

    monkeypatch.setattr(transformers, "AutoModel", Auto)
    audio = tmp_path / "in.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * (60 * 16000 + 100))
    result = GigaAMAdapter({"model_id": "gigaam-v4-ctc", "weights": "gigaam-v4-ctc"}).run_stage(
        "asr", audio, tmp_path, {"device": "cpu", "model_root": str(tmp_path), "language": "ru"}
    )
    assert result["language"] == "ru"
    assert len(result["segments"]) == 2
    assert result["segments"][-1]["end"] <= (60 * 16000 + 100) / 16000
    assert result["segments"][0]["text"] == "A!"


def test_gpu_request_does_not_fall_back_to_cpu(monkeypatch, tmp_path):
    with pytest.raises(StageUnavailable) as error:
        _require_gpu("asr", "cuda", False)
    assert error.value.code == "device_unavailable"
