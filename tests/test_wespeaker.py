import sys
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from video_transcribe.diarization import wespeaker


class WeSpeakerTests(unittest.TestCase):
    def test_fbank_shape_and_finite(self):
        value = wespeaker.fbank(np.zeros(96000, dtype=np.float32))
        self.assertEqual(value.shape, (598, 80))
        self.assertTrue(np.isfinite(value).all())
        self.assertTrue(np.allclose(value.mean(axis=0), 0, atol=1e-5))

    def test_extraction_batches_and_skips_empty(self):
        class FakeSession:
            def __init__(self):
                self.calls = []

            def run(self, _names, feed):
                self.calls.append(feed)
                return [np.tile(np.arange(256, dtype=np.float32), (4, 1))]

        fake = FakeSession()

        def dynamic_tensor(name, rank):
            dims = [
                SimpleNamespace(dim_param="batch" if i == 0 else "frames", dim_value=0)
                for i in range(rank)
            ]
            return SimpleNamespace(
                name=name,
                type=SimpleNamespace(
                    tensor_type=SimpleNamespace(shape=SimpleNamespace(dim=dims))
                ),
            )

        model = SimpleNamespace(
            graph=SimpleNamespace(
                input=[dynamic_tensor("features", 3), dynamic_tensor("weights", 2)],
                output=[dynamic_tensor("embedding", 2)],
            ),
            SerializeToString=lambda: b"model",
        )
        inputs = [
            SimpleNamespace(name="features", shape=[4, 598, 80]),
            SimpleNamespace(name="weights", shape=[4, 75]),
        ]
        fake_onnx = SimpleNamespace(load=lambda *a, **k: model)

        class Options:
            def add_session_config_entry(self, *_):
                pass

        fake_ort = SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider"],
            SessionOptions=Options,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=1),
            InferenceSession=lambda *a, **k: fake,
        )
        fake.get_providers = lambda: ["CPUExecutionProvider"]
        fake.get_inputs = lambda: inputs
        fake.get_outputs = lambda: [SimpleNamespace(shape=[4, 256])]
        with tempfile.TemporaryDirectory() as folder:
            audio_path = folder + "/audio.wav"
            with wave.open(audio_path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(np.arange(192000, dtype="<i2").tobytes())
            with patch.dict(sys.modules, {"onnx": fake_onnx, "onnxruntime": fake_ort}):
                got = wespeaker.extract_vectors(
                    audio_path,
                    {5: [(0, 600), (600, 1200)], 6: []},
                    "model.onnx",
                    provider="CPUExecutionProvider",
                )
        self.assertEqual(len(got[5]), 2)
        self.assertEqual(list(got[5][0]), list(map(float, range(256))))
        self.assertNotIn(6, got)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["features"].shape, (4, 598, 80))
        self.assertTrue(np.all(fake.calls[0]["weights"] == 1))
        self.assertTrue(
            np.array_equal(fake.calls[0]["features"][2], fake.calls[0]["features"][1])
        )
        self.assertEqual(
            [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim],
            [4, 598, 80],
        )
        self.assertEqual(
            model.graph.output[0].type.tensor_type.shape.dim[0].dim_value, 4
        )


if __name__ == "__main__":
    unittest.main()
