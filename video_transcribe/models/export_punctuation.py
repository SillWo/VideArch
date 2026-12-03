"""Export cached Kontur weights to ONNX without changing the model or labels."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


def export(model_dir: str | Path, output_dir: str | Path) -> Path:
    # Import path/cache setup before Transformers or torch.
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    source, target = Path(model_dir), Path(output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=target.name + ".staging-", dir=target.parent))
    model = AutoModelForTokenClassification.from_pretrained(str(source), local_files_only=True,
                                                             attn_implementation="eager").float().eval()
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, strip_accents=False)
    artifact = stage / "model.onnx"
    export_model(model, tokenizer, artifact)
    tokenizer.save_pretrained(str(stage))
    config = model.config.to_dict()
    (stage / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    for name in ("special_tokens_map.json", "tokenizer_config.json", "vocab.txt"):
        path = source / name
        if path.is_file() and not (stage / name).exists(): shutil.copy2(path, stage / name)
    verify_export(model, tokenizer, artifact)
    # Publish artifacts only after graph checking and multi-length CPU inference.
    target.mkdir(parents=True, exist_ok=True)
    (target / ".ready.json").unlink(missing_ok=True)
    for path in stage.iterdir():
        os.replace(path, target / path.name)
    marker = target / ".ready.json"
    marker_tmp = target / ".ready.json.tmp"
    marker_tmp.write_text(json.dumps({"model_id": "kontur-ai/sbert_punc_case_ru", "opset": 17}), encoding="utf-8")
    os.replace(marker_tmp, marker)
    shutil.rmtree(stage, ignore_errors=True)
    return target / "model.onnx"


def export_model(model, tokenizer, artifact: Path):
    import torch
    class Logits(torch.nn.Module):
        def __init__(self, base): super().__init__(); self.base = base
        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.base(input_ids=input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids).logits
    wrapper = Logits(model.float().eval()).eval()
    sample = tokenizer("проверка экспорта", return_tensors="pt")
    inputs = (sample["input_ids"], sample["attention_mask"], sample.get("token_type_ids", torch.zeros_like(sample["input_ids"])))
    torch.onnx.export(wrapper, inputs, str(artifact), input_names=["input_ids", "attention_mask", "token_type_ids"],
                      output_names=["logits"], dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                      "attention_mask": {0: "batch", 1: "sequence"}, "token_type_ids": {0: "batch", 1: "sequence"},
                      "logits": {0: "batch", 1: "sequence"}}, opset_version=17, dynamo=False)
    return inputs


def verify_export(model, tokenizer, artifact: Path):
    import numpy as np
    import onnx
    onnx.checker.check_model(str(artifact), full_check=True)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required to validate the exported graph before publication") from exc
    model.eval()
    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    names = {item.name for item in session.get_inputs()}
    for text in ("проверка", "проверка экспорта", "проверка экспорта с разной длиной последовательности"):
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=32)
        values = {key: value.detach().cpu().numpy().astype(np.int64) for key, value in encoded.items() if key in names}
        if "token_type_ids" in names and "token_type_ids" not in values:
            values["token_type_ids"] = np.zeros_like(values["input_ids"])
        with __import__("torch").inference_mode():
            expected = model(**encoded).logits.detach().cpu().numpy()
        actual = session.run(None, values)[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    print(export(args.model_dir, args.output_dir))
    return 0


if __name__ == "__main__": raise SystemExit(main())
