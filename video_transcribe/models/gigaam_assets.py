"""Pinned, data-only GigaAM v4 CTC snapshot validation and installation."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

REPOSITORY = "ai-sage/GigaAM-v4"
REVISION = "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b"
MODEL_ID = "gigaam-v4-ctc"
FILES = (
    ("config.json", 5517, "e4fb0cf68ebe043cd456409352c311c8e946d3fc3a8dd3d7239925ba36020588"),
    ("modeling_gigaam.py", 177771, "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8"),
    ("model.safetensors", 472290154, "f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed"),
    ("vad_config.json", 767, "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141"),
    ("vad.safetensors", 5378188, "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692"),
)
PACKAGES = {
    "cuda": (
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "numpy==1.26.4",
        "transformers==4.55.4",
        "soundfile==0.14.0",
        "omegaconf==2.3.0",
        "sentencepiece==0.2.3",
        "hydra-core==1.3.2",
        "einops==0.8.2",
        "safetensors==0.8.0",
    ),
    "directml": (
        "torch==2.4.1",
        "torchaudio==2.4.1",
        "torch-directml==0.2.5.dev240914",
        "numpy==1.26.4",
        "transformers==4.55.4",
        "soundfile==0.14.0",
        "omegaconf==2.3.0",
        "sentencepiece==0.2.3",
        "hydra-core==1.3.2",
        "einops==0.8.2",
        "safetensors==0.8.0",
    ),
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(directory: Path) -> bool:
    """Verify all pinned model and VAD payloads; do not execute snapshot code."""
    try:
        return all(
            (path := Path(directory) / name).is_file()
            and path.stat().st_size == size
            and _sha(path) == digest
            for name, size, digest in FILES
        )
    except OSError:
        return False


def download_snapshot(directory: Path, progress=None) -> None:
    """Download pinned files to temporary siblings and atomically install after verification."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, size, digest in FILES:
        target = directory / name
        if target.is_file() and target.stat().st_size == size and _sha(target) == digest:
            continue
        temp = target.with_name(target.name + ".part")
        sha, received = hashlib.sha256(), 0
        try:
            url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}?download=true"
            with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as output:
                while block := response.read(1024 * 1024):
                    received += len(block)
                    if received > size:
                        raise ValueError(f"Pinned GigaAM file {name} exceeded expected size")
                    output.write(block)
                    sha.update(block)
                    if progress:
                        progress({"file": name, "completed_bytes": received, "file_total_bytes": size})
            if received != size or sha.hexdigest() != digest:
                raise ValueError(f"Pinned GigaAM SHA-256/size check failed for {name}")
            os.replace(temp, target)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
