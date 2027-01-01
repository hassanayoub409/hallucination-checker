"""Load the checkpoint: a minimal safetensors reader, the tokenizer, and the download."""

import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

from .paths import MODELS_DIR

MODEL_REPO = "cross-encoder/nli-distilroberta-base"
MODEL_REVISION = "main"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json")

_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64}


def model_dir(repo=MODEL_REPO):
    return MODELS_DIR / repo.split("/")[-1]


def is_downloaded(repo=MODEL_REPO):
    return all((model_dir(repo) / f).exists() for f in MODEL_FILES)


def download(repo=MODEL_REPO, progress=None):
    """Fetch the checkpoint files from the Hugging Face Hub (about 330 MB, once).

    progress(done_bytes, total_bytes) is called while the weights download.
    """
    target = model_dir(repo)
    target.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        dest = target / name
        if dest.exists():
            continue
        url = f"https://huggingface.co/{repo}/resolve/{MODEL_REVISION}/{name}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if progress and name == "model.safetensors":
                    progress(done, total)
        tmp.rename(dest)
    return target


def load_safetensors(path):
    """Read a .safetensors file into {name: ndarray}, memory-mapped (no PyTorch needed).

    Format: 8-byte little-endian header length, a JSON header with dtype, shape and
    byte offsets of every tensor, then the raw bytes.
    """
    path = Path(path)
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        arr = data[start:end].view(_DTYPES[info["dtype"]]).reshape(info["shape"])
        tensors[name] = np.asarray(arr, dtype=np.float32) if info["dtype"] == "F16" else arr
    return tensors


def load_model(repo=MODEL_REPO):
    from .transformer import NLIModel
    d = model_dir(repo)
    config = json.loads((d / "config.json").read_text())
    return NLIModel.from_weights(load_safetensors(d / "model.safetensors"), config)


def load_tokenizer(repo=MODEL_REPO):
    from .tokenizer import PairTokenizer
    return PairTokenizer(model_dir(repo) / "tokenizer.json")
