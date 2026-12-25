"""Model revision and data shared by all recipes."""

import gzip
import json
from pathlib import Path

import torch

from .memory import float32_residual_stream

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ASSETS = Path(__file__).with_name("assets")


def manifest(name):
    with gzip.open(ASSETS / f"{name}.json.gz") as f:
        return json.load(f)


def episodes(millions):
    last = {20: 2, 40: 3, 80: 5}[millions]
    return [e for e in manifest("train")["episodes"] if e["bucket"] <= last]


def load_model(device="cuda"):
    from transformers import AutoModelForCausalLM

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This command requires CUDA. Install a CUDA build of PyTorch and check the GPU.")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    return float32_residual_stream(model.to(device).eval().requires_grad_(False))


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
