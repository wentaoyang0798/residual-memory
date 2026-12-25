"""Precompute the frozen short- and long-context losses once for both stores."""

import argparse
from pathlib import Path

import numpy as np

from .common import episodes, load_model
from .data import Corpus, episode_arrays
from .weighting import long_nll, short_nll


def score(data, millions):
    corpus = Corpus(data / "train")
    plan = episodes(millions)
    out = data / "weights"
    out.mkdir(exist_ok=True)
    model = None
    for start in range(0, len(plan), 64):
        batch = plan[start : start + 64]
        path = out / f"{start:05d}-{start + len(batch):05d}.npz"
        if path.exists():
            continue
        if model is None:
            model = load_model()
        arrays = {}
        for e in batch:
            tokens, _ = episode_arrays(corpus, e)
            for name, fn in [("short", short_nll), ("long", long_nll)]:
                arrays[f"{e['id']}/{name}"] = fn(model, tokens).astype(np.float16)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        tmp.replace(path)
        print(f"{start + len(batch)}/{len(plan)} episodes scored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--millions", type=int, choices=[20, 40, 80], default=20)
    args = parser.parse_args()
    score(args.data, args.millions)


if __name__ == "__main__":
    main()
