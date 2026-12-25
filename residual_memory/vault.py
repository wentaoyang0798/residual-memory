"""Measure paired recall when the first digit uses a model query, the original key, or the clean value."""

import argparse
import json
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import checkpoints
from .common import ASSETS, load_model, load_tokenizer, write_json
from .data import Corpus
from .downstream import stop_tokens
from .records import Filler, Renderer, documents
from .segments import SegmentRunner
from .tasks import fetch


@contextmanager
def intercept(store, name, fn):
    original = getattr(store, name)
    setattr(store, name, lambda *args, **kw: fn(original, *args, **kw))
    try:
        yield
    finally:
        delattr(store, name)


def write_history(runner, docs):
    """Keep the original key and input value at the two requested writes in each lane."""
    mem = runner.memory
    history = torch.as_tensor(np.stack([d.history for d in docs]), device=runner.device)
    positions = torch.as_tensor([d.positions for d in docs], device=runner.device)
    b, w = runner.batch, runner.window
    keys = torch.zeros(b, 2, mem.config.key_width, device=runner.device)
    values = torch.zeros(b, 2, mem._embedding[0].shape[1], device=runner.device)

    def capture(original, state, k, v, *args):
        lane, q = ((positions >= start) & (positions < start + w)).nonzero(as_tuple=True)
        pos = positions[lane, q] - start
        keys[lane, q] = k[lane, pos]
        val = v[lane, pos]
        if mem.config.store == "archive":
            val = mem._embedding[0][val.long()]
        values[lane, q] = val.float()
        return original(state, k, v, *args)

    with intercept(mem.store, "write", capture):
        for start in range(0, history.shape[1], w):
            ids = history[:, start : start + w]
            runner.segment(ids, torch.ones_like(ids, dtype=torch.bool))
    if (keys.norm(dim=-1) == 0).any():
        raise ValueError("Missing target write")
    if mem.config.store == "archive":
        exact, confidence = mem.store.read(mem.state, keys, *mem.match(), mem._embedding[0])
        clean_confidence = torch.ones_like(confidence)
    else:
        exact, confidence, clean_confidence = mem.store.read(mem.state, keys), None, None
    return {"model": None, "exact": (exact, confidence), "clean": (values, clean_confidence)}


def answer(runner, saved, prompts, q, override, stops):
    """Recompute the suffix at every greedy step. Intervene only where the first digit is predicted."""
    model = runner.model
    prompt = torch.as_tensor(np.stack(prompts), device=runner.device)
    x = torch.zeros(runner.batch, runner.window, dtype=torch.long, device=runner.device)
    width = prompt.shape[1]
    x[:, :width] = prompt
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, :width] = True
    generated = [[] for _ in prompts]
    done = [False] * len(prompts)

    def read(original, *args):
        result = original(*args)
        if override is not None:
            v, c = override
            if c is None:
                result[:, width - 1] = v[:, q]
            else:
                result[0][:, width - 1] = v[:, q]
                result[1][:, width - 1] = c[:, q]
        return result

    with intercept(runner.memory.store, "read", read):
        for step in range(8):
            runner.restore(saved)
            hidden = runner.segment(x, mask, return_hidden=True)["hidden"][:, width + step - 1]
            logits = model.lm_head(hidden.to(model.lm_head.weight.dtype)).float()
            for lane, token in enumerate(logits.argmax(-1).tolist()):
                if done[lane]:
                    continue
                if token in stops["end"] or (step and token in stops["newline"]):
                    done[lane] = True
                    continue
                generated[lane].append(token)
                x[lane, width + step] = token
                mask[lane, width + step] = True
            if all(done):
                break
    return generated


@torch.no_grad()
def run(model, docs, tokenizer):
    stops = stop_tokens(tokenizer, model.config.vocab_size)
    scores = defaultdict(list)
    for i in range(0, len(docs), 16):
        group = docs[i : i + 16]
        runner = SegmentRunner(model, len(group))
        probes = write_history(runner, group)
        saved = runner.snapshot()
        for question in (0, 1):
            gold = [d.gold[question] for d in group]
            for cue in (0, 1):
                prompts = [d.prompts[question][cue] for d in group]
                for name, probe in probes.items():
                    answers = answer(runner, saved, prompts, question, probe, stops)
                    for j in range(0, len(group), 2):
                        both = range(j, j + 2)
                        first = all(
                            answers[lane][:1] == tokenizer.encode(gold[lane][0], add_special_tokens=False)
                            for lane in both
                        )
                        strict = all(
                            tokenizer.decode(answers[lane], skip_special_tokens=False)
                            .strip()
                            .split("\n")[0]
                            .strip()
                            == gold[lane]
                            for lane in both
                        )
                        scores[f"{group[j].load}/{name}"].append((first, strict))
        print(i + len(group), "documents", flush=True)
    return {
        k: dict(pairs=len(v), first_digit=float(np.mean(v, 0)[0]), full_number=float(np.mean(v, 0)[1]))
        for k, v in scores.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    corpus = Corpus(args.data / "vault")
    filler = Filler([corpus.tokens(s) for s in corpus.records])
    files = json.loads((ASSETS / "downstream.json").read_text())["files"]
    raw = args.data / "tasks"
    fetch(raw, [e for e in files if e["local"].startswith("wonderwords/")])
    tokenizer = load_tokenizer()
    renderer = Renderer(
        tokenizer,
        *[(raw / "wonderwords" / name).read_text().split() for name in ("adjectivelist.txt", "nounlist.txt")],
    )
    docs = [d for i in range(32) for d in documents(renderer, filler, i)]
    model = load_model()
    checkpoints.load(args.checkpoint, model)
    results = run(model, docs, tokenizer)
    write_json(args.out, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
