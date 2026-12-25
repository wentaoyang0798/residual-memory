"""QA-only training, QA continuation, and evaluation on the downstream suite."""

import argparse
import json
from pathlib import Path
from statistics import mean

from . import checkpoints
from .common import load_model, load_tokenizer, write_json
from .downstream import Suite, qa_packets, run_downstream
from .memory import MemoryConfig, attach_memory
from .trainer import Trainer


def train(data, store, seed, start, out):
    if out.exists():
        raise FileExistsError(out)
    suite = Suite(data / "qa")
    model = load_model()
    if start:
        info = checkpoints.load(start, model)
        if info["targets"] != 20_000_000 or info["recipe"] != store or model.residual_memory.config.seed != seed:
            raise ValueError("Expected the matching 20M baseline")
    else:
        attach_memory(model, MemoryConfig(store, seed))
    trainer = Trainer(model)
    cfg = trainer.config
    inputs = 0
    for packet, _ in qa_packets(suite, cfg.batch, cfg.segments, cfg.window, 123905):
        trace = trainer.step(packet, learning_rate=cfg.learning_rate)
        inputs += int(packet["mask"].sum())
        print(inputs, trace, flush=True)
        if inputs >= 2_000_000:
            checkpoints.save(
                out,
                model,
                targets=trainer.targets,
                qa_inputs=inputs,
                updates=trainer.updates,
                recipe=store + ("-text-qa" if start else "-qa-only"),
            )
            return
    raise ValueError("QA suite exhausted before 2M inputs")


def report(rows, conditions):
    results = {}
    for name in conditions:
        groups = {}
        for category in ("code", "state", "narrative", "recurring", "ruler-niah-single", "ruler-niah-multikey"):
            values = []
            for row in rows:
                if category not in (row["family"], row["task"]):
                    continue
                if category.startswith("ruler-niah") and row["length"] not in ("16k", "64k", "128k"):
                    continue
                score = row["conditions"][name]["score"]
                values.append(score["similarity"] if isinstance(score, dict) else score)
            groups[category] = dict(n=len(values), score=mean(values))
        results[name] = groups
    return results


def evaluate(data, checkpoint, out):
    suite = Suite(data / "suite")
    model = load_model()
    if checkpoint:
        checkpoints.load(checkpoint, model)
        conditions = ("memory",)
    else:
        conditions = ("window", "full", "bm25", "sliding", "snapkv")
    results = run_downstream(model, suite, load_tokenizer(), conditions=conditions, progress=print)
    table = report(results["records"], conditions)
    write_json(out, dict(table=table, by_task=results["summary"]["by_task"]))
    print(json.dumps(table, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("store", choices=("matrix", "archive"))
    t.add_argument("--seed", type=int, choices=(0, 1), default=0)
    t.add_argument("--start", type=Path, help="Matching 20M checkpoint. Omit for QA-only training.")
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", type=Path, help="Omit for frozen references")
    for s in (t, e):
        s.add_argument("--data", type=Path, default=Path("data"))
        s.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    fn = train if args.pop("command") == "train" else evaluate
    fn(**args)


if __name__ == "__main__":
    main()
