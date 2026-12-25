"""Measure key-token and all-token loss on the two folds or the development panel."""

import argparse
import gc
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import caches, checkpoints
from .archive import ArchiveStore
from .common import load_model, manifest, write_json
from .data import Corpus
from .evaluation import evaluate_memory, evaluate_restarted, frozen_references, key_token_mask
from .matrix import DeltaStore, StoreConfig

DOMAINS = ("books", "code", "dialogue", "wikipedia")
HISTORY = ((512, 1), (2048, 1), (8192, 1), (32768, 1))
BUDGETS = {f"width-{w}": DeltaStore(StoreConfig(key_dim=w)).state_bytes() for w in (160, 640, 2560, 5120)}
for b in (16, 8, 4):
    size = 2560 * 5120
    BUDGETS[f"matrix-{b}bit"] = caches.BUDGET - 4 * size + size * b // 8 + (size // 64 * 4 if b < 16 else 0)


def summarize(streams, refs, predictions):
    """Pool within domain across folds, then give each domain equal weight.
    Each prediction dictionary holds one seed. Average losses across seeds before pooling.
    """
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for row in streams:
        sid = row["id"]
        local, full = (np.asarray(refs[sid][key], dtype=np.float64) for key in ("window", "full"))
        key = key_token_mask(local, full)
        values = {}
        names = predictions[0][sid].keys()
        if "own" not in names:
            raise ValueError("Missing own scores")
        for name in names:
            arrays = [np.asarray(run[sid][name], dtype=np.float64) for run in predictions]
            if any(a.shape != key.shape or not np.isfinite(a).all() for a in arrays):
                raise ValueError(f"Invalid scores for {sid}")
            values[name] = np.mean(arrays, axis=0)
        own = values["own"]
        series = dict(loss=own, local=local, full=full, delta_local=local - own)
        for field, label in (("empty", "delta_empty"), ("swapped", "delta_foreign")):
            if field in values:
                series[label] = values[field] - own
        for split, mask in [("key", key), ("other", ~key), ("all", np.ones_like(key))]:
            dst = totals[split][row["domain"]]
            dst["tokens"] += int(mask.sum())
            for name, array in series.items():
                dst[name] += float(array[mask].sum())
    report = {}
    for split, domains in totals.items():
        by_domain = {}
        for d, row in domains.items():
            n = int(row["tokens"])
            if not n:
                raise ValueError(f"No {split} tokens in {d}")
            by_domain[d] = {k: v / n for k, v in row.items() if k != "tokens"}
            by_domain[d]["tokens"] = n
        report[split] = {name: float(np.mean([r[name] for r in by_domain.values()])) for name in series}
        report[split].update(tokens=sum(r["tokens"] for r in by_domain.values()), domains=by_domain)
    return report


def references(folder, data, splits):
    """Reuse the frozen scores across stores, checkpoints and policies."""
    streams, refs, panels = [], {}, []
    model = None
    for name in splits:
        spec = manifest(name)
        corpus = Corpus(data / name)
        rows = spec["streams"]
        path = folder / f"{name}-references.json"
        if not path.exists():
            if model is None:
                model = load_model()
            losses = {}
            for i, row in enumerate(rows):
                print(f"Frozen references {name} {i + 1}/{len(rows)}", flush=True)
                losses.update(frozen_references(model, dict(spec, streams=[row]), corpus))
            write_json(path, losses)
        streams.extend(rows)
        refs.update(json.loads(path.read_text()))
        panels.append((spec, corpus))
    if len(refs) != len(streams) or set(refs) != {s["id"] for s in streams}:
        raise ValueError("Reference panel mismatch")
    return streams, refs, panels


def kv_scores(model, panels, refs):
    result = {}
    settings = ((2, caches.kv_tokens(caches.BUDGET, 2)),)
    for spec, corpus in panels:

        def score(foreign, spec=spec, corpus=corpus):
            return caches.run_caches(
                model, spec, corpus, settings=settings, policies=("sliding",), foreign_sliding=foreign
            )

        own, other = score(False), score(True)
        for sid in own:
            result[sid] = dict(
                own=next(iter(own[sid].values())),
                empty=refs[sid]["window"],
                swapped=next(iter(other[sid].values())),
            )
    return result


def store_scores(model, panels, setting):
    memory = model.residual_memory
    bits = 32
    if setting != "default":
        if setting == "history":
            pass
        elif memory.config.store == "archive":
            cfg = memory.store.config
            if setting in ("top-4", "top-64"):
                cfg = replace(cfg, neighbours=int(setting.split("-")[1]))
            elif setting in BUDGETS:
                cfg = replace(cfg, budget=BUDGETS[setting])
            else:
                raise ValueError("Unknown archive setting")
            memory.store = ArchiveStore(cfg)
        elif setting in ("matrix-16bit", "matrix-8bit", "matrix-4bit"):
            bits = int(setting.split("-")[1][:-3])
        else:
            raise ValueError("Setting requires the archive")
    result = {}
    for spec, corpus in panels:
        if setting == "history":
            panel = dict(spec, target_starts=spec["target_starts"][::4])
            partial = evaluate_restarted(model, panel, corpus, HISTORY)
            full = evaluate_memory(model, panel, corpus)
            for sid, values in partial.items():
                values["own@full"] = full[sid]["own"]
            result.update(partial)
        else:
            result.update(evaluate_memory(model, spec, corpus, bits=bits))
    return result


def subset(refs):
    return {sid: {k: v[::4] for k, v in row.items()} for sid, row in refs.items()}


def curves(streams, refs, outputs):
    return {
        label: summarize(
            streams, refs, [{sid: dict(own=row[label]) for sid, row in run.items()} for run in outputs]
        )["key"]
        for label in next(iter(outputs[0].values()))
        if not label.startswith("swapped")
    }


def grid(model, panels, setting, refs):
    history = setting == "history"
    budget = caches.BUDGET if setting in ("default", "history") else BUDGETS[setting]
    scores = defaultdict(dict)
    for spec, corpus in panels:
        if history:
            spec = dict(spec, target_starts=spec["target_starts"][::4])
        for indexed, policies in [(False, ("sliding", "streaming")), (True, ("snapkv", "h2o"))]:
            settings = tuple((b, caches.kv_tokens(budget, b, indexed)) for b in caches.BITS)
            rows = caches.run_caches(
                model,
                spec,
                corpus,
                settings=settings,
                policies=policies,
                caps=HISTORY + ((None, 1),) if history else ((None, 1),),
            )
            for sid, row in rows.items():
                scores[sid].update(row)
        if history:
            # Uncompressed attention on the same suffix, without a byte budget.
            for sid in (r["id"] for r in spec["streams"]):
                scores[sid]["attention@full"] = refs[sid]["full"][::4]
            for length, _ in HISTORY:
                rows = caches.run_caches(
                    model, spec, corpus, settings=((16, length),), policies=("sliding",), caps=((length, 1),)
                )
                for sid, row in rows.items():
                    scores[sid][f"attention@{length}"] = next(iter(row.values()))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "systems", nargs="+", help="Paths to one or two memory checkpoints, or a single baseline name"
    )
    parser.add_argument("--panel", choices=["test", "development"], default="test")
    parser.add_argument(
        "--setting", choices=["default", "history", "top-4", "top-64", *BUDGETS], default="default"
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.systems[0] if args.systems[0] in ("kv", "grid", "knn", "delta-mem", "lstmem") else None
    if baseline and (len(args.systems) > 1 or (baseline != "grid" and args.setting != "default")):
        parser.error("Run one baseline at a time")
    if baseline == "grid" and args.setting.startswith("top-"):
        parser.error("Neighbor count requires an archive")
    if not baseline and not all(Path(p).is_file() for p in args.systems):
        parser.error("Expected checkpoint files")
    splits = ("fold1", "fold2") if args.panel == "test" else ("development",)
    streams, refs, panels = references(args.results, args.data, splits)
    setting = args.setting
    outputs, labels = [], []
    for name in args.systems:
        gc.collect()
        torch.cuda.empty_cache()
        print("Scoring", Path(name).name, flush=True)
        if baseline in ("delta-mem", "lstmem"):
            from .adapters import adapter_scores

            outputs.append(adapter_scores(name, args.data, panels))
            continue
        model = load_model()
        if baseline == "kv":
            scores = kv_scores(model, panels, refs)
        elif baseline == "grid":
            scores = grid(model, panels, setting, refs)
        elif baseline == "knn":
            from .knn import knn_scores

            scores = knn_scores(model, panels)
        else:
            state = checkpoints.load(name, model)
            if "trainer" in state:
                raise ValueError("Use a milestone checkpoint")
            labels.append((state["recipe"], state["targets"], model.residual_memory.config.seed))
            if labels[0][:2] != labels[-1][:2] or len(set(labels)) != len(labels):
                raise ValueError("Expected distinct seeds of the same fit and length")
            scores = store_scores(model, panels, setting)
        outputs.append(scores)
        del model
    if setting == "history":
        refs = subset(refs)
    report = (
        curves(streams, refs, outputs)
        if baseline == "grid" or setting == "history"
        else summarize(streams, refs, outputs)
    )
    write_json(args.out, dict(system=baseline or labels, panel=args.panel, setting=setting, scores=report))
    print(json.dumps(report.get("key", report), indent=2))


if __name__ == "__main__":
    main()
