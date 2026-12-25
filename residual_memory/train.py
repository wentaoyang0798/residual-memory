"""Train a memory from initialization on natural text, resuming at the last saved packet."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import checkpoints
from .common import episodes, load_model
from .data import Corpus, LaneBatcher
from .memory import MemoryConfig, attach_memory
from .trainer import Trainer
from .weighting import EpisodeWeights

# Named comparisons for the main-text architecture and capacity results.
RECIPES = {
    "matrix": {},
    "archive": {},
    "matrix-uniform": dict(mixture="uniform"),
    "matrix-embedding": dict(mixture="embedding"),
    "matrix-plain": dict(rule="plain"),
    "matrix-additive": dict(rule="additive"),
    **{f"matrix-{width}": dict(key_width=width) for width in (160, 640, 2560)},
    **{
        f"{store}-{key}": dict(write_key=key) for key in ("previous", "current") for store in ("archive", "matrix")
    },
    "matrix-no-retrieval": {},
    "archive-no-retrieval": {},
}
MILESTONES = (5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80)


def configuration(recipe, seed):
    return MemoryConfig(recipe.split("-")[0], seed, **RECIPES[recipe])


def train(data, runs, recipe, seed, millions):
    out = runs / f"{recipe}-{seed}"
    restart = out / "resume.pt"
    plan = episodes(millions)
    corpus = Corpus(data / "train")
    weights = EpisodeWeights(sorted((data / "weights").glob("*.npz")))
    if any(e["id"] not in weights.sources for e in plan):
        raise ValueError("Run residual_memory.score for this training length first")
    config = configuration(recipe, seed)
    model = load_model()
    if restart.exists():
        state = checkpoints.load(restart, model)
        if state["recipe"] != recipe or model.residual_memory.config != config:
            raise ValueError("Incompatible resume file")
    else:
        if out.exists() and any(out.glob("*.pt")):
            raise FileExistsError("Use a new run directory or restore resume.pt")
        attach_memory(model, config)
    trainer = Trainer(model)
    c = trainer.config
    batcher = LaneBatcher(corpus, plan, batch=c.batch, window=c.window, segments=c.segments)
    if restart.exists():
        if state["training"] != asdict(c):
            raise ValueError("Training settings changed")
        if state["trainer"]["targets"] > millions * 1_000_000:
            raise ValueError("Run already exceeds requested length")
        trainer.load_state_dict(state.pop("trainer"))
        batcher.load_state_dict(state.pop("batcher"))

    def publish(path, **extra):
        checkpoints.save(
            path,
            model,
            recipe=recipe,
            training=asdict(c),
            targets=trainer.targets,
            updates=trainer.updates,
            **extra,
        )

    for m in MILESTONES:
        goal = m * 1_000_000
        if m > millions or trainer.targets >= goal:
            continue
        while trainer.targets < goal:
            if batcher.at_barrier:
                batcher.advance_bucket()
            packet = batcher.next(max_targets=goal - trainer.targets)
            selected = None
            if packet["num_targets"] and not recipe.endswith("-no-retrieval"):
                selected = weights.retrieval_mask(packet, batcher, carry_query=config.write_key == "continuous")
            trace = trainer.step(packet, weights.packet(packet), retrieval=selected)
            if trace is not None:
                print(json.dumps(trace), flush=True)
            if trainer.targets == goal:
                publish(out / f"{m}M.pt")
            if trainer.updates % 10 == 0 or trainer.targets == goal:
                publish(restart, trainer=trainer.state_dict(), batcher=batcher.state_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--millions", type=int, choices=(20, 40, 80), default=20)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
