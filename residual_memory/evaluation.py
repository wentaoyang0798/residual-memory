"""Held-out evaluation on long streams.

Each stream is scored on 32 blocks of 128
target tokens at the same token positions p (target starts 123,008 ... 130,944, every 256 tokens). For a block:

* window: the frozen model predicts the targets from the 384 tokens before p (and the targets before each), the same
  tokens a memory read sees in context: a 256-token raw prefix [p-384, p-128) and the current segment from p-128;
* full: the frozen model with the whole stream before each target in context (one forward from token 0);
* memory: the stream's history [0, p-384) is written into the store segment by segment; then the raw prefix segment is
  written with an empty raw prefix of its own, and the current segment is scored reading the store, with the prefix as
  raw context. The same query is scored with the store of another stream of the domain at the same age ("swapped") and
  with an empty store ("empty").

Key tokens are the targets the full context predicts much better than the window: window - full > 2 nats and full < 2.
The benefit is window - memory NLL pooled over a domain's key tokens; the headline averages books, code, dialogue and Wikipedia.
"""

import numpy as np
import torch

from .caches import rounded
from .segments import SegmentRunner, autocast, token_nll

KEY_GAIN, KEY_MAX = 2.0, 2.0


def key_token_mask(window_nll, full_nll):
    window, full = np.asarray(window_nll, float), np.asarray(full_nll, float)
    return (window - full > KEY_GAIN) & (full < KEY_MAX)


def _flash():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


@torch.no_grad()
def _positions_nll(model, ids, start, positions, targets, device):
    """NLL of ``targets`` at absolute ``positions`` from one forward over ids[start:max(positions)] (positions from 0)."""
    end = int(max(positions))
    x = torch.as_tensor(np.asarray(ids[start:end], dtype=np.int64), device=device)[None]
    from contextlib import nullcontext

    with _flash() if device.type == "cuda" else nullcontext(), autocast(device):
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
        rows = torch.as_tensor(np.asarray(positions) - 1 - start, device=device)
        logits = model.lm_head(hidden[rows]).float()
    return (
        torch.nn.functional.cross_entropy(logits, torch.as_tensor(targets, device=device), reduction="none")
        .cpu()
        .numpy()
    )


@torch.no_grad()
def frozen_references(model, heldout, corpus):
    """Window and full-context NLL per stream, each shaped [blocks, targets]."""
    device = model.get_input_embeddings().weight.device
    T, local, visible, end = (
        heldout["target_tokens"],
        heldout["local_context"],
        heldout["visible_prefix"],
        heldout["prefix_tokens"],
    )
    out = {}
    for stream in heldout["streams"]:
        ids = np.asarray(corpus.tokens(stream["id"])[:end], dtype=np.int64)
        starts = heldout["target_starts"]
        # Window: all blocks as one batch of equal-length rows [p - 384, p + 127).
        rows = torch.as_tensor(np.stack([ids[p - local - visible : p + T - 1] for p in starts]), device=device)
        with autocast(device):
            hidden = model.model(input_ids=rows, use_cache=False).last_hidden_state[:, local + visible - 1 :]
        golds = torch.as_tensor(np.stack([ids[p : p + T] for p in starts]), device=device)
        window = token_nll(model, hidden, golds).cpu().numpy()
        positions = np.concatenate([np.arange(p, p + T) for p in starts])
        gold = ids[positions]
        result = dict(
            window=window.tolist(),
            full=_positions_nll(model, ids, 0, positions, gold, device).reshape(len(starts), T).tolist(),
        )
        out[stream["id"]] = result
    return out


def donor_batches(heldout, max_batch):
    """Groups of streams closed under the donor map (its cycles, packed), so every swapped store is in the batch."""
    donor = {s["id"]: s["donor"] for s in heldout["streams"]}
    unseen, cycles = set(donor), []
    while unseen:
        first = min(unseen)
        cycle, current = [], first
        while current not in cycle:
            if current not in unseen:
                raise ValueError("Invalid donor map")
            cycle.append(current)
            current = donor[current]
        if current != first:
            raise ValueError("Donors must form cycles")
        unseen.difference_update(cycle)
        cycles.append(cycle)
    batches = []
    for cycle in sorted(cycles, key=lambda c: (-len(c), c)):
        if len(cycle) > max_batch:
            raise ValueError("A donor cycle is longer than the batch")
        slot = next((b for b in batches if len(b) + len(cycle) <= max_batch), None)
        if slot is None:
            batches.append(list(cycle))
        else:
            slot.extend(cycle)
    return batches


def tokens_of(corpus, heldout, stream):
    return np.asarray(corpus.tokens(stream)[: heldout["prefix_tokens"]], dtype=np.int64)


def donor_map(heldout):
    return {s["id"]: s["donor"] for s in heldout["streams"]}


class Queries:
    """The two query segments for one target start per lane."""

    def __init__(self, heldout, streams, starts, device, window):
        T, local, visible = heldout["target_tokens"], heldout["local_context"], heldout["visible_prefix"]
        self.T, self.local, lanes = T, local, len(streams)
        put = lambda rows: torch.as_tensor(np.stack(rows), device=device)
        self.visible = put([x[p - local - visible : p - local] for x, p in zip(streams, starts)])
        self.full = torch.ones(lanes, visible, dtype=torch.bool, device=device)
        self.query = torch.zeros(lanes, window, dtype=torch.long, device=device)
        self.query[:, : local + T - 1] = put([x[p - local : p + T - 1] for x, p in zip(streams, starts)])
        self.mask = torch.zeros(lanes, window, dtype=torch.bool, device=device)
        self.mask[:, : local + T - 1] = True
        self.targets = torch.full((lanes, window), -100, dtype=torch.long, device=device)
        self.targets[:, local - 1 : local + T - 1] = put([x[p : p + T] for x, p in zip(streams, starts)])


def score_blocks(runner, queries, conditions):
    """Branch at the history boundary. Every condition then writes the same local prefix."""
    saved, out = runner.snapshot(), {}
    for name, state in conditions.items():
        runner.memory.state = {k: v.clone() for k, v in state.items()}
        runner.prefix = runner.prefix.empty(runner.batch, runner.window, runner.device)
        runner.segment(queries.visible, queries.full)
        nll = runner.segment(queries.query, queries.mask, targets=queries.targets)["nll"]
        out[name] = nll[:, queries.local - 1 : queries.local + queries.T - 1].cpu().numpy()
    runner.restore(saved)
    return out


def rounded_store(state, bits):
    """Round the matrix after writing a segment. Preserve its other state in FP32."""
    m = state["M"]
    return dict(state, M=m.bfloat16().float() if bits == 16 else rounded(m, bits, -1))


@torch.no_grad()
def evaluate_memory(model, heldout, corpus, *, bits=32, max_batch=8):
    """Per-token NLL with the document's own memory, a same-domain donor, and an empty store."""
    device, W = model.get_input_embeddings().weight.device, heldout["segment"]
    width, starts, donor = (
        heldout["local_context"] + heldout["visible_prefix"],
        heldout["target_starts"],
        donor_map(heldout),
    )
    ends = {p - width: i for i, p in enumerate(starts)}
    results = {}
    for group in donor_batches(heldout, max_batch):
        streams = [tokens_of(corpus, heldout, s) for s in group]
        index = torch.tensor([group.index(donor[s]) for s in group], device=device)
        runner = SegmentRunner(model, len(group), W)
        rows = {s: {} for s in group}
        for position in range(0, max(ends) + 1, W):
            if position in ends:
                b, own = ends[position], runner.memory.state
                conditions = dict(
                    own=own,
                    swapped={k: v.index_select(0, index) for k, v in own.items()},
                    empty=runner.memory.store.init_state(len(group), device),
                )
                for name, nll in score_blocks(
                    runner, Queries(heldout, streams, [starts[b]] * len(group), device, W), conditions
                ).items():
                    for lane, s in enumerate(group):
                        rows[s].setdefault(name, [None] * len(starts))[b] = nll[lane].tolist()
            if position == max(ends):
                break
            x = torch.as_tensor(np.stack([s[position : position + W] for s in streams]), device=device)
            runner.segment(x, torch.ones_like(x, dtype=torch.bool))
            if bits != 32:
                runner.memory.state = rounded_store(runner.memory.state, bits)
        results.update(rows)
    return results


@torch.no_grad()
def evaluate_restarted(model, heldout, corpus, limits, *, max_batch=8, lanes=16, progress=None):
    """The store starts empty exactly ``limit`` tokens before every block's window. ``limits``: (limit, stride) pairs; a
    limit is scored on every ``stride``-th block. Conditions 'own@512', 'swapped@512' and so on."""
    device, W = model.get_input_embeddings().weight.device, heldout["segment"]
    width, starts, donor = (
        heldout["local_context"] + heldout["visible_prefix"],
        heldout["target_starts"],
        donor_map(heldout),
    )
    results = {s["id"]: {} for s in heldout["streams"]}
    for group in donor_batches(heldout, max_batch):
        tokens = {s: tokens_of(corpus, heldout, s) for s in group}
        at_once = max(1, lanes // len(group))
        for limit, stride in limits:
            if limit % W or limit > min(starts) - width:
                raise ValueError("A limit must be a multiple of the segment and fit before the first block")
            blocks = range(0, len(starts), stride)
            for part in (blocks[i : i + at_once] for i in range(0, len(blocks), at_once)):
                pairs = [(s, b) for b in part for s in group]
                index = torch.tensor([pairs.index((donor[s], b)) for s, b in pairs], device=device)
                runner = SegmentRunner(model, len(pairs), W)
                for offset in range(0, limit, W):
                    x = torch.as_tensor(
                        np.stack([tokens[s][starts[b] - width - limit + offset :][:W] for s, b in pairs]),
                        device=device,
                    )
                    runner.segment(x, torch.ones_like(x, dtype=torch.bool))
                own = runner.memory.state
                conditions = dict(own=own, swapped={k: v.index_select(0, index) for k, v in own.items()})
                queries = Queries(heldout, [tokens[s] for s, _ in pairs], [starts[b] for _, b in pairs], device, W)
                for name, nll in score_blocks(runner, queries, conditions).items():
                    for lane, (s, b) in enumerate(pairs):
                        results[s].setdefault(f"{name}@{limit}", [None] * len(starts))[b] = nll[lane].tolist()
                if progress:
                    progress(group=group, limit=limit, block=part[-1])
    return results
