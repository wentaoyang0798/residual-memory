"""Long-context token weights for the training loss, after LongCE (Fang et al., 2024, "What is Wrong with Perplexity
for Long-context Language Modeling?").

For every input position p of a training episode the frozen model gives two losses for predicting token p:

* ``short``: with the context a training segment sees, the 256-token segment holding p after the 256 tokens before it
  (segments start at multiples of 256 from the episode start), so at most 512 tokens;
* ``long``: with a long bounded context, windows of 32,768 tokens advancing by 24,576, each position scored in the
  first window giving it at least 8,192 tokens of context (or its whole prefix).

The weight is ``exp(clip(short - long, log 0.2, log 5))``: tokens a long context predicts much better count up to five
times, tokens it predicts worse down to a fifth. Weights are normalised to sum to one in every packet.

The optional retrieval term uses the same frozen scores to select distant repeats with a reachable earlier write.
Its loss has a separate denominator, so it leaves the LongCE gradient scale unchanged.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import run_starts

SEGMENT, PREFIX, LONG, STRIDE, LOW, HIGH = 256, 256, 32768, 24576, 0.2, 5.0


@torch.no_grad()
def _nll(model, ids, chunk=1024):
    """Losses for ids[:, 1:] given each prefix, for rows of equal length (no padding)."""
    from contextlib import nullcontext

    kernel = nullcontext()
    if ids.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kernel = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    out = torch.empty(ids.shape[0], ids.shape[1] - 1, dtype=torch.float32, device=ids.device)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if ids.is_cuda else nullcontext()
    with kernel, autocast:
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        for start in range(0, ids.shape[1] - 1, chunk):
            end = min(start + chunk, ids.shape[1] - 1)
            logits = model.lm_head(hidden[:, start:end]).float()
            out[:, start:end] = F.cross_entropy(
                logits.transpose(1, 2), ids[:, start + 1 : end + 1], reduction="none"
            )
    return out


def short_nll(model, tokens, rows=32):
    """Loss for each position with the training context (segment plus raw prefix). tokens: 1-D int array."""
    device = model.get_input_embeddings().weight.device
    out = np.full(len(tokens), np.nan, dtype=np.float32)
    jobs = [(max(0, s - PREFIX), s, min(s + SEGMENT, len(tokens))) for s in range(0, len(tokens), SEGMENT)]
    for i in range(0, len(jobs), rows):
        group = jobs[i : i + rows]
        width = max(end - ctx for ctx, _, end in group)
        ids = torch.zeros(len(group), width, dtype=torch.long)  # right padding never reaches earlier positions
        for r, (ctx, _, end) in enumerate(group):
            ids[r, : end - ctx] = torch.as_tensor(np.asarray(tokens[ctx:end], dtype=np.int64))
        losses = _nll(model, ids.to(device)).cpu().numpy()
        for r, (ctx, start, end) in enumerate(group):
            first = max(start, 1)
            out[first:end] = losses[r, first - 1 - ctx : end - 1 - ctx]
    return out


def long_nll(model, tokens, bound=LONG, stride=STRIDE):
    device = model.get_input_embeddings().weight.device
    out = np.full(len(tokens), np.nan, dtype=np.float32)
    start = 0
    while True:
        end = min(start + bound, len(tokens))
        ids = torch.as_tensor(np.asarray(tokens[start:end], dtype=np.int64))[None].to(device)
        losses = _nll(model, ids)[0].cpu().numpy()
        first = 1 if start == 0 else start + bound - stride
        out[first:end] = losses[first - 1 - start : end - 1 - start]
        if end == len(tokens):
            return out
        start += stride


def token_weights(short, long, floor=LOW, cap=HIGH):
    """exp(clip(short - long, log floor, log cap)), by default log 0.2 and log 5; 1 where a loss is missing (the first
    position)."""
    if not 0 < floor <= 1 <= cap:
        raise ValueError("Expected 0 < floor <= 1 <= cap")
    gap = np.asarray(short, dtype=np.float64) - np.asarray(long, dtype=np.float64)
    weights = np.exp(np.clip(gap, math.log(floor), math.log(cap)))
    return np.where(np.isfinite(gap), weights, 1.0).astype(np.float32)


def retrieval_evidence(tokens, short, long, starts, chunks, *, carry_query=False):
    """For one contiguous lane fragment yield (prediction, prior value, matching bigram).

    Coordinates are episode input offsets. A prediction at t-1 scores the value at t.
    The older occurrence must have had a write key and be reachable by packet replay.
    A continued packet may start with a carried key. Its value still has to be in this packet.
    """
    left, right = chunks[0]["start"], chunks[-1]["start"] + chunks[-1]["length"]
    if any(a["start"] + a["length"] != b["start"] for a, b in zip(chunks, chunks[1:])):
        raise ValueError("split the lane at discontinuities")
    if right - left <= 512:
        return
    can_write = np.ones(right - left, dtype=bool)
    for c in chunks:
        pos = c["start"]
        if not carry_query or starts[pos] == pos:
            can_write[pos - left] = False
    end = min(right + 1, len(tokens))
    first = left + 513
    candidates = (short[first:end] - long[first:end] > 2) & (long[first:end] < 2)
    for t in first + np.flatnonzero(candidates):
        if starts[t] > t - 513 or tokens[t] in tokens[t - 512 : t]:
            continue
        lo = max(left, int(starts[t]))
        hits = np.flatnonzero((tokens[lo : t - 512] == tokens[t]) & can_write[lo - left : t - 512 - left])
        if len(hits):
            pos = lo + int(hits[-1])
            same = pos >= lo + 2 and np.array_equal(tokens[pos - 2 : pos], tokens[t - 2 : t])
            yield int(t - 1), pos, bool(same)


class EpisodeWeights:
    """Token weights for training packets from saved per-episode losses (``residual_memory.score``), clipped to
    [``floor``, ``cap``] (the paper's 0.2 and 5 by default)."""

    def __init__(self, files, floor=LOW, cap=HIGH):
        if not 0 < floor <= 1 <= cap:
            raise ValueError("Expected 0 < floor <= 1 <= cap")
        self.floor, self.cap = float(floor), float(cap)
        self.sources = {}
        for path in files:
            with np.load(path) as archive:
                for key in archive.files:
                    self.sources.setdefault(key.rsplit("/", 1)[0], path)
        self._cache = {}

    def _scores(self, eid):
        if eid not in self._cache:
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
            with np.load(self.sources[eid]) as archive:
                short, long = archive[f"{eid}/short"].astype(np.float32), archive[f"{eid}/long"].astype(np.float32)
            self._cache[eid] = token_weights(short, long, self.floor, self.cap), short, long
        return self._cache[eid]

    def episode(self, eid):
        return self._scores(eid)[0]

    def retrieval_mask(self, packet, batcher, *, carry_query=False):
        """Select valid predictions with a distant repeat in the same source, lane and replay packet."""
        selected = torch.zeros_like(packet["targets"], dtype=torch.bool)
        groups = {}
        for c in packet["chunks"]:
            groups.setdefault((c["lane"], c["episode"]), []).append(c)
        for (lane, eid), chunks in groups.items():
            if chunks[-1]["start"] + chunks[-1]["length"] - chunks[0]["start"] <= 512:
                continue
            tokens, _ = batcher._arrays(eid)
            _, short, long = self._scores(eid)
            starts = run_starts(batcher.episodes[eid])
            for at, pos, _ in retrieval_evidence(tokens, short, long, starts, chunks, carry_query=carry_query):
                c = next(c for c in chunks if c["start"] <= at < c["start"] + c["length"])
                index = c["segment"], lane, at - c["start"]
                gold = int(packet["targets"][index])
                if gold == -100:
                    continue
                if gold != tokens[pos]:
                    raise ValueError(f"Target at {eid} offset {at} differs from the earlier write")
                selected[index] = True
        return selected

    def packet(self, packet):
        """Normalised weights [S, B, T] for a packet from ``LaneBatcher.next``."""
        weights = torch.zeros(packet["targets"].shape, dtype=torch.float32)
        for c in packet["chunks"]:
            w = self.episode(c["episode"])[
                c["start"] + 1 : c["start"] + 1 + c["length"]
            ]  # target i predicts input i + 1
            weights[c["segment"], c["lane"], : len(w)] = torch.from_numpy(np.ascontiguousarray(w))
        weights = torch.where(packet["targets"] != -100, weights, torch.zeros_like(weights))
        total = float(weights.sum())
        return weights / total if total else weights
