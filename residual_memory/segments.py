"""Segment-wise processing of parallel streams, and exact gradients through a window of segments by replay.

Each stream is read in segments of ``window`` (256) tokens. Besides its memory, a segment sees the raw tokens of the
previous ``window`` tokens of its stream through an ordinary KV cache that the frozen model builds afresh (the prefix
itself reads no memory). Positions restart at 0 at the prefix, so a segment never attends more than 2 * window tokens.

``SegmentRunner.replay_backward`` computes the exact gradient of a loss summed over S consecutive segments while holding
the activations of one segment at a time: a forward pass without gradients records the memory state at every segment
boundary, then segments are recomputed from last to first, back-propagating the loss together with the gradient
arriving at each segment's output state.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache

from .memory import memory_disabled


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


@dataclass
class RawPrefix:
    """The last ``window`` observed tokens of each stream, right-aligned (``count`` of them are real)."""

    ids: torch.Tensor
    mask: torch.Tensor
    count: torch.Tensor

    @classmethod
    def empty(cls, batch, window, device):
        return cls(
            torch.zeros(batch, window, dtype=torch.long, device=device),
            torch.zeros(batch, window, dtype=torch.bool, device=device),
            torch.zeros(batch, dtype=torch.long, device=device),
        )

    def clone(self):
        return RawPrefix(self.ids.clone(), self.mask.clone(), self.count.clone())

    def reset(self, rows):
        return RawPrefix(
            torch.where(rows[:, None], 0, self.ids), self.mask & ~rows[:, None], torch.where(rows, 0, self.count)
        )

    def append(self, inputs, mask):
        window = self.ids.shape[1]
        values, valid = torch.cat((self.ids, inputs), 1), torch.cat((self.mask, mask), 1)
        ranks = valid.long().cumsum(-1)
        total = ranks[:, -1]
        count = total.clamp(max=window)
        drop = (total - window).clamp(min=0)[:, None]
        keep = valid & (ranks > drop)
        destination = (ranks - drop - 1 + (window - count)[:, None]).clamp(0, window - 1)
        ids = torch.zeros_like(self.ids).scatter_add(1, destination, torch.where(keep, values, 0))
        return RawPrefix(ids, torch.arange(window, device=ids.device)[None] >= window - count[:, None], count)


class PrefixCache(DynamicCache):
    """A fixed, detached prefix KV cache: ``update`` returns prefix + current keys/values and stores nothing, so a
    recomputed (checkpointed) forward sees the same cache."""

    def __init__(self, cache):
        super().__init__(ddp_cache_data=[(layer.keys.detach(), layer.values.detach()) for layer in cache.layers])

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        return torch.cat((layer.keys, key_states), -2), torch.cat((layer.values, value_states), -2)


def token_nll(model, hidden, targets, chunk=128):
    """Per-token NLL (ignore index -100), running the output head in chunks (checkpointed when training)."""
    flat, gold = hidden.reshape(-1, hidden.shape[-1]), targets.reshape(-1)
    device = hidden.device

    def loss(h, y):
        with autocast(device):
            logits = model.lm_head(h)
        return F.cross_entropy(logits.float(), y, reduction="none", ignore_index=-100)

    out = []
    for start in range(0, len(flat), chunk):
        h, y = flat[start : start + chunk], gold[start : start + chunk]
        out.append(checkpoint(loss, h, y, use_reentrant=False) if torch.is_grad_enabled() else loss(h, y))
    return torch.cat(out).view_as(targets)


class SegmentRunner:
    def __init__(self, model, batch, window=256):
        self.model, self.memory, self.batch, self.window = model, model.residual_memory, batch, window
        self.device = model.get_input_embeddings().weight.device
        self.reset()

    def reset(self):
        self.memory.reset_state(self.batch, self.device)
        self.prefix = RawPrefix.empty(self.batch, self.window, self.device)

    def reset_rows(self, rows):
        if bool(rows.any()):
            self.prefix = self.prefix.reset(rows)
            self.memory.reset_rows(rows)

    def snapshot(self):
        return dict(
            state={k: v.detach().clone() for k, v in self.memory.state.items()}, prefix=self.prefix.clone()
        )

    def restore(self, snapshot):
        self.memory.state = {k: v.clone() for k, v in snapshot["state"].items()}
        self.prefix = snapshot["prefix"].clone()

    @torch.no_grad()
    def _prefix_cache(self):
        prefix = self.prefix
        positions = (prefix.mask.long().cumsum(-1) - 1).clamp(min=0)
        with memory_disabled(self.model), autocast(self.device):
            out = self.model.model(
                input_ids=prefix.ids, attention_mask=prefix.mask.long(), position_ids=positions, use_cache=True
            )
        return PrefixCache(out.past_key_values)

    def forward_segment(self, inputs, mask, *, memory=True):
        """Last hidden states of one segment given the raw prefix; with ``memory`` the segment reads and writes the
        store. The raw prefix is advanced either way."""
        cache = self._prefix_cache() if bool(self.prefix.mask.any()) else None
        positions = self.prefix.count[:, None] + torch.arange(inputs.shape[1], device=self.device)[None]
        if cache is None:
            attention = mask.long()
        elif (
            self.model.config._attn_implementation == "sdpa" and bool(self.prefix.mask.all()) and bool(mask.all())
        ):
            from torch.nn.attention.bias import causal_lower_right  # lets SDPA keep its fused kernels

            attention = {"full_attention": causal_lower_right(inputs.shape[1], self.window + inputs.shape[1])}
        else:
            attention = torch.cat((self.prefix.mask, mask), 1).long()
        self.memory.token_mask, self.memory.token_ids, self.memory.enabled = mask, inputs, memory
        try:
            with autocast(self.device):
                out = self.model.model(
                    input_ids=inputs,
                    attention_mask=attention,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=False,
                )
            if memory:
                self.memory.finish()
            elif "last_query" in self.memory.state:
                # A skipped forward advances the raw stream without computing its final query.
                self.memory.state = dict(
                    self.memory.state,
                    last_query=torch.where(mask.any(1, keepdim=True), 0.0, self.memory.state["last_query"]),
                )
        finally:
            self.memory.enabled = False
            self.memory.token_mask = self.memory.token_ids = None
        self.prefix = self.prefix.append(inputs, mask)
        return out.last_hidden_state

    def segment(
        self,
        inputs,
        mask,
        *,
        targets=None,
        weights=None,
        resets=None,
        resets_after=None,
        memory=True,
        return_hidden=False,
    ):
        """Process one segment [batch, window]. Returns per-token NLL (if targets), the weighted NLL sum and, with
        ``return_hidden``, the last hidden states."""
        if resets is not None:
            self.reset_rows(resets)
        hidden = None
        if not bool(mask.any()):
            nll = None if targets is None else torch.zeros(targets.shape, device=self.device)
            weighted = None if targets is None else torch.zeros((), device=self.device)
        else:
            hidden = self.forward_segment(inputs, mask, memory=memory)
            nll = weighted = None
            if targets is not None:
                nll = token_nll(self.model, hidden, targets)
                w = (targets != -100).float() if weights is None else weights
                weighted = (nll * w).sum()
        if resets_after is not None:
            self.reset_rows(resets_after)
        return dict(nll=nll, weighted_sum=weighted, **(dict(hidden=hidden) if return_hidden else {}))

    def replay_backward(self, batch):
        """Accumulate parameter gradients of sum_s sum_t w_st nll_st / sum w over a packet of S segments.

        batch: inputs, targets, mask [S, B, T]; resets, resets_after [S, B] bool; optional weights [S, B, T].
        An optional retrieval mask adds 0.15 times the selected NLL sum divided by max(64, selected count).
        The trace reports the two loss terms separately, before the 0.15 multiplier.
        Memory and prefix state continue from the runner's current state and end where a plain forward would.
        Returns the weighted loss, the unweighted mean NLL and the number of targets."""
        inputs, targets, mask = batch["inputs"], batch["targets"], batch["mask"]
        weights = batch.get("weights")
        if weights is None:
            weights = (targets != -100).float()
        denominator = float(weights.sum())
        selected = batch.get("retrieval")
        trace = {}
        if selected is not None:
            selected = selected & (targets != -100)
            trace.update(retrieval_count=int(selected.sum()), retrieval_loss=0.0)
            retrieval_denominator = max(64, trace["retrieval_count"])
            extra = selected.float() * (0.15 / retrieval_denominator)
        segments = len(inputs)
        boundaries = []
        with torch.no_grad():
            for s in range(segments):
                boundaries.append(self.snapshot())
                self.segment(inputs[s], mask[s], resets=batch["resets"][s], resets_after=batch["resets_after"][s])
            final = self.snapshot()
        adjoint, total, nll_sum = None, 0.0, 0.0
        for s in reversed(range(segments)):
            leaves = {
                k: v.clone().requires_grad_(v.is_floating_point()) for k, v in boundaries[s]["state"].items()
            }
            self.memory.state = dict(leaves)
            self.prefix = boundaries[s]["prefix"].clone()
            out = self.segment(
                inputs[s],
                mask[s],
                targets=targets[s],
                weights=weights[s],
                resets=batch["resets"][s],
                resets_after=batch["resets_after"][s],
            )
            tensors, grads = [], []
            if out["weighted_sum"] is not None and out["weighted_sum"].requires_grad:
                objective = out["weighted_sum"] / denominator
                total += float(objective.detach())
                if selected is not None:
                    trace["retrieval_loss"] += (
                        float((out["nll"].detach() * selected[s]).sum()) / retrieval_denominator
                    )
                    objective = objective + (out["nll"] * extra[s]).sum()
                nll_sum += float((out["nll"].detach() * (targets[s] != -100)).sum())
                tensors.append(objective)
                grads.append(torch.ones_like(objective))
            if adjoint is not None:
                for name, grad in adjoint.items():
                    value = self.memory.state[name]
                    if value.requires_grad:
                        tensors.append(value)
                        grads.append(grad)
            if tensors:
                torch.autograd.backward(tensors, grads)
            adjoint = {
                k: (torch.zeros_like(v) if v.grad is None else v.grad)
                for k, v in leaves.items()
                if v.is_floating_point()
            }
            self.memory.state = None
            del out, tensors, grads, leaves
        self.restore(final)
        count = int((targets != -100).sum())
        return dict(weighted_loss=total, loss=nll_sum / max(count, 1), targets=count, **trace)
