"""FIFO of sparse quantized keys and integer word IDs.

Search is exact over the stored keys. Recompute the similarities of the
selected records in FP32 to train the query and the two match scalars.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ArchiveConfig:
    key_dim: int = 5120
    budget: int = 52_551_692
    units: int = 66
    neighbours: int = 16
    search_chunk: int = 2048

    def __post_init__(self):
        if not (1 <= self.units <= self.key_dim <= 32767) or self.capacity < 1:
            raise ValueError("The archive must fit at least one valid sparse key")

    @property
    def entry_bytes(self):
        return 3 * self.units + 4

    @property
    def overhead(self):
        return 8 + 4 * self.key_dim

    @property
    def capacity(self):
        return (self.budget - self.overhead) // self.entry_bytes


class ArchiveStore:
    def __init__(self, config: ArchiveConfig):
        self.config = config

    def init_state(self, batch, device=None):
        c, n = self.config, self.config.capacity
        state = dict(
            units=torch.zeros(batch, n, c.units, dtype=torch.int16, device=device),
            weights=torch.zeros(batch, n, c.units, dtype=torch.uint8, device=device),
            count=torch.zeros(batch, dtype=torch.int64, device=device),
        )
        state["last_query"] = torch.zeros(batch, c.key_dim, dtype=torch.float32, device=device)
        state["tokens"] = torch.zeros(batch, n, dtype=torch.int32, device=device)
        return state

    def state_bytes(self, batch=1):
        return batch * (self.config.capacity * self.config.entry_bytes + self.config.overhead)

    def write(self, state, keys, tokens, mask=None):
        """Store only valid keyed observations, skipping the initial unkeyed token."""
        c = self.config
        keys = keys.detach()
        valid = keys.amax(-1) > 0
        if mask is not None:
            valid = valid & mask
        if keys.shape[1] > c.capacity:
            raise ValueError("The archive is smaller than a segment")
        top, index = keys.topk(min(c.units, keys.shape[-1]), dim=-1)
        scaled = top.clamp_min(0) / top[..., :1].clamp_min(1e-12) * 255
        weights = scaled.round().to(torch.uint8)
        slots = (state["count"][:, None] + valid.long().cumsum(-1) - 1) % c.capacity
        lane, time = valid.nonzero(as_tuple=True)
        where = (lane, slots[lane, time])
        out = dict(state)
        out["units"] = state["units"].index_put(where, index[lane, time].to(torch.int16))
        out["weights"] = state["weights"].index_put(where, weights[lane, time])
        out["count"] = state["count"] + valid.sum(-1)
        out["tokens"] = state["tokens"].index_put(where, tokens[lane, time].to(torch.int32))
        return out

    @staticmethod
    def _unit_weights(weights, dtype=torch.float32):
        weights = weights.to(torch.float32)
        return (weights / weights.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(dtype)

    @torch.no_grad()
    def search(self, state, queries):
        """The best ``neighbours`` entries of every query by exact search: (scores, entry indices) [B,T,k]."""
        c = self.config
        batch, time, width = queries.shape
        filled = int(state["count"].clamp(max=c.capacity).max())
        k = c.neighbours
        best = torch.zeros(batch, time, k, device=queries.device)
        entry = torch.zeros(batch, time, k, dtype=torch.int64, device=queries.device)
        dtype = torch.float16 if queries.is_cuda else torch.float32
        q = queries.detach().to(dtype).transpose(1, 2)
        for start in range(0, filled, c.search_chunk):
            end = min(start + c.search_chunk, filled)
            dense = torch.zeros(batch, end - start, width, dtype=dtype, device=queries.device)
            dense.scatter_add_(
                2, state["units"][:, start:end].long(), self._unit_weights(state["weights"][:, start:end], dtype)
            )
            scores = torch.bmm(dense, q).transpose(1, 2).float()
            top, index = scores.topk(min(k, end - start), dim=-1)
            best, order = torch.cat((best, top), -1).topk(k, dim=-1)
            entry = torch.cat((entry, index + start), -1).gather(-1, order)
        return best, entry

    def match(self, state, queries, scale, threshold):
        """Retrieval with gradients to the queries, ``scale`` and ``threshold``. Returns (entries [B,T,k], weights over
        them summing to one, confidence [B,T,1]); confidence is zero where nothing overlaps the query."""
        found, entries = self.search(state, queries)
        batch, time, k = entries.shape
        flat = entries.reshape(batch, -1)
        rows = torch.arange(batch, device=entries.device)[:, None]
        units = state["units"][rows, flat].long().reshape(batch, time, -1)
        weights = self._unit_weights(state["weights"][rows, flat]).reshape(batch, time, k, -1)
        scores = (queries.gather(2, units).reshape(batch, time, k, -1) * weights).sum(-1)
        logits = torch.where(found > 0, scale * (scores - threshold), torch.full_like(scores, -1e4))
        logp = F.log_softmax(torch.cat((logits, torch.zeros_like(logits[..., :1])), -1), dim=-1)
        confidence = -torch.expm1(logp[..., -1:])
        return entries, torch.softmax(logits, -1), confidence

    def read(self, state, queries, scale, threshold, embedding):
        entries, weights, confidence = self.match(state, queries, scale, threshold)
        batch, time, k = entries.shape
        rows = torch.arange(batch, device=entries.device)[:, None]
        tokens, index = state["tokens"][rows, entries.reshape(batch, -1)].long().unique(return_inverse=True)
        value = F.embedding_bag(
            index.reshape(-1, k), embedding[tokens].float(), per_sample_weights=weights.reshape(-1, k), mode="sum"
        ).reshape(batch, time, -1)
        return value, confidence
