"""Exact, equal-storage kNN-LM with one causal context-to-token association per observation."""

import math

import torch
import torch.nn.functional as F

from .caches import BUDGET
from .evaluation import Queries, donor_batches, donor_map, tokens_of
from .segments import RawPrefix, SegmentRunner


class NoMemory:
    """The attributes ``SegmentRunner`` reads on ``model.residual_memory``, for a bare backbone. The
    runner then applies the local-context rule with nothing stored."""

    enabled = False

    def __init__(self):
        self.state, self.token_mask, self.token_ids = {}, None, None

    def reset_state(self, batch, device):
        self.state = {}

    def reset_rows(self, rows):
        pass

    def finish(self):
        raise RuntimeError("kNN-LM never writes through the model")


def attach(model):
    memory = getattr(model, "residual_memory", None)
    if memory is None:
        model.residual_memory = NoMemory()
    elif not isinstance(memory, NoMemory):
        raise ValueError("kNN-LM runs on the bare backbone")
    return model


class KeyHook:
    """Records the input of the last decoder layer's MLP at every forward: kNN-LM's key, [batch, length, hidden]."""

    def __init__(self, model):
        self.module, self.keys, self.handle = model.model.layers[-1].mlp, None, None

    def _record(self, module, args):
        self.keys = args[0].detach()

    def __enter__(self):
        self.handle = self.module.register_forward_pre_hook(self._record)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        self.handle = None


def run(runner, hook, ids, mask):
    """One segment under the local-context rule with nothing stored: last hidden states and keys [B, W, D]. The
    runner's raw prefix advances."""
    hidden = runner.forward_segment(ids, mask, memory=False)
    return hidden, hook.keys


def lm_logp(model, hidden):
    """log p_LM from last hidden states, as ``token_nll`` computes them (the bfloat16 head, float32 softmax)."""
    head = model.lm_head
    return F.log_softmax(head(hidden.to(head.weight.dtype)).float(), -1)


def distances(query, keys, norms=None):
    """Squared L2 [Q, N] in float32: |q|^2 - 2 q.k + |k|^2, clamped at zero."""
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("TF32 would round the distances")
    q = query.float()
    k = keys.float()
    norms = k.pow(2).sum(-1) if norms is None else norms
    return torch.addmm(q.pow(2).sum(-1, keepdim=True) + norms[None], q, k.T, alpha=-2).clamp_min_(0)


def mixed(keys, values, query, gold, local):
    d = distances(query, keys)
    dist, index = d.topk(min(1024, d.shape[-1]), largest=False)
    matches = values[index] == gold[:, None]
    p = ((-dist / 256).softmax(-1) * matches).sum(-1)
    return -torch.logaddexp(local + math.log(0.91), p.log() + math.log(0.09))


@torch.no_grad()
def knn_scores(model, panels):
    """Carry the preceding key across every boundary, including the branch to the local prefix."""
    attach(model)
    device = model.get_input_embeddings().weight.device
    entry = 2 * model.config.hidden_size + 4
    capacity = (BUDGET - 8 - 2 * model.config.hidden_size) // entry
    results = {}
    with KeyHook(model) as hook:
        for spec, corpus in panels:
            w = spec["segment"]
            ends = {p - w - spec["local_context"]: p for p in spec["target_starts"]}
            for group in donor_batches(spec, 8):
                loans = donor_map(spec)
                streams = [tokens_of(corpus, spec, s) for s in group]
                tokens = torch.stack([torch.as_tensor(x, device=device) for x in streams])
                runner = SegmentRunner(model, len(group), w)
                mask = torch.ones(len(group), w, device=device, dtype=torch.bool)
                keys = None
                for s in group:
                    results[s] = dict(own=[], empty=[], swapped=[])
                for pos in range(0, max(ends) + 1, w):
                    if pos in ends:
                        p = ends[pos]
                        block = Queries(spec, streams, [p] * len(group), device, w)
                        saved = runner.prefix.clone()
                        runner.prefix = RawPrefix.empty(len(group), w, device)
                        _, visible = run(runner, hook, block.visible, mask)
                        hidden, query = run(runner, hook, block.query, block.mask)
                        runner.prefix = saved
                        sl = slice(block.local - 1, block.local + block.T - 1)
                        gold = block.targets[:, sl]
                        logp = lm_logp(model, hidden[:, sl]).gather(-1, gold[..., None]).squeeze(-1)
                        keep = capacity - w + 1
                        for i, s in enumerate(group):
                            for name, j in [("own", i), ("swapped", group.index(loans[s])), ("empty", None)]:
                                k = visible[i, :-1].bfloat16()
                                v = block.visible[i, 1:]
                                if j is not None:
                                    k = torch.cat([keys[j, -keep:], k])
                                    v = torch.cat([tokens[j, max(1, pos - keep + 1) : pos], block.visible[i]])
                                nll = mixed(k, v, query[i, sl], gold[i], logp[i])
                                results[s][name].append(nll.cpu().tolist())
                    if pos == max(ends):
                        break
                    _, new = run(runner, hook, tokens[:, pos : pos + w], mask)
                    keys = new.bfloat16() if keys is None else torch.cat([keys, new.bfloat16()], 1)[:, -capacity:]
    return results
