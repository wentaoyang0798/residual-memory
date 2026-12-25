"""Byte-matched KV-cache baselines on the held-out set.

The frozen model scores each block's targets from the same 384-token window the memory sees in context, plus ``budget``
tokens of the earlier history kept in its KV cache by a compression policy. With Qwen3-4B's bf16 cache (36 layers x
8 KV heads x 128 dims x K and V x 2 bytes = 147,456 bytes per token), 356 tokens match the memory's 52.5 MB.

* ``sliding``: the ``budget`` tokens just before the window;
* ``streaming`` (StreamingLLM, Xiao et al. 2024): 4 attention-sink tokens at the start of the history plus the most
  recent ``budget - 4``, positions renumbered contiguously;
* ``snapkv`` (Li et al. 2024): per layer and KV head, the history positions most attended by the last 32 tokens before
  the first target (scores summed over the head group, average-pooled over 7 neighbours), at their original positions;
* ``h2o`` (Zhang et al. 2023): per layer and KV head, ``budget // 2`` heavy hitters by attention mass accumulated from
  every 64th history query (a strided approximation of H2O's accumulation, which is otherwise quadratic at 128k) plus
  the most recent ``budget - budget // 2`` tokens, at their original positions.

``cap`` limits the history a policy may draw on to the ``cap`` tokens before each block's window. A capped SnapKV or
H2O cache comes from a fresh forward over the capped history only, so its first tokens act as the attention sink.
Attention scores are recorded by an attention function registered with transformers' ``AttentionInterface`` that wraps
SDPA, during one forward over the stream.
"""

import contextlib

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

POLICIES = ("sliding", "streaming", "snapkv", "h2o")
SINKS, OBSERVE, POOL, H2O_STRIDE = 4, 32, 7, 64
RECORDING = "kv_score_recording"


class _Recorder:
    plan = None  # dict(cuts, observe: per block query rows or None, mass_rows) while recording
    scores, mass = {}, {}


RECORDER = _Recorder()


def _group_weights(query, key, rows, scaling):
    """Softmax weights of query ``rows`` (absolute positions) over keys 0..row, summed over rows and over each KV head's
    query heads: [kv_heads, max(rows) + 1]."""
    heads, kv = query.shape[1], key.shape[1]
    limit = int(rows.max()) + 1
    k = key[0, :, :limit].float()
    q = query[0, :, rows].float().unflatten(0, (kv, heads // kv)).flatten(1, 2)
    logits = (q @ k.transpose(-1, -2)) * scaling
    logits.masked_fill_(
        torch.arange(limit, device=k.device)[None, None, :] > rows.repeat(heads // kv)[None, :, None],
        float("-inf"),
    )
    return logits.softmax(-1).sum(1)


def _record(module, query, key, row_batch=64):
    plan = RECORDER.plan
    if plan is None:
        return
    layer = module.layer_idx
    scores, masses = RECORDER.scores.setdefault(layer, {}), RECORDER.mass.setdefault(layer, {})
    for b, rows in enumerate(plan["observe"]):
        if rows is not None:
            scores[b] = _group_weights(query, key, rows, module.scaling)[:, : plan["cuts"][b]].cpu()
    if plan["mass_rows"] is None:
        return
    running, done = torch.zeros(key.shape[1], key.shape[2], device=key.device), 0
    for b in sorted(range(len(plan["cuts"])), key=lambda i: plan["cuts"][i]):
        cut = plan["cuts"][b]
        rows = plan["mass_rows"][(plan["mass_rows"] >= done) & (plan["mass_rows"] < cut)]
        for start in range(0, len(rows), row_batch):
            weights = _group_weights(query, key, rows[start : start + row_batch], module.scaling)
            running[:, : weights.shape[1]] += weights
        done = max(done, cut)
        masses[b] = running[:, :cut].cpu()


def recording_attention(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    _record(module, query, key)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


@contextlib.contextmanager
def recording(model):
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

    AttentionInterface.register(RECORDING, recording_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(RECORDING, sdpa_mask)
    previous = model.config._attn_implementation
    model.config._attn_implementation = RECORDING
    try:
        yield
    finally:
        model.config._attn_implementation = previous
        RECORDER.plan = None


def _record_forward(model, ids, cuts, observe_rows, mass_rows, kernels):
    """One forward over ``ids`` from position 0 recording SnapKV scores and H2O mass for each cut; returns the cache."""
    RECORDER.scores, RECORDER.mass = {}, {}
    RECORDER.plan = dict(cuts=cuts, observe=observe_rows, mass_rows=mass_rows)
    cache = DynamicCache()
    try:
        with kernels():
            model.model(
                input_ids=ids[None],
                position_ids=torch.arange(len(ids), device=ids.device)[None],
                past_key_values=cache,
                use_cache=True,
            )
    finally:
        RECORDER.plan = None
    scores, mass = RECORDER.scores, RECORDER.mass
    RECORDER.scores, RECORDER.mass = {}, {}
    return [(layer.keys, layer.values) for layer in cache.layers], scores, mass


def _select(start, end, budget, values, policy, device):
    """Per layer, sorted kept positions [kv, n] within [start, end) from SnapKV scores or H2O mass."""
    available = end - start
    n = min(budget, available)
    chosen = {}
    for layer, v in values.items():
        part = v[:, start:end].to(device)
        if policy == "snapkv":
            pooled = F.avg_pool1d(part[:, None], POOL, stride=1, padding=POOL // 2)[:, 0, : part.shape[1]]
            top = pooled.topk(n, dim=-1).indices
        else:
            recent = min(n - n // 2, available)
            top = torch.arange(available - recent, available, device=device).expand(part.shape[0], -1)
            if n - recent:
                top = torch.cat((part[:, : available - recent].topk(n - recent, dim=-1).indices, top), dim=-1)
        chosen[layer] = (top + start).sort(-1).values
    return chosen


def _pruned_cache(layers, chosen):
    cache = DynamicCache()
    for i, (keys, values) in enumerate(layers):
        index = chosen[i][None, :, :, None].expand(keys.shape[0], -1, -1, keys.shape[-1])
        cache.update(keys.gather(2, index), values.gather(2, index), i)
    return cache


def _score(model, ids, positions, targets, rows, cache=None):
    out = model.model(
        input_ids=ids[None], position_ids=positions[None], past_key_values=cache, use_cache=cache is not None
    )
    logits = model.lm_head(out.last_hidden_state[0, rows]).float()
    return F.cross_entropy(logits, targets, reduction="none").cpu().tolist()
