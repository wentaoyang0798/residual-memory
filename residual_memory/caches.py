"""Equal-storage KV evaluation with asymmetric group quantization following KIVI.
BF16 scales and offsets are included for every group, including partial groups.
"""

import contextlib
import math

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from . import kv_baselines as kv
from .segments import autocast

GROUP = 64
BITS = (16, 8, 4, 2)
BUDGET = 52_551_692


def kv_bytes(tokens, bits, indexed=False):
    """36 layers, 8 KV heads, 128 channels. Packed K and V plus bfloat16 scale/offset per group.

    K groups run over token positions, V groups over channels. Charge partial groups too.
    Charge a 32-bit position per token per head per layer for indexed policies only.
    """
    if bits not in BITS or tokens < 0:
        raise ValueError("Invalid cache geometry")
    codes = tokens * 2 * 128 * bits // 8
    groups = 0 if bits == 16 else 128 * math.ceil(tokens / 64) + 2 * tokens
    return 8 + 36 * 8 * (codes + 4 * groups + (4 * tokens if indexed else 0))


def kv_tokens(budget, bits, indexed=False):
    low, high = 0, budget // (36 * 8 * 4) + 1
    while low + 1 < high:
        n = (low + high) // 2
        if kv_bytes(n, bits, indexed) <= budget:
            low = n
        else:
            high = n
    return low


def rounded(x, bits, dim, group=GROUP):
    """``x`` rounded to ``bits`` with one scale and offset per ``group`` entries along ``dim``. The
    scale and offset are stored as the bfloat16 numbers the byte charge counts, and used as stored."""
    if bits >= 16:
        return x
    levels = 2**bits - 1
    out = []
    for part in x.float().split(group, dim):
        low, high = part.amin(dim, keepdim=True), part.amax(dim, keepdim=True)
        scale = (high - low).clamp_min(1e-12) / levels
        low, scale = low.bfloat16().float(), scale.bfloat16().float().clamp_min(1e-12)
        out.append(((part - low) / scale).round().clamp(0, levels) * scale + low)
    return torch.cat(out, dim).to(x.dtype)


def rounded_layers(layers, bits):
    """Keys [1, heads, tokens, channels] grouped along the tokens, values grouped along the channels."""
    return [(rounded(k, bits, 2), rounded(v, bits, 3)) for k, v in layers]


def as_cache(layers):
    cache = DynamicCache()
    for i, (keys, values) in enumerate(layers):
        cache.update(keys, values, i)
    return cache


def layers_of(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


@torch.no_grad()
def run_caches(
    model,
    heldout,
    corpus,
    *,
    settings,
    policies=kv.POLICIES,
    caps=((None, 1),),
    progress=None,
    foreign_sliding=False,
):
    """NLL per stream and 'policy@cap/b<bits>k<tokens>': a list over blocks (None where not scored).

    ``caps``: (history limit or None, stride); a limit is scored on every ``stride``-th block. Under a limit the cache
    sees exactly the ``limit`` tokens before the window, in a fresh forward for SnapKV and H2O.
    With foreign_sliding, only the sliding prefill uses the same-age partner. The window stays local."""
    if foreign_sliding:
        if tuple(policies) != ("sliding",):
            raise ValueError("Foreign cache requires the sliding policy alone")
        streams = {s["id"]: s for s in heldout["streams"]}
        for sid, s in streams.items():
            peer = streams.get(s["donor"])
            if not peer or sid == s["donor"] or peer["donor"] != sid or peer["domain"] != s["domain"]:
                raise ValueError("Expected distinct same-domain document pairs")
    device = model.get_input_embeddings().weight.device
    kernels = contextlib.nullcontext
    if device.type == "cuda":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        kernels = lambda: sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    T, width = heldout["target_tokens"], heldout["local_context"] + heldout["visible_prefix"]
    starts = heldout["target_starts"]
    scored = [p for p in policies if p in ("snapkv", "h2o")]
    budgets = sorted({tokens for _, tokens in settings})
    results = {}

    def prefill(tokens):
        cache = DynamicCache()
        with kernels():
            model.model(
                input_ids=tokens[None],
                position_ids=torch.arange(len(tokens), device=device)[None],
                past_key_values=cache,
                use_cache=True,
            )
        return layers_of(cache)

    def record(ids, cuts, targets):
        """Layers of one forward over ``ids`` and, per cut, the SnapKV scores and H2O mass."""
        observe = [
            torch.arange(max(c, p - kv.OBSERVE), p, device=device) if "snapkv" in scored and c > 0 else None
            for c, p in zip(cuts, targets)
        ]
        mass = torch.arange(0, max(cuts), kv.H2O_STRIDE, device=device) if "h2o" in scored else None
        layers, snap, heavy = kv._record_forward(model, ids, cuts, observe, mass, kernels)
        return layers, dict(snapkv=snap, h2o=heavy)

    with autocast(device), kv.recording(model):
        for stream in heldout["streams"]:
            ids = torch.as_tensor(
                np.asarray(corpus.tokens(stream["id"])[: heldout["prefix_tokens"]], dtype=np.int64), device=device
            )
            history = ids
            if foreign_sliding:
                history = torch.as_tensor(
                    np.asarray(corpus.tokens(stream["donor"])[: heldout["prefix_tokens"]], dtype=np.int64),
                    device=device,
                )
                if len(history) != heldout["prefix_tokens"] or len(ids) != len(history):
                    raise ValueError("Incomplete paired histories")
            cuts = [p - width for p in starts]
            full = (
                record(ids[: max(starts)], cuts, starts)
                if scored and any(cap is None for cap, _ in caps)
                else None
            )
            row = {}
            for b, (p, cut) in enumerate(zip(starts, cuts)):
                targets, window = ids[p : p + T], ids[cut : p + T - 1]
                rows = torch.arange(width - 1, width - 1 + T, device=device)
                for cap, stride in caps:
                    if b % stride:
                        continue
                    start = 0 if cap is None else max(0, cut - cap)
                    recorded, offset, index = full, 0, b
                    if cap is not None and scored and cut > start:
                        recorded, offset, index = record(ids[start:p], [cut - start], [p - start]), start, 0
                    for policy in policies:
                        for tokens in budgets:
                            # ``first`` is the position of the window's first token, as the policy numbers positions.
                            if cut <= start:
                                layers, first = None, 0
                            elif policy == "sliding":
                                kept = history[max(start, cut - tokens) : cut]
                                layers, first = prefill(kept), len(kept)
                            elif policy == "streaming":
                                recent = min(tokens - kv.SINKS, cut - start)
                                kept = torch.cat(
                                    (ids[start : min(start + kv.SINKS, cut - recent)], ids[cut - recent : cut])
                                )
                                layers, first = prefill(kept), len(kept)
                            else:
                                values = {layer: v[index] for layer, v in recorded[1][policy].items()}
                                chosen = kv._select(0, cut - offset, tokens, values, policy, device)
                                layers, first = layers_of(kv._pruned_cache(recorded[0], chosen)), cut - offset
                            for bits, _ in (s for s in settings if s[1] == tokens):
                                cache = as_cache(rounded_layers(layers, bits)) if layers is not None else None
                                nll = kv._score(
                                    model,
                                    window,
                                    torch.arange(first, first + len(window), device=device),
                                    targets,
                                    rows,
                                    cache,
                                )
                                tag = f"{policy}@{'full' if cap is None else cap}/b{bits}k{tokens}"
                                if foreign_sliding:
                                    tag = "foreign/" + tag
                                row.setdefault(tag, [None] * len(starts))[b] = nll
                    del recorded
                if progress:
                    progress(stream=stream["id"], block=b)
            results[stream["id"]] = row
            del full
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results
