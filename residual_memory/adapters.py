"""Evaluate the released delta-mem and LSTMem adapters with causal SDPA and PyTorch scans.
Give each model its own native state, then discard the historical KV cache before scoring.
"""

import contextlib
import sys

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from .common import MODEL, REVISION
from .evaluation import donor_map, tokens_of

BLOCK = 2048
CAUSAL = "causal_without_mask"


def causal_attention(module, query, key, value, attention_mask, **kwargs):
    from torch.nn.attention.bias import causal_lower_right
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if attention_mask is not None:
        raise ValueError("Only unpadded rows are supported")
    new, total = query.shape[2], key.shape[2]
    bias = causal_lower_right(new, total) if 1 < new < total else None  # otherwise causal, or one new token
    return sdpa_attention_forward(module, query, key, value, bias, **kwargs)


def use_causal_attention(model):
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

    AttentionInterface.register(CAUSAL, causal_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(CAUSAL, lambda *args, **kwargs: None)
    model.config._attn_implementation = CAUSAL


def affine_scan(state, q, k, v, keep, erase, write, token_mask=None, chunk=256):
    """delta-mem's recurrence S <- keep S - erase (S k) k^T + write v k^T, row-wise gains, reads S q before each write.

    state [B, R, R]; the rest [B, T, R]. Returns (final state, reads [B, T, R]). Within a chunk, a_t = S_t k_t solves a
    unit-triangular system per row of S, so a chunk costs one batched solve."""
    dtype = state.dtype
    state, q, k, v, keep, erase, write = (x.float() for x in (state, q, k, v, keep, erase, write))
    if token_mask is not None:
        valid = token_mask[..., None].to(keep.dtype)
        keep, erase, write = keep * valid + (1 - valid), erase * valid, write * valid
    reads = []
    for at in range(0, q.shape[1], chunk):
        qc, kc, vc, hold, drop, add = (x[:, at : at + chunk] for x in (q, k, v, keep, erase, write))
        T = qc.shape[1]
        rho = hold.transpose(1, 2)  # [B, R, T]
        index = torch.arange(T, device=q.device)
        # span[u, t] = keep_{u+1} ... keep_t (1 where t <= u); before[t] = keep_0 ... keep_{t-1}
        span = torch.where(index[None, :] > index[:, None], rho[:, :, None, :], 1.0).cumprod(-1)
        total = rho.cumprod(-1)
        before = torch.cat((torch.ones_like(total[..., :1]), total[..., :-1]), -1)
        since = torch.cat((torch.zeros_like(span[..., :1]), span[..., :-1]), -1).transpose(-1, -2)  # [B, R, t, u]
        since = since * (index[:, None] > index[None, :])
        e, w = drop.transpose(1, 2), (add * vc).transpose(1, 2)
        onto_k = since * (kc @ kc.transpose(-1, -2))[:, None]
        start = before * (state @ kc.transpose(-1, -2))
        system = onto_k * e[:, :, None, :] + torch.eye(T, device=q.device)
        a = torch.linalg.solve_triangular(
            system, (start + (onto_k @ w[..., None])[..., 0])[..., None], upper=False, unitriangular=True
        )[..., 0]
        c = w - e * a  # what each token adds, per row
        onto_q = since * (qc @ kc.transpose(-1, -2))[:, None]
        reads.append((before * (state @ qc.transpose(-1, -2)) + (onto_q @ c[..., None])[..., 0]).transpose(1, 2))
        state = total[..., -1:] * state + (span[..., -1] * c) @ kc
    reads = torch.cat(reads, 1)
    if token_mask is not None:
        reads = reads * token_mask[..., None].to(reads.dtype)
    return state.to(dtype), reads.to(dtype)


def install_scans():
    """Use ``affine_scan`` in delta-mem, and float32 arithmetic in LSTMem's torch scan, as the Triton kernels do."""
    from deltamem.core import delta_impl
    from lstmem.core import memory as lstm

    delta_impl.DeltaMemAttention._memory_affine_scan_torch = (
        lambda self, state, q, k, v, keep, erase, write, token_mask=None: affine_scan(
            state, q, k, v, keep, erase, write, token_mask
        )
    )
    if not hasattr(lstm, "scan_in_input_precision"):
        original = lstm.scan_in_input_precision = lstm.affine_scan_torch

        def scan(state0, forget, write, token_mask=None, **kwargs):
            return original(state0.float(), forget.float(), write.float(), token_mask=token_mask, **kwargs).to(
                state0.dtype
            )

        lstm.affine_scan_torch = scan


class Adapter:
    def __init__(self, model):
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        use_causal_attention(model)

    def phase(self, name):
        return contextlib.nullcontext()

    @torch.no_grad()
    def write(self, ids, cache=None, block=BLOCK):
        """Feed ids [rows, tokens] as history blocks with the raw text in the cache. Returns (cache, last logits)."""
        cache, out = DynamicCache() if cache is None else cache, None
        with self.phase("prefill"):
            for at in range(0, ids.shape[1], block):
                out = self.model(
                    input_ids=ids[:, at : at + block], past_key_values=cache, use_cache=True, logits_to_keep=1
                )
        return cache, None if out is None else out.logits[:, -1].float()

    @torch.no_grad()
    def nll(self, ids, count):
        """Losses of the last ``count`` tokens of ids [rows, tokens], with no history in the context."""
        with self.phase("off"):
            logits = self.model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=count).logits.float()
        return torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids[:, -count:], reduction="none")


class DeltaMem(Adapter):
    kind = "delta-mem"

    def __init__(self, model, directory):
        install_scans()
        from deltamem.core import delta_impl

        self.core = delta_impl
        if directory is not None:  # the weights are copied into modules that must be attached first
            self.config = delta_impl.HFDeltaMemConfig.from_pretrained(directory)
            delta_impl.attach_delta_mem(model, self.config)
            delta_impl.load_delta_mem_adapter(model, directory)
        for _, module in delta_impl.iter_delta_mem_modules(model):
            module.scan_impl = "torch"
        super().__init__(model)

    def modules(self):
        return list(self.core.iter_delta_mem_modules(self.model))

    def reset(self):
        self.core.reset_delta_mem_states(self.model)

    def state(self):
        return {n: m.delta_state.detach().clone() for n, m in self.modules() if m.delta_state is not None}

    def restore(self, state):
        self.reset()
        modules = dict(self.modules())
        for name, value in state.items():
            modules[name].delta_state = value.to(self.device).clone()

    def writing(self, enabled):
        self.core.set_delta_mem_write_enabled(self.model, enabled)


class LSTMem(Adapter):
    kind = "lstmem"

    def __init__(self, model, directory):
        install_scans()
        from lstmem import core

        self.core = core
        self.config = core.load_lstmem_adapter(model, directory, scan_impl="torch")
        super().__init__(model)

    def reset(self):
        self.core.reset_memory(self.model)

    def state(self):
        return {
            f"{n}/{part}": v
            for n, pair in self.core.get_memory_state(self.model).items()
            for part, v in zip("CD", pair)
        }

    def restore(self, state):
        names = sorted({n.rsplit("/", 1)[0] for n in state})
        self.core.set_memory_state(self.model, {n: (state[n + "/C"], state[n + "/D"]) for n in names})

    def writing(self, enabled):
        self.core.set_memory_write(self.model, enabled)

    def phase(self, name):
        return self.core.feedback_phase(self.model, name)


def stack(states):
    """One batched state from single-row states."""
    return {k: torch.cat([s[k] for s in states]) for k in states[0]}


def adapter_scores(name, data, panels):
    from transformers import AutoModelForCausalLM

    for folder in ("deltamem", "lstmem"):
        sys.path.insert(0, str((data / "external" / folder).resolve()))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    adapter = {"delta-mem": DeltaMem, "lstmem": LSTMem}[name](
        model.to("cuda").eval().requires_grad_(False), data / "adapters" / name
    )
    scores = {}
    for spec, corpus in panels:
        scores.update(evaluate_adapter(adapter, spec, corpus))
    return scores


@torch.no_grad()
def history_states(adapter, ids, cuts, block=BLOCK):
    """Snapshot each prefix, undoing the final partial block before advancing the stream."""
    x = torch.as_tensor(ids, device=adapter.device)
    adapter.reset()
    cache, base, out = None, 0, {}
    for edge in sorted({c // block * block for c in cuts}):
        if edge > base:
            cache, _ = adapter.write(x[None, base:edge], cache, block)
            base = edge
        before = adapter.state()
        for cut in (c for c in cuts if c // block * block == edge):
            if cut > edge:  # the last, partial block; then back to the block boundary
                cache, _ = adapter.write(x[None, edge:cut], cache, block)
            out[cut] = adapter.state()
            if cut > edge:
                if edge:
                    cache.crop(edge)
                else:
                    cache = None
                adapter.restore(before)
    return [out[c] for c in cuts]


@torch.no_grad()
def evaluate_adapter(adapter, heldout, corpus, *, batch=16):
    T, width, starts, donor = (
        heldout["target_tokens"],
        heldout["local_context"] + heldout["visible_prefix"],
        heldout["target_starts"],
        donor_map(heldout),
    )
    cuts = [p - width for p in starts]
    tokens = {s["id"]: tokens_of(corpus, heldout, s["id"]) for s in heldout["streams"]}
    results = {s: {} for s in tokens}

    def score(stream, states):
        rows = torch.as_tensor(
            np.stack([tokens[stream][p - width : p + T] for p in starts]), device=adapter.device
        )
        out = []
        for at in range(0, len(rows), batch):
            adapter.restore(stack(states[at : at + batch]) if states and states[0] else {})
            out += adapter.nll(rows[at : at + batch], T).cpu().tolist()
        return out

    adapter.writing(True)
    for s in tokens:
        results[s]["empty"] = score(s, None)
    states = {s: history_states(adapter, tokens[s][: max(cuts)], cuts) for s in tokens}
    for s in tokens:
        results[s]["own"] = score(s, states[s])
        results[s]["swapped"] = score(s, states[donor[s]])
    adapter.reset()
    return results


SOURCES = {
    "delta-mem": (
        "deltamem",
        "declare-lab/delta-Mem",
        "5cd5d9153c7f408764728d953565201e198c39e2",
        "declare-lab/delta-mem_qwen3_4b-instruct",
        "6a1a990e770974811b8fb27dab73430807f76cb5",
        {
            "delta_mem_adapter.pt": "a7c346c0166698070cc32dbe3bf2e7450c7b9aae86667f28b64d2d020ed039ec",
            "delta_mem_config.json": "4d1a46c0ec11b0779ab6b1242b3dac6c4141b2841a6e0314219faafa3025f8bc",
        },
    ),
    "lstmem": (
        "lstmem",
        "Longchentong/LSTMem",
        "4e8f868121cccfc70ad6157711c8a1e1b24909f2",
        "LongChenTong/LSTMem-Qwen3-4B",
        "9691847c632ddcdcf30e017a25d4a1a1566946ff",
        {
            "lstmem_adapter.safetensors": "277ad9c6dc4ebcd7fcccf5ff685d5da2077af8beeafe9da2f5591a3a08ec30e0",
            "lstmem_config.json": "5b83ddfb9d024f31fbb87c88c3ec3b8f27bf13f8cd3dce47851af321bb5833bc",
        },
    ),
}


def prepare_adapters(data):
    """Fetch the upstream modules separately from the trained adapter files."""
    import hashlib
    import subprocess

    from huggingface_hub import hf_hub_download

    for name, (folder, repo, rev, hub, version, files) in SOURCES.items():
        dest = data / "external" / folder
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--no-checkout", f"https://github.com/{repo}.git", str(dest)], check=True
            )
            subprocess.run(["git", "checkout", "--detach", rev], cwd=dest, check=True)
        if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip() != rev:
            raise ValueError(f"Unexpected revision of {repo}")
        for file, digest in files.items():
            path = hf_hub_download(hub, file, revision=version, local_dir=data / "adapters" / name)
            with open(path, "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected digest for {file}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Fetch the optional published adapter implementations and weights."
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    prepare_adapters(parser.parse_args().data)
