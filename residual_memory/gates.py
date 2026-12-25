"""Fit and evaluate per-head oracle copy gates on separate halves of the copy panel.
In a copy item, a passage of a stream reappears later in the same stream, after it has left the visible window. At copy
position j (input ``source[j]``, target ``source[j + 1]``) the injected value is the decoded residual entering layer
``source_layer`` at source position j + 1, so a decoder that helps should lower the copy loss. The control injects the
values of another item's passage instead.

1. **Screen** (fitting half): the gradient of the copy loss with respect to every layer's ``o_proj`` input gives each
   layer and head a first-order credit: how much adding its decoded value would lower the loss. The specific credit is
   the source credit minus the control credit.
2. **Gates**: the positive part of the specific credit, divided by its maximum, times a scale chosen from ``scales`` by
   the copy loss on the fitting half. A gate is zero only where the screen gives a head no positive credit.
3. **Score** (scoring half): copy loss with no injection, with the source values and with the control values.

``source_layer=None`` fits the gates for per-layer stores instead: every layer injects its own attention value, decoded
from the residual entering that layer.
"""

import numpy as np
import torch

from .memory import MemoryConfig, attach_memory
from .segments import SegmentRunner, autocast

SCALES = (0.25, 0.5, 1.0, 2.0)
UNSCORED_PREFIX = 16  # the first copy tokens are not scored


def to_query_heads(values, heads, head_dim):
    """[..., kv * d] -> [..., heads * d]: each query head takes the value of the key-value head it shares."""
    kv = values.shape[-1] // head_dim
    grouped = values.reshape(*values.shape[:-1], kv, 1, head_dim).expand(
        *values.shape[:-1], kv, heads // kv, head_dim
    )
    return grouped.reshape(*values.shape[:-1], heads * head_dim)


class _Tap:
    """Hooks for one segment: records the residual stream entering ``source_layer`` (every layer if None), and at every layer's ``o_proj``
    input either adds a zero leaf (for its gradient) or adds an injection. Only the segment's own pass counts: the raw
    prefix's KV pass calls the same modules first."""

    def __init__(self, model, source_layer):
        self.model, self.source_layer = model, source_layer
        self.layers = [getattr(block, "layer", block) for block in model.model.layers]
        self.begin()

    def begin(self, calls=1, record=False, gradient=False, inject=None):
        self.target, self.record, self.gradient, self.inject = calls, record, gradient, inject
        self.seen_o, self.seen_r = [0] * len(self.layers), [0] * len(self.layers)
        self.leaves, self.residual = [None] * len(self.layers), [None] * len(self.layers)

    def __enter__(self):
        self.handles = []

        for index in range(len(self.layers)) if self.source_layer is None else [self.source_layer]:

            def on_block(module, args, kwargs, _layer=index):
                self.seen_r[_layer] += 1
                if self.record and self.seen_r[_layer] == self.target:
                    self.residual[_layer] = (args[0] if args else kwargs["hidden_states"]).detach()

            self.handles.append(
                self.model.model.layers[index].register_forward_pre_hook(on_block, with_kwargs=True)
            )
        for index, layer in enumerate(self.layers):

            def on_output(module, args, _layer=index):
                self.seen_o[_layer] += 1
                if self.seen_o[_layer] != self.target:
                    return None
                x = args[0]
                if self.gradient:
                    self.leaves[_layer] = leaf = x.new_zeros(x.shape).requires_grad_(True)
                    return (x + leaf,) + tuple(args[1:])
                if self.inject is not None and self.inject[_layer] is not None:
                    return ((x.float() + self.inject[_layer]).to(x.dtype),) + tuple(args[1:])
                return None

            self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(on_output))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def _runner(model, batch):
    """A segment runner for the frozen model. A memory is attached only if none is (with zero gates), and it stays
    switched off: every segment runs with ``memory=False``, so the backbone's outputs are unchanged."""
    if not hasattr(model, "residual_memory"):
        cfg = model.config
        config = MemoryConfig("matrix", key_width=64, read_layer=cfg.num_hidden_layers - 1, address_hidden=8)
        attach_memory(model, config, [0.0])
    return SegmentRunner(model, batch)


@torch.no_grad()
def fit_start_gates(
    model, corpus, items, source_layer, *, scales=SCALES, batch=8, unscored_prefix=UNSCORED_PREFIX
):
    cfg = model.config
    layers, heads = cfg.num_hidden_layers, cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    runner = _runner(model, batch)
    device = runner.device
    blocks = [getattr(block, "layer", block) for block in model.model.layers]
    halves = [[item for item in items if item["half"] == h] for h in (0, 1)]
    if not halves[0] or not halves[1]:
        raise ValueError("Both halves need items")
    tap = _Tap(model, source_layer)

    def chunks(rows):
        for start in range(0, len(rows), batch):
            part = rows[start : start + batch]
            yield part, part + [part[-1]] * (batch - len(part))

    def segment(tokens, mask=None, targets=None, **tap_args):
        tap.begin(calls=2 if bool(runner.prefix.mask.any()) else 1, **tap_args)
        mask = torch.ones_like(tokens, dtype=torch.bool) if mask is None else mask
        return runner.segment(tokens, mask, targets=targets, memory=False)

    def ids(rows, start_of):
        out = torch.zeros((batch, 256), dtype=torch.long, device=device)
        for lane, item in enumerate(rows):
            tokens = np.asarray(
                corpus.tokens(item["stream"])[start_of(item) : start_of(item) + 256], dtype=np.int64
            )
            if len(tokens) != 256:
                raise ValueError("A copy item reaches past its stream")
            out[lane] = torch.as_tensor(tokens, device=device)
        return out

    def decoded(rows):
        """Per layer [batch, 256, kv * d]: each layer's own value of the residual entering ``source_layer`` (or that
        layer) at every passage position."""
        runner.reset()
        segment(ids(rows, lambda i: i["source_start"] - 256))
        segment(ids(rows, lambda i: i["source_start"]), record=True)
        with autocast(device):
            sources = tap.residual if source_layer is None else [tap.residual[source_layer]] * layers
            return [
                block.self_attn.v_proj(block.input_layernorm(r).to(block.self_attn.v_proj.weight.dtype)).float()
                for block, r in zip(blocks, sources)
            ]

    def copy_inputs(rows):
        x = torch.zeros((batch, 256), dtype=torch.long, device=device)
        mask = torch.zeros_like(x, dtype=torch.bool)
        y = torch.full_like(x, -100)
        for lane, item in enumerate(rows):
            source = np.asarray(
                corpus.tokens(item["stream"])[item["source_start"] : item["source_start"] + item["length"]],
                dtype=np.int64,
            )
            x[lane, : len(source)] = torch.as_tensor(source, device=device)
            mask[lane, : len(source)] = True
            y[lane, unscored_prefix - 1 : len(source) - 1] = torch.as_tensor(
                source[unscored_prefix:], device=device
            )
        return x, mask, y

    def visible(rows):
        """The 256 tokens before the copy as the raw prefix; the passage itself is long out of view."""
        runner.reset()
        segment(ids(rows, lambda i: i["copy_start"] - 256))
        return runner.snapshot()

    def shifted(values, rows, rolled):
        """Value of source position j + 1 at copy position j, zero where either passage has no next token. ``rolled``
        takes each lane's values from the previous lane's item (the control)."""
        v = values.roll(1, dims=0) if rolled else values
        out = torch.zeros_like(v)
        out[:, :-1] = v[:, 1:]
        for group in [rows] + ([rows[-1:] + rows[:-1]] if rolled else []):
            for lane, item in enumerate(group):
                out[lane, item["length"] - 1 :] = 0
        return out

    def injection(values, rows, gates, rolled=False):
        out = []
        for layer in range(layers):
            if not bool((gates[layer] != 0).any()):
                out.append(None)
                continue
            q = to_query_heads(shifted(values[layer], rows, rolled), heads, head_dim).view(
                batch, 256, heads, head_dim
            )
            out.append((q * gates[layer].view(1, 1, heads, 1)).view(batch, 256, heads * head_dim))
        return out

    def copy_loss(saved, x, mask, y, inject):
        runner.restore(saved)
        nll = segment(x, mask, y, inject=inject)["nll"].float()
        scored = (y != -100).float()
        return ((nll * scored).sum(-1) / scored.sum(-1).clamp_min(1)).cpu().numpy()

    credit = {kind: torch.zeros(layers, heads, dtype=torch.float64) for kind in ("source", "control")}
    screened = 0
    with tap:
        for part, rows in chunks(halves[0]):
            values = decoded(rows)
            saved = visible(rows)
            x, mask, y = copy_inputs(rows)
            with torch.enable_grad():
                segment(x, mask, y, gradient=True)["weighted_sum"].backward()
            gradients = [
                leaf.grad.float()[: len(part)].view(len(part), 256, heads, head_dim) for leaf in tap.leaves
            ]
            tap.leaves = [None] * layers
            runner.restore(saved)
            for layer in range(layers):
                for kind, rolled in (("source", False), ("control", True)):
                    v = to_query_heads(shifted(values[layer], rows, rolled), heads, head_dim)[: len(part)].view(
                        len(part), 256, heads, head_dim
                    )
                    credit[kind][layer] += (-(gradients[layer] * v).sum((0, 1, 3))).double().cpu()
            screened += sum(item["length"] - 1 for item in part)
            del gradients, values
        specific = ((credit["source"] - credit["control"]) / screened).clamp_min(0)
        top = float(specific.max())
        base = specific / top if top > 0 else torch.zeros_like(specific)

        def gates_for(scale):
            return [(base[layer] * scale).float().to(device) for layer in range(layers)]

        fitting, none_fit = {s: [] for s in scales}, []
        for part, rows in chunks(halves[0]):
            values = decoded(rows)
            saved = visible(rows)
            x, mask, y = copy_inputs(rows)
            none_fit += copy_loss(saved, x, mask, y, None)[: len(part)].tolist()
            for s in scales:
                fitting[s] += copy_loss(saved, x, mask, y, injection(values, rows, gates_for(s)))[
                    : len(part)
                ].tolist()
        means = {s: float(np.mean(v)) for s, v in fitting.items()}
        scale = min(scales, key=lambda s: means[s])

        records = []
        for part, rows in chunks(halves[1]):
            values = decoded(rows)
            saved = visible(rows)
            x, mask, y = copy_inputs(rows)
            losses = dict(
                none=copy_loss(saved, x, mask, y, None),
                source=copy_loss(saved, x, mask, y, injection(values, rows, gates_for(scale))),
                control=copy_loss(saved, x, mask, y, injection(values, rows, gates_for(scale), rolled=True)),
            )
            records += [
                dict(item, **{k: float(v[lane]) for k, v in losses.items()}) for lane, item in enumerate(part)
            ]
    runner.reset()
    return {key: float(np.mean([r[key] for r in records])) for key in ("none", "source", "control")} | dict(
        scale=scale
    )


def main():
    import argparse
    from pathlib import Path

    from .common import load_model, manifest, write_json
    from .data import Corpus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/copy.json"))
    args = parser.parse_args()
    model = load_model()
    corpus = Corpus(args.data / "development")
    spec = manifest("copy")
    results = {}
    for layer in (None, 0, 12, 24):
        row = fit_start_gates(
            model,
            corpus,
            spec["items"],
            layer,
            scales=spec["scales"],
            batch=spec["batch"],
            unscored_prefix=spec["unscored_prefix"],
        )
        name = "native" if layer is None else str(layer)
        results[name] = row
        row["gain"] = row["none"] - row["source"]
        row["fraction_native"] = row["gain"] / results["native"]["gain"]
        print(name, row, flush=True)
    write_json(args.out, results)


if __name__ == "__main__":
    main()
