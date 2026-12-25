"""One address per token, one read per segment and a contextual reader at each receiving layer."""

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import resources

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .archive import ArchiveConfig, ArchiveStore
from .matrix import DeltaStore, StoreConfig

SCALE_RATE, THRESHOLD_RATE = 20.0, 4.0


@dataclass(frozen=True)
class MemoryConfig:
    store: str
    seed: int = 0
    read_layer: int = 8
    key_width: int = 5120
    sparsity: float = 0.06
    address_hidden: int = 2048
    initial_strength: float = 0.3
    initial_retention: float = 65535 / 65536
    block_size: int = 8
    chunk_size: int = 32
    ridge: float = 0.03
    archive_units: int = 66
    archive_neighbours: int = 16
    archive_budget: int = 52_551_692
    match_scale: float = 30.0
    match_threshold: float = 0.85
    reader_rank: int = 21
    # Fixed settings changed only by the named module comparisons in Table 3.
    write_key: str = "continuous"
    rule: str = "preconditioned"
    mixture: str = "learned"

    def __post_init__(self):
        if self.store not in ("matrix", "archive"):
            raise ValueError("Expected matrix or archive")
        if self.write_key not in ("continuous", "previous", "current") or self.mixture not in (
            "learned",
            "uniform",
            "embedding",
        ):
            raise ValueError("Invalid writer configuration")


def _unit(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def _logit(p):
    return math.log(p / (1 - p))


class ResidualMemory(nn.Module):
    def __init__(self, hidden_size, num_layers, config, embedding):
        super().__init__()
        self.config, self.num_layers = config, num_layers
        self._embedding = (embedding,)
        if config.store == "archive":
            self.store = ArchiveStore(
                ArchiveConfig(
                    config.key_width, config.archive_budget, config.archive_units, config.archive_neighbours
                )
            )
        else:
            self.store = DeltaStore(
                StoreConfig(
                    config.key_width, hidden_size, config.block_size, config.chunk_size, config.ridge, config.rule
                )
            )
        self.active_units = max(1, round(config.sparsity * config.key_width))
        generator = torch.Generator().manual_seed(config.seed)
        normal = lambda layer: nn.init.normal_(layer.weight, std=hidden_size**-0.5, generator=generator)
        # Addressing network: linear term plus a SwiGLU branch whose output layer starts at zero.
        self.address = nn.Linear(hidden_size, config.key_width, bias=False)
        self.address_gate = nn.Linear(hidden_size, config.address_hidden, bias=False)
        self.address_up = nn.Linear(hidden_size, config.address_hidden, bias=False)
        self.address_down = nn.Linear(config.address_hidden, config.key_width, bias=False)
        for layer in (self.address, self.address_gate, self.address_up):
            normal(layer)
        nn.init.zeros_(self.address_down.weight)
        archive = config.store == "archive"
        if archive:  # every token is stored; the match has a learned sharpness and threshold
            self.match_scale = nn.Parameter(torch.zeros(()))
            self.match_threshold = nn.Parameter(torch.zeros(()))
        else:
            self.mix = nn.Parameter(torch.zeros(num_layers))
            # Write gates (strength, retention) from the read input, the last layer's input and the value.
            self.gates = nn.Linear(hidden_size, 2)
            self.gates_last = nn.Linear(hidden_size, 2, bias=False)
            self.gates_value = nn.Linear(hidden_size, 2, bias=False)
            for layer in (self.gates, self.gates_last, self.gates_value):
                nn.init.zeros_(layer.weight)
            with torch.no_grad():
                self.gates.bias.copy_(
                    torch.tensor([_logit(config.initial_strength), _logit(config.initial_retention)])
                )
        self.state = None  # per-stream store state, a dict of tensors with a leading batch axis
        self.enabled = False  # set while a memory-reading forward runs (see SegmentRunner)
        self.token_mask = None  # [batch, time] bool: real (non-padding) positions of the current segment
        self.token_ids = None  # [batch, time]: the current segment's tokens (the archive stores them)
        self._clear()

    def _clear(self):
        self.residuals, self.read_value, self.keys, self.read_input = {}, None, None, None
        self.confidence = self._next_query = None

    def reset_state(self, batch, device):
        self.state = self.store.init_state(batch, device)

    def reset_rows(self, rows):
        """Empty the store of the selected streams (rows: [batch] bool)."""
        fresh = self.store.init_state(len(rows), rows.device)
        self.state = {
            k: torch.where(rows.view(-1, *[1] * (v.ndim - 1)), fresh[k], v) for k, v in self.state.items()
        }

    def _features(self, pre):
        threshold = pre.topk(self.active_units + 1, dim=-1).values[..., -1:]
        return torch.relu(pre - threshold)

    def _stream_keys(self, queries):
        """Shift over real tokens only. Slot zero is the incoming query, also kept by idle lanes."""
        batch, time, width = queries.shape
        previous = self.state["last_query"] if self.state is not None else queries.new_zeros(batch, width)
        if self.token_mask is None:
            return torch.cat((previous[:, None], queries[:, :-1]), 1), queries[:, -1].clone()
        positions = torch.arange(1, time + 1, device=queries.device)
        latest = torch.where(self.token_mask, positions, 0).cummax(1).values
        sources = torch.cat((previous[:, None], queries), 1)
        before = F.pad(latest[:, :-1], (1, 0))
        keys = sources.gather(1, before[..., None].expand(-1, -1, width))
        last = sources.gather(1, latest[:, -1:, None].expand(-1, -1, width)).squeeze(1)
        return torch.where(self.token_mask[..., None], keys, 0.0), last

    def addresses(self, x):
        """Form queries and write keys, staging the outgoing query for commit in finish()."""
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            pre = self.address(x) + self.address_down(F.silu(self.address_gate(x)) * self.address_up(x))
            features = self._features(pre)
            query = F.normalize(features, dim=-1, eps=1e-6)
            if self.config.write_key == "continuous":
                # Stop gradients through near-zero write keys without changing read gradients.
                dead = features.detach().norm(dim=-1, keepdim=True) < 1e-4
                key, self._next_query = self._stream_keys(torch.where(dead, query.detach(), query))
            else:
                # The two within-segment key comparisons both omit position zero.
                if self.config.write_key == "previous":
                    key = self._features(F.pad(pre, (0, 0, 1, 0))[:, :-1])
                else:  # unshifted ablation: the key at t is t's own query, and the first position still writes no key
                    key = self._features(pre) * (torch.arange(pre.shape[1], device=pre.device) > 0)[None, :, None]
                dead = (
                    key.detach().norm(dim=-1, keepdim=True) < 1e-4
                )  # zero keys pass no gradient through the norm
                key = F.normalize(torch.where(dead, key.detach(), key), dim=-1, eps=1e-6)
        return query, key, x

    def begin(self, x):
        query, self.keys, self.read_input = self.addresses(x)
        with torch.autocast(x.device.type, enabled=False):
            if self.config.store == "archive":
                read_value, self.confidence = self.store.read(self.state, query, *self.match(), self._embedding[0])
            else:
                read_value = self.store.read(self.state, query)
            if self.token_mask is not None:
                read_value = read_value * self.token_mask[..., None]
        self.read_value = read_value

    def match(self):
        """The archive's current (sharpness, threshold)."""
        c = self.config
        return c.match_scale * torch.exp(
            SCALE_RATE * self.match_scale
        ), c.match_threshold + THRESHOLD_RATE * self.match_threshold

    def finish(self):
        """Write the segment just processed; called once after the forward."""
        if self.keys is None:
            self._clear()
            return
        if len(self.residuals) != self.num_layers:
            raise RuntimeError("A layer input was not captured")
        with torch.autocast(self.keys.device.type, enabled=False):
            if self.config.store == "archive":
                self.state = self.store.write(self.state, self.keys, self.token_ids, self.token_mask)
            else:
                self._write_matrix()
            if self._next_query is not None:
                self.state["last_query"] = (
                    self._next_query.detach() if self.config.store == "archive" else self._next_query
                )
        self._clear()

    def _write_matrix(self):
        weights = self.mix.softmax(0)
        if self.config.mixture == "embedding":
            value = _unit(self.residuals[0].float()) + 0 * weights.sum()
        else:
            value = sum(weights[i] * _unit(self.residuals[i].float()) for i in range(self.num_layers))
        logits = (
            self.gates(self.read_input)
            + self.gates_last(_unit(self.residuals[self.num_layers - 1].float()))
            + self.gates_value(_unit(value))
        )
        gates = logits.sigmoid()
        self.state = self.store.write(self.state, self.keys, value, gates[..., 0], gates[..., 1], self.token_mask)


class Correction(nn.Module):
    """The rank-21 reader adds a context-dependent correction to the native value."""

    def __init__(self, width, value_width, rank, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.down = nn.Linear(width, rank, bias=False)
        self.condition = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, value_width, bias=False)
        for layer in (self.down, self.condition):
            nn.init.normal_(layer.weight, std=width**-0.5, generator=generator)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, h):
        return self.up(self.down(x) * (1 + torch.tanh(self.condition(h))))


class MemoryReadout(nn.Module):
    def __init__(self, attention, layernorm, start_gate, num_heads, head_dim, rank, seed):
        super().__init__()
        hidden = attention.q_proj.in_features
        self.num_heads, self.head_dim = num_heads, head_dim
        self.start_gate = nn.Parameter(torch.as_tensor(start_gate, dtype=torch.float32).clone())
        self.content = nn.Linear(hidden, num_heads)
        nn.init.zeros_(self.content.weight)
        nn.init.zeros_(self.content.bias)
        self._frozen = (attention, layernorm)  # frozen backbone modules, deliberately not registered as submodules
        self.correction = Correction(hidden, attention.v_proj.out_features, rank, seed)
        self.read_value, self.confidence, self._hidden = None, None, None
        attention.register_forward_pre_hook(self._capture_input, with_kwargs=True)
        attention.o_proj.register_forward_pre_hook(self._inject)

    def _capture_input(self, module, args, kwargs):
        if self.read_value is not None:
            self._hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

    def injection(self, read_value, hidden, confidence=None):
        with torch.autocast(read_value.device.type, enabled=False):
            attention, norm = self._frozen
            x = norm(read_value)
            v = attention.v_proj(x.to(attention.v_proj.weight.dtype)).float()
            v = v + self.correction(x.float(), hidden.float())
            if confidence is not None:
                v = v * confidence
            gate = self.start_gate * 2 * torch.sigmoid(self.content(hidden.float()))
            b, t, _ = v.shape
            n = v.shape[-1] // self.head_dim
            v = v.reshape(b, t, n, 1, self.head_dim).expand(b, t, n, self.num_heads // n, self.head_dim)
            return (v.reshape(b, t, self.num_heads, self.head_dim) * gate[..., None]).reshape(b, t, -1)

    def _inject(self, module, args):
        if self.read_value is None:
            return None
        x = args[0]
        added = self.injection(self.read_value, self._hidden, self.confidence)
        out = (x.float() + added).to(x.dtype)
        self._hidden = None
        return (out,) + tuple(args[1:])


class MemoryLayer(nn.Module):
    """A decoder layer that records its input for the write, performs the read at the read layer, and hands the read
    value to its decoder as an explicit input (so activation checkpointing recomputes it correctly)."""

    def __init__(self, layer, index, memory, decoder):
        super().__init__()
        self.layer, self.index, self.decoder = layer, index, decoder
        self._memory = (memory,)

    @property
    def attention_type(self):  # used by some transformers versions to pick the layer's mask
        return getattr(self.layer, "attention_type", "full_attention")

    def forward(self, hidden_states, *args, **kwargs):
        memory = self._memory[0]
        if not memory.enabled:
            return self.layer(hidden_states, *args, **kwargs)
        memory.residuals[self.index] = hidden_states
        if self.index == memory.config.read_layer:
            memory.begin(self.layer.input_layernorm(hidden_states))
        read_value = memory.read_value if self.decoder is not None else None
        confidence = memory.confidence if self.decoder is not None else None

        def run(hidden, read_value, confidence):
            if self.decoder is not None:
                self.decoder.read_value, self.decoder.confidence = read_value, confidence
            try:
                return self.layer(hidden, *args, **kwargs)
            finally:
                if self.decoder is not None:
                    self.decoder.read_value = self.decoder.confidence = None

        if torch.is_grad_enabled():
            return checkpoint(run, hidden_states, read_value, confidence, use_reentrant=False)
        return run(hidden_states, read_value, confidence)


def float32_residual_stream(model):
    """Carry the residual stream in float32: the embedding output is cast up, so every layer adds its (bf16, under
    autocast) attention and MLP outputs to a float32 stream. The native third-party adapter runs bypass this hook."""
    if not getattr(model, "_float32_residual_stream", False):
        model.get_input_embeddings().register_forward_hook(lambda module, inputs, output: output.float())
        model._float32_residual_stream = True
    return model


def attach_memory(model, config: MemoryConfig, scales=None):
    """Attach freshly initialized FP32 modules to a frozen backbone."""
    cfg = model.config
    layers, hidden = cfg.num_hidden_layers, cfg.hidden_size
    heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or hidden // heads
    if hasattr(model, "residual_memory") or not 0 <= config.read_layer < layers:
        raise ValueError("Expected a fresh backbone and valid read layer")
    if scales is None:
        scales = json.loads(resources.files(__package__).joinpath("assets/calibration.json").read_text())["scales"]
    if len(scales) != layers - config.read_layer:
        raise ValueError("Need one starting scale per receiving layer")
    model.requires_grad_(False)
    float32_residual_stream(model)
    embedding = model.get_input_embeddings().weight
    memory = ResidualMemory(hidden, layers, config, embedding).to(embedding.device)
    model.residual_memory = memory
    for i, layer in enumerate(model.model.layers):
        decoder = None
        if i >= config.read_layer:
            j = i - config.read_layer
            decoder = MemoryReadout(
                layer.self_attn,
                layer.input_layernorm,
                [scales[j]] * heads,
                heads,
                head_dim,
                config.reader_rank,
                1000 * config.seed + j,
            ).to(embedding.device)
        model.model.layers[i] = MemoryLayer(layer, i, memory, decoder)
    model.config.use_cache = False
    model.eval()
    return memory


@contextmanager
def memory_disabled(model):
    memory = model.residual_memory
    previous = memory.enabled
    memory.enabled = False
    try:
        yield
    finally:
        memory.enabled = previous
