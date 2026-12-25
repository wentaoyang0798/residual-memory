"""A fixed-size associative store written with a block-preconditioned delta rule.

Per stream the store holds a value-by-key matrix ``M`` and, for each block of ``block_size`` key coordinates, an inverse
key covariance ``P`` (kept as a packed lower triangle). Writing key ``k`` with value ``v``, write strength ``beta`` and
retention ``rho``::

    u_b   = P_b k_b                               (per block)
    g     = u / sum_b k_b . u_b                   (normalised gain, k . g = 1)
    P_b  <- P_b - u_b u_b^T / (1 + k_b . u_b)     (Sherman-Morrison, per block)
    M    <- rho M + beta (v - rho M k) g^T

The packed inverse covariance is updated by a Cholesky solve in each
32-token chunk. A triangular solve then gives the delta innovations.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StoreConfig:
    key_dim: int = 5120
    value_dim: int = 2560
    block_size: int = 8
    chunk_size: int = 32
    ridge: float = 0.03
    rule: str = "preconditioned"

    @property
    def preconditioned(self):
        return self.rule == "preconditioned"

    def __post_init__(self):
        if self.rule not in ("preconditioned", "plain", "additive"):
            raise ValueError("Unknown matrix update")
        if self.preconditioned and self.key_dim % self.block_size:
            raise ValueError("key_dim must be a multiple of block_size")


class DeltaStore:
    def __init__(self, config: StoreConfig):
        self.config = config
        b = config.block_size
        self._tril = torch.tril_indices(b, b)
        row, col = torch.arange(b)[:, None], torch.arange(b)[None, :]
        hi, lo = torch.maximum(row, col), torch.minimum(row, col)
        self._unpack_index = hi * (hi + 1) // 2 + lo

    def init_state(self, batch, device=None):
        c, f32 = self.config, dict(device=device, dtype=torch.float32)
        state = dict(
            M=torch.zeros(batch, c.value_dim, c.key_dim, **f32),
            mean_sum=torch.zeros(batch, c.value_dim, **f32),
            mean_count=torch.zeros(batch, **f32),
            steps=torch.zeros(batch, device=device, dtype=torch.int64),
        )
        state["last_query"] = torch.zeros(batch, c.key_dim, **f32)
        if c.preconditioned:
            i, j = self._tril
            packed = (torch.eye(c.block_size, **f32) / c.ridge)[i, j]
            state["P"] = packed.expand(batch, c.key_dim // c.block_size, -1).clone()
        return state

    def state_bytes(self, batch=1):
        """Persistent bytes for M, P, value mean, token counter and preceding query."""
        c = self.config
        floats = c.value_dim * c.key_dim + c.value_dim + 1
        floats += c.key_dim
        if c.preconditioned:
            floats += (c.key_dim // c.block_size) * c.block_size * (c.block_size + 1) // 2
        return batch * (4 * floats + 8)

    def _unpack(self, packed):
        return packed[..., self._unpack_index.to(packed.device)]

    def _pack(self, matrix):
        i, j = self._tril
        matrix = (matrix + matrix.transpose(-1, -2)) * 0.5
        return matrix[..., i.to(matrix.device), j.to(matrix.device)]

    def read(self, state, queries):
        return queries.to(state["M"].dtype) @ state["M"].transpose(-1, -2)

    @staticmethod
    def _masked(keys, strength, retention, mask):
        strength = torch.where(mask, strength, torch.zeros_like(strength))
        retention = torch.where(mask, retention, torch.ones_like(retention))
        keys = torch.where(mask[..., None], keys, torch.zeros_like(keys))
        return keys, strength, retention

    def write(self, state, keys, values, strength, retention, mask=None):
        """Write a segment. keys [B,T,K], values [B,T,V], strength and retention [B,T] in [0, 1], mask [B,T] bool."""
        dtype = state["M"].dtype
        keys, values, strength, retention = (x.to(dtype) for x in (keys, values, strength, retention))
        if mask is None:
            mask = torch.ones(keys.shape[:2], dtype=torch.bool, device=keys.device)
        # Account for the same two summary fields as in the storage comparison.
        # Neither enters the matrix update or readout.
        weight = mask.to(values.dtype)
        total = state["mean_sum"] + (values * weight[..., None]).sum(1)
        count = state["mean_count"] + weight.sum(1)
        keys, strength, retention = self._masked(keys, strength, retention, mask)
        result = {k: v for k, v in state.items() if k in ("M", "P")}
        for start in range(0, keys.shape[1], self.config.chunk_size):
            end = start + self.config.chunk_size
            result = self._chunk(
                result, keys[:, start:end], values[:, start:end], strength[:, start:end], retention[:, start:end]
            )
        return dict(state, **result, mean_sum=total, mean_count=count, steps=state["steps"] + mask.sum(-1))

    def _gains(self, packed, keys):
        """Pre-write gains for every token of a chunk and the chunk's final P.

        Per block: B = I + K P K^T = L L^T and F = L^-1 K P, so P_{t-1} k_t = L_tt F_t and the final P = P - F^T F.
        """
        b, t, _ = keys.shape
        d = self.config.block_size
        k = keys.reshape(b, t, -1, d).transpose(1, 2)  # [B, blocks, T, d]
        P = self._unpack(packed)
        kp = k @ P
        gram = kp @ k.transpose(-1, -2)
        eye = torch.eye(t, device=keys.device, dtype=keys.dtype)
        # I + K P K^T is positive definite; skip the error check, which would synchronise the device every chunk.
        chol = torch.linalg.cholesky_ex((gram + gram.transpose(-1, -2)) * 0.5 + eye, check_errors=False)[0]
        factors = torch.linalg.solve_triangular(chol, kp, upper=False)
        u = factors * chol.diagonal(dim1=-1, dim2=-2)[..., None]  # P_{t-1} k_t per block
        h = (u * k).sum((-1, -3))  # k_t . P_{t-1} k_t over all blocks
        gains = (u / h[:, None, :, None].clamp_min(1e-12)).transpose(1, 2).reshape(b, t, -1)
        return self._pack(P - factors.transpose(-1, -2) @ factors), gains

    def _chunk(self, state, keys, values, beta, retention):
        length = keys.shape[1]
        if self.config.preconditioned:
            packed, gains = self._gains(state["P"], keys)
        else:
            packed, gains = None, keys
        positions = torch.arange(length, device=keys.device)
        # decay[j, i] = rho_{i+1} ... rho_j (1 on and above the diagonal), without divisions or logarithms.
        factors = torch.where(
            positions[None, :] > positions[:, None], retention[:, None, :], torch.ones_like(retention[:, None, :])
        )
        decay = factors.cumprod(-1).transpose(-1, -2)
        prefix = retention.cumprod(-1)
        if self.config.rule == "additive":  # no error: each write adds its value
            added = beta[..., None] * values
            return dict(
                M=prefix[:, -1, None, None] * state["M"] + added.transpose(-1, -2) @ (keys * decay[:, -1, :, None])
            )
        lower = positions[:, None] > positions[None, :]
        pair = (keys @ gains.transpose(-1, -2)) * decay * beta[..., None]
        system = torch.where(lower, pair, torch.zeros_like(pair)) + torch.eye(
            length, device=keys.device, dtype=keys.dtype
        )
        rhs = beta[..., None] * (values - prefix[..., None] * (keys @ state["M"].transpose(-1, -2)))
        innovation = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        result = dict(
            M=prefix[:, -1, None, None] * state["M"]
            + innovation.transpose(-1, -2) @ (gains * decay[:, -1, :, None])
        )
        if packed is not None:
            result["P"] = packed
        return result
