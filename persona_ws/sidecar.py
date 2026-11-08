"""Option 1: side-car persona stream.

A narrow residual stream s (d_side) runs alongside the base stream h. After base layer l:
    s <- s + MLP_l(norm(s) + R_l norm(h))
    h <- h + scale * W_l s          (W_l zero-initialized, so step 0 == base model)

v0 is per-position (no attention inside the side-car): context reaches s only through the
base stream it reads. That keeps generation cache-free; a causal-attention block is a later option.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .core import PersonaModule


@dataclass
class SideCarConfig:
    d_model: int
    n_layers: int
    d_side: int = 256
    mlp_mult: int = 4
    layers: tuple | None = None  # which base layers to read/write; None = all
    write_k: int = 0  # >0: each layer's write is confined to a fixed k-dim subspace (buffer U, from --write_basis)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SubspaceWrite(nn.Module):
    """Write confined to span(U): s -> U (A s), U (d_model, k) fixed orthonormal buffer, A (k, d_side) trained.
    Behaves like the plain nn.Linear write for hooks; .weight is the effective (d_model, d_side) matrix."""

    def __init__(self, d_side, d_model, k, U=None):
        super().__init__()
        self.lin = nn.Linear(d_side, k, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.register_buffer("U", U.float().clone() if U is not None else torch.zeros(d_model, k))

    @property
    def weight(self):
        return self.U.to(self.lin.weight.dtype) @ self.lin.weight

    def forward(self, s):
        return self.lin(s) @ self.U.to(s.dtype).T


class SideCarLayer(nn.Module):
    def __init__(self, d_model, d_side, mlp_mult, write_k=0, U=None):
        super().__init__()
        self.norm_h = RMSNorm(d_model)
        self.norm_s = RMSNorm(d_side)
        self.read = nn.Linear(d_model, d_side, bias=False)
        self.up = nn.Linear(d_side, mlp_mult * d_side, bias=False)
        self.down = nn.Linear(mlp_mult * d_side, d_side, bias=False)
        if write_k:
            self.write = SubspaceWrite(d_side, d_model, write_k, U)
        else:
            self.write = nn.Linear(d_side, d_model, bias=False)
            nn.init.zeros_(self.write.weight)

    def forward(self, h, s):
        x = self.norm_s(s) + self.read(self.norm_h(h))
        s = s + self.down(nn.functional.silu(self.up(x)))
        return s, self.write(s)


class SideCar(PersonaModule):
    def __init__(self, cfg: SideCarConfig, write_basis: dict | None = None):
        """write_basis: {layer: (d_model, >=k) orthonormal} when cfg.write_k > 0 (omit when loading a checkpoint:
        the buffers are restored by load())."""
        super().__init__()
        self.cfg = cfg
        self.layer_ids = list(cfg.layers) if cfg.layers is not None else list(range(cfg.n_layers))
        self.blocks = nn.ModuleDict(
            {str(i): SideCarLayer(cfg.d_model, cfg.d_side, cfg.mlp_mult, cfg.write_k,
                                  write_basis[i][:, :cfg.write_k] if write_basis is not None else None)
             for i in self.layer_ids}
        )

    def uses_layer(self, idx):
        return str(idx) in self.blocks

    def init_state(self, h):
        return torch.zeros(*h.shape[:-1], self.cfg.d_side, device=h.device, dtype=torch.float32)

    def step(self, idx, h, s, ctx):
        s, w = self.blocks[str(idx)](h.float(), s)
        return h + (ctx.scale * w).to(h.dtype), s, s
