"""Option 1: side-car persona stream.

A narrow residual stream s (d_side) runs alongside the base stream h. After base layer l:
    s <- s + MLP_l(norm(s) + R_l norm(h))
    h <- h + scale * W_l s          (W_l zero-initialized, so step 0 == base model)

Default is per-position (no attention inside the side-car): context reaches s only through the
base stream it reads, so s holds nothing the base residual does not.
attn_heads > 0 adds causal self-attention over s before the MLP (rotary positions, keys/values cached in ctx.cache
during generation): the side-car can then carry state across positions without writing it to the base stream.
const=True is the bandwidth floor: no read and no state, one learned d_model vector per layer added at every position.
const=True with write_k > 0: each layer's vector is restricted to span(U) (k fixed directions), only its k coefficients
are trained.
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
    attn_heads: int = 0  # >0: causal self-attention inside the side-car
    const: bool = False  # input-independent write: one learned vector per layer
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


def rope(x, pos):
    """rotary embedding: x (B, H, T, dh), pos (T,) absolute positions"""
    dh = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    ang = pos.float()[:, None] * inv
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class SideAttn(nn.Module):
    """Causal self-attention in d_side. `past` = (k, v) of earlier positions (generation); `key_mask` (B, S) bool marks
    real (non-pad) keys for left-padded batches. Returns the update and this call's full (k, v)."""

    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0
        self.h = heads
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, pos, past=None, key_mask=None):
        B, T, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        if past is not None:
            k, v = torch.cat([past[0].to(k), k], 2), torch.cat([past[1].to(v), v], 2)
        if past is None and key_mask is None:
            y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            S = k.shape[2]
            j, i = torch.arange(S, device=x.device), torch.arange(S - T, S, device=x.device)
            ok = (j[None, :] <= i[:, None])[None].expand(B, T, S)
            if key_mask is not None:
                km = key_mask.to(x.device).bool()
                km = torch.cat([km, km.new_ones(B, S - km.shape[1])], 1) if km.shape[1] < S else km[:, :S]
                ok = (ok & km[:, None, :]) | (j[None, :] == i[:, None])[None]  # a pad query still sees itself
            y = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=ok[:, None])
        return self.o(y.transpose(1, 2).reshape(B, T, d)), (k, v)


class ConstLayer(nn.Module):
    """One vector per layer. k > 0: the vector is U a, U (d_model, k) a fixed orthonormal buffer of base-derived
    directions and only the k coefficients a are trained (fixed directions, learned coefficients)."""

    def __init__(self, d_model, k=0, U=None):
        super().__init__()
        self.k = k
        if k:
            self.coef = nn.Parameter(torch.zeros(k))
            self.register_buffer("U", U.float().clone() if U is not None else torch.zeros(d_model, k))
        else:
            self.vec = nn.Parameter(torch.zeros(d_model))

    def __getattr__(self, name):
        if name == "vec" and self.__dict__.get("k"):
            return self.U @ self.coef
        return super().__getattr__(name)


class SideCarLayer(nn.Module):
    def __init__(self, d_model, d_side, mlp_mult, write_k=0, U=None, attn_heads=0):
        super().__init__()
        self.attn = SideAttn(d_side, attn_heads) if attn_heads else None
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

    def forward(self, h, s, pos=None, past=None, key_mask=None):
        r = self.read(self.norm_h(h))
        kv = None
        if self.attn is not None:
            a, kv = self.attn(s + r, pos, past, key_mask)
            s = s + a
        x = self.norm_s(s) + r
        s = s + self.down(nn.functional.silu(self.up(x)))
        return s, self.write(s), kv


class SideCar(PersonaModule):
    def __init__(self, cfg: SideCarConfig, write_basis: dict | None = None):
        """write_basis: {layer: (d_model, >=k) orthonormal} when cfg.write_k > 0 (omit when loading a checkpoint:
        the buffers are restored by load())."""
        super().__init__()
        self.cfg = cfg
        self.layer_ids = list(cfg.layers) if cfg.layers is not None else list(range(cfg.n_layers))
        if cfg.const:
            self.blocks = nn.ModuleDict({str(i): ConstLayer(cfg.d_model, cfg.write_k, write_basis[i][:, :cfg.write_k]
                                                            if write_basis is not None else None)
                                         for i in self.layer_ids})
            return
        self.blocks = nn.ModuleDict(
            {str(i): SideCarLayer(cfg.d_model, cfg.d_side, cfg.mlp_mult, cfg.write_k,
                                  write_basis[i][:, :cfg.write_k] if write_basis is not None else None, cfg.attn_heads)
             for i in self.layer_ids}
        )

    def uses_layer(self, idx):
        return str(idx) in self.blocks

    def init_state(self, h):
        return torch.zeros(*h.shape[:-1], self.cfg.d_side, device=h.device, dtype=torch.float32)

    def step(self, idx, h, s, ctx):
        blk = self.blocks[str(idx)]
        if self.cfg.const:
            return h + (ctx.scale * blk.vec).to(h.dtype), s, None
        if not self.cfg.attn_heads:
            s, w, _ = blk(h.float(), s)
            return h + (ctx.scale * w).to(h.dtype), s, s
        # Pure in (h, s) when no cache is used (training), so checkpoint recompute is safe. Keys/values are cached
        # only without grad (generation); PersonaLayer clears ctx.cache at the start of each new sequence.
        T = h.shape[1]
        cp = ctx.cache_position
        pos = cp.to(h.device) if cp is not None else torch.arange(T, device=h.device)
        decoding = cp is not None and int(cp[0]) > 0
        past = ctx.cache.get(("sa", idx)) if decoding else None
        assert not decoding or past is not None, "side-car attention: decoding step without cached keys"
        s, w, kv = blk(h.float(), s, pos, past, ctx.pad_mask)
        if not torch.is_grad_enabled() and cp is not None:
            ctx.cache[("sa", idx)] = kv
        return h + (ctx.scale * w).to(h.dtype), s, s
