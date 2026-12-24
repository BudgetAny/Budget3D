"""Budget3D adapter modules: ScaleMixer3D, MipNeRFIPE3D, RefineBlock, RefineStage.

Based on BudgetAny/Budget3D (`budget3d/models/adapters.py`, MIT License).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _zero(linear: nn.Linear) -> nn.Linear:
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def _trunc(shape, std: float = 0.02) -> nn.Parameter:
    return nn.Parameter(nn.init.trunc_normal_(torch.empty(*shape), std=std))


def fourier3d(pos: torch.Tensor, octaves: int = 4) -> torch.Tensor:
    w = (2.0 ** torch.arange(octaves, device=pos.device, dtype=pos.dtype)) * math.pi
    ang = pos.unsqueeze(-1) * w
    return torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * self.weight).type_as(x)


class ScaleMixer3D(nn.Module):
    def __init__(self, dim: int, n_sub: int, bott: int = 256):
        super().__init__()
        self.n_sub = n_sub
        self.pos = _trunc((n_sub, dim))
        self.down = nn.Linear(dim, bott)
        self.spatial_w = nn.Parameter(
            torch.eye(n_sub).expand(bott, n_sub, n_sub).contiguous()
            + 0.02 * torch.randn(bott, n_sub, n_sub)
        )
        self.spatial_b = nn.Parameter(torch.zeros(n_sub, bott))
        self.up = _zero(nn.Linear(n_sub * bott, dim))

    def forward(self, sub: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.down(sub + self.pos))
        h = torch.einsum("...sc,cts->...tc", h, self.spatial_w) + self.spatial_b
        return sub.mean(-2) + self.up(F.gelu(h).flatten(-2))


class MipNeRFIPE3D(nn.Module):
    def __init__(self, dim: int, bott: int = 256, octaves: int = 8, base_scale: int = 2, ipe_scale: float = 1.0):
        super().__init__()
        self.octaves, self.ipe_scale = octaves, ipe_scale
        self.base_var = ipe_scale * (2 * math.pi / 32 * base_scale) ** 2 / 12
        self.register_buffer("omega", 2.0 ** torch.arange(octaves, dtype=torch.float32), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(12 * octaves, bott), nn.SiLU(), _zero(nn.Linear(bott, dim)))

    def forward(self, centres: torch.Tensor, scale: int) -> torch.Tensor:
        mu = (2 * centres.float() - 1) * math.pi
        var_s = self.ipe_scale * (2 * math.pi * scale / 32) ** 2 / 12
        w = self.omega
        ang = mu.unsqueeze(-1) * w
        damp = torch.exp(-0.5 * w ** 2 * var_s)
        excess = torch.expm1(-0.5 * w ** 2 * max(var_s - self.base_var, 0.0))
        feats = torch.cat(
            [ang.sin() * damp, ang.cos() * damp, ang.sin() * excess, ang.cos() * excess], dim=-1
        ).flatten(-2)
        return self.mlp(feats)


# Attention inside `RefineBlock`. Each row is a tiny sequence (n = 2 or 8 slots, 4 heads x 32 dims)
# and the row count changes with every layout.
#   "fused": the same softmax attention written as explicit FP32 arithmetic on the q/k/v the block
#            produced. No backend call, so no per-shape setup (cuDNN SDPA pays ~27 ms the first time
#            it sees a row count), and a compiled graph fuses it into a few kernels.
#   "sdpa":  F.scaled_dot_product_attention, as before.
# Every block operation is executed in both modes; nothing here depends on weight values.
_REFINE_ATTN = "fused"


def _slot_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Softmax attention over the slots of each row. q, k, v: [m, n, heads, hd] -> [m, n, heads, hd] FP32."""
    qf, kf, vf = q.float(), k.float(), v.float()
    s = (qf.unsqueeze(2) * kf.unsqueeze(1)).sum(-1) * (q.shape[-1] ** -0.5)  # [m, query, key, heads]
    p = torch.softmax(s, dim=2)
    return (p.unsqueeze(-1) * vf.unsqueeze(1)).sum(2)


class RefineBlock(nn.Module):
    def __init__(self, width: int, heads: int, cond_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = _zero(nn.Linear(width, width))
        inner = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(width, inner), nn.GELU(approximate="tanh"), _zero(nn.Linear(inner, width))
        )
        self.ada = _zero(nn.Linear(cond_dim, 6 * width))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        m, n, w = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(F.silu(cond)).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1) + shift1
        q, k, v = self.qkv(h).reshape(m, n, 3, self.heads, self.head_dim).unbind(2)
        if _REFINE_ATTN == "fused":
            a = _slot_attention(q, k, v).reshape(m, n, w)
        else:
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            a = a.transpose(1, 2).reshape(m, n, w)
        x = x + gate1 * self.proj(a)
        h = self.norm2(x) * (1 + scale2) + shift2
        return x + gate2 * self.mlp(h)


class RefineStage(nn.Module):
    def __init__(
        self,
        n_ratio: int,
        width: int = 128,
        depth: int = 2,
        heads: int = 4,
        cond_dim: int = 1024,
        lat_ch: int = 16,
        zt_skip: bool = True,
    ):
        super().__init__()
        self.n_ratio, self.zt_skip = n_ratio, zt_skip
        self.bf16_blocks = True
        self.embed = nn.Linear(lat_ch, width)
        self.embed_zt = _zero(nn.Linear(lat_ch, width))
        self.pos_proj = nn.Linear(24, width)
        self.slots = _trunc((n_ratio, width))
        self.blocks = nn.ModuleList([RefineBlock(width, heads, cond_dim) for _ in range(depth)])
        self.out_norm = RMSNorm(width)
        self.out = _zero(nn.Linear(width, lat_ch))

    def forward(self, lat_parent, cond, rel_pos, z_stage=None, carry=None):
        rep = lat_parent.unsqueeze(1).expand(-1, self.n_ratio, -1)
        h = self.embed(rep) + self.slots + self.pos_proj(fourier3d(rel_pos))
        if self.zt_skip and z_stage is not None:
            h = h + self.embed_zt(z_stage)
        if carry is not None:
            h = h + carry.unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16_blocks and torch.cuda.is_available()):
            for blk in self.blocks:
                h = blk(h, cond)
        h = h.float()
        return rep + self.out(self.out_norm(h)), h


def wiener_hf_gain(t, rho: float = 0.25) -> torch.Tensor:
    t = torch.as_tensor(t, dtype=torch.float32)
    return t / torch.clamp(t ** 2 + rho ** 2 * (1 - t) ** 2, min=1e-6)
