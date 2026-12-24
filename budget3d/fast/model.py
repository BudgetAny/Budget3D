"""Budget3D-Idol & Budget3D-Idol-Turbo model definitions and `fast.py` baseline setup.

Based on BudgetAny/Budget3D (`budget3d/models/{denoiser,turbo,load}.py` and
`budget3d/sampling/fast.py`, MIT License).
"""
from __future__ import annotations

import json
import math
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tensordict import TensorDict

from .adapters import MipNeRFIPE3D, RMSNorm, RefineStage, ScaleMixer3D, _zero, wiener_hf_gain
from .octree import (
    N_CELL,
    N_CUBE,
    N_SOBOL,
    Layout,
    PooledOctreeLayout,
    cell_centers,
    cell_child_offsets,
    cells_to_cubes,
    cube_centers,
    cube_child_offsets,
    dense_layout,
    octree_permutation,
)

MAX_REFINE_ROWS = 32768

# Timestep embedding without a host-to-device copy. The SDK's `SinusoidalEmbedder.forward` rebuilds its
# frequency table on the CPU and moves it to the GPU on every call; that copy blocks the caller until
# the GPU has finished everything queued, at the start of every step. `_t_embed` is the same forward
# with the table built the same way once and kept on the device (False = call the module as before).
_SYNC_FREE_T_EMBED = True
_T_FREQS: dict = {}


def _t_embed(embedder, t):
    if (
        not _SYNC_FREE_T_EMBED
        or type(embedder).__name__ != "SinusoidalEmbedder"
        or not all(hasattr(embedder, a) for a in ("mlp", "frequency_embedding_size", "max_period", "two_pi"))
    ):
        return embedder(t)
    import numpy as np

    half = embedder.frequency_embedding_size // 2
    key = (half, embedder.max_period, str(t.device))
    freqs = _T_FREQS.get(key)
    if freqs is None:
        freqs = torch.exp(
            -np.log(embedder.max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        _T_FREQS[key] = freqs
    args = t[:, None].float() * freqs[None]
    if embedder.two_pi:
        args = args * 2 * torch.pi
    return embedder.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))
# Use cached step-invariant terms in `embed_tokens` (False = recompute them every call, as before).
_EMBED_CONSTS = True
PHASE_THRESHOLD = 0.5
LORA_RANK = 32
LORA_ALPHA = 128.0

ADAPTER_DEFAULTS = dict(
    mix_bott=256,
    ipe_bottleneck=256,
    refine_width=128,
    refine_depth=2,
    refine_heads=4,
    refine_zt_skip=True,
    use_hf_skip=True,
    hf_rho=0.25,
    use_ipe=True,
    use_scale_emb=True,
    multiscale_cascade=True,
    ipe_scale=1.0,
    reconstruct_point_features=True,
)


def ensure_idol_on_path(idol_root: str) -> None:
    if idol_root not in sys.path:
        sys.path.insert(0, idol_root)


def bf16_matmuls(enabled: bool = True):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled and torch.cuda.is_available())


def _chunked(stage, limit, lat, cond, rel_pos, z_stage, carry=None):
    rows = lat.shape[0]
    if rows <= limit:
        return stage(lat, cond, rel_pos, z_stage, carry)
    outs, hs = [], []
    for i in range(0, rows, limit):
        j = min(i + limit, rows)
        o, h = stage(lat[i:j], cond[i:j], rel_pos, z_stage[i:j], None if carry is None else carry[i:j])
        outs.append(o)
        hs.append(h)
    return torch.cat(outs), torch.cat(hs)


def _gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _take(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    a, c = x.shape[2], x.shape[3]
    return x.gather(1, idx[:, :, None, None].expand(-1, -1, a, c))


class PhaseState:
    def __init__(self, allow_uniform_fastpath: bool = True):
        self.slow = None
        self.uniform = None
        self.allow_uniform_fastpath = allow_uniform_fastpath

    def set_from_t01(self, t01: torch.Tensor) -> None:
        self.slow = (t01.float() >= PHASE_THRESHOLD).reshape(-1)
        if self.allow_uniform_fastpath:
            n = int(self.slow.sum())
            self.uniform = True if n == self.slow.numel() else (False if n == 0 else None)
        else:
            self.uniform = None

    def set_from_flags(self, flags, device) -> None:
        """Set the phase from host-side per-example booleans (no GPU->CPU sync).

        `flags[i]` is True when example i is in the slow phase (t01 >= PHASE_THRESHOLD).
        The per-example mask tensor is only materialised for a mixed-phase batch.
        """
        flags = [bool(f) for f in flags]
        n = sum(flags)
        if self.allow_uniform_fastpath and n == len(flags):
            self.uniform = True
        elif self.allow_uniform_fastpath and n == 0:
            self.uniform = False
        else:
            self.uniform = None
        self.slow = torch.tensor(flags, dtype=torch.bool, device=device) if self.uniform is None else None

    def set_uniform(self, slow: bool, batch: int, device) -> None:
        self.slow = torch.full((batch,), bool(slow), device=device)
        self.uniform = bool(slow) if self.allow_uniform_fastpath else None


class PhaseLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, state: PhaseState):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.state = state
        i, o = base.in_features, base.out_features
        dev = base.weight.device
        self.slow_A = nn.Parameter(torch.zeros(rank, i, device=dev))
        self.slow_B = nn.Parameter(torch.zeros(o, rank, device=dev))
        self.fast_A = nn.Parameter(torch.zeros(rank, i, device=dev))
        self.fast_B = nn.Parameter(torch.zeros(o, rank, device=dev))

    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        m = self.state.slow
        if m.numel() != x.shape[0]:
            m = m.repeat(x.shape[0] // m.numel())
        return m.reshape(-1, *([1] * (x.dim() - 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        st = self.state
        if st.slow is None:
            raise RuntimeError("PhaseLoRALinear: phase not set")
        xa = x if torch.is_autocast_enabled() else x.to(self.slow_A.dtype)
        if st.uniform is True:
            h, B = xa @ self.slow_A.t(), self.slow_B
        elif st.uniform is False:
            h, B = xa @ self.fast_A.t(), self.fast_B
        else:
            hs, hf = xa @ self.slow_A.t(), xa @ self.fast_A.t()
            m = self._mask(x).to(hs.dtype)
            h, B = torch.cat((hs * m, hf * (1 - m)), dim=-1), torch.cat((self.slow_B, self.fast_B), dim=1)
        flat = torch.addmm(
            out.reshape(-1, out.shape[-1]),
            h.reshape(-1, h.shape[-1]).to(out.dtype),
            B.t().to(out.dtype),
            alpha=self.scale,
        )
        return flat.view(out.shape)


class PhaseMergedLinear(nn.Module):
    """`PhaseLoRALinear` with both phases merged into the base weight ahead of time.

    W_slow = W + scale * (slow_B @ slow_A) and W_fast = W + scale * (fast_B @ fast_A) are formed
    once in FP32, so a phase-uniform batch costs exactly one linear per call. A mixed-phase batch
    evaluates both merged linears and selects per example.

    FP32 merged weights are kept for calls outside autocast; BF16 copies (the same rounding
    autocast applies to an FP32 weight) are used under BF16 autocast so the weight is not
    re-cast on every call.
    """

    def __init__(self, lora: PhaseLoRALinear):
        super().__init__()
        base = lora.base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.state = lora.state
        w = base.weight.detach().float()
        scale = float(lora.scale)
        w_slow = w + scale * (lora.slow_B.detach().float() @ lora.slow_A.detach().float())
        w_fast = w + scale * (lora.fast_B.detach().float() @ lora.fast_A.detach().float())
        bias = None if base.bias is None else base.bias.detach().float()
        self.register_buffer("w_slow", w_slow, persistent=False)
        self.register_buffer("w_fast", w_fast, persistent=False)
        self.register_buffer("w_slow_bf16", w_slow.to(torch.bfloat16), persistent=False)
        self.register_buffer("w_fast_bf16", w_fast.to(torch.bfloat16), persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        self.register_buffer(
            "bias_bf16", None if bias is None else bias.to(torch.bfloat16), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        st = self.state
        if torch.is_autocast_enabled():
            w_slow, w_fast, bias = self.w_slow_bf16, self.w_fast_bf16, self.bias_bf16
        else:
            w_slow, w_fast, bias = self.w_slow, self.w_fast, self.bias
        # Only the Python-level `uniform` flag is read on the phase-uniform path, so the
        # compiled block is guarded on one constant per phase and nothing else.
        if st.uniform is True:
            return F.linear(x, w_slow, bias)
        if st.uniform is False:
            return F.linear(x, w_fast, bias)
        m = st.slow
        if not torch.is_tensor(m):
            raise RuntimeError("PhaseMergedLinear: phase not set")
        if m.numel() != x.shape[0]:
            m = m.repeat(x.shape[0] // m.numel())
        m = m.reshape(-1, *([1] * (x.dim() - 1)))
        return torch.where(m, F.linear(x, w_slow, bias), F.linear(x, w_fast, bias))


def merge_turbo_lora(model):
    """Replace every `PhaseLoRALinear` by its exact two-phase merged form.

    Must run after ALL state dicts (base denoiser, LoRA, Turbo checkpoint) are loaded.
    """
    n = 0
    for blocks in (model.noise_refiner, model.context_refiner, model.blocks):
        for blk in blocks:
            for parent, name in ((blk.attn, "qkv"), (blk.attn, "out")):
                mod = getattr(parent, name)
                if isinstance(mod, PhaseLoRALinear):
                    setattr(parent, name, PhaseMergedLinear(mod))
                    n += 1
            for i in (0, 2):
                mod = blk.mlp.mlp[i]
                if isinstance(mod, PhaseLoRALinear):
                    blk.mlp.mlp[i] = PhaseMergedLinear(mod)
                    n += 1
    model._merged_lora_layers = n
    return model


# ---- packed variable-length block stages (pure tensor functions, one compile for all blocks) ----

_PI = 3.141592653589793
# In the last joint block, run the queries and the post-attention stage only for the rows `joint`
# returns (latent + camera); the block's context-row outputs are never read. Fixed-layout path
# only. Deliberately NOT applied to the packed pooled path: there every new layout has new stream
# lengths, and the kept-row attention calls are extra first-seen cuDNN shapes (measured +216 ms per
# new layout against 6.5 ms saved per step, a net loss at two layouts per 50 steps).
_LAST_BLOCK_KEPT_ROWS = True
# CFG with an unconditional context made of N identical rows (zero features give exactly that): run
# the unconditional stream on [latent | camera | one context row], the row's key weighted by N through
# a log N offset in the exact merge of the key sets. Fixed-layout path; needs the caller's check that
# the rows are identical (`neg_uniform`).
_UNCOND_COLLAPSE = True
# Fixed-layout CFG at batch <= this: run both streams of the joint as one packed pass
# (`_joint_cfg_packed`). At B=1 the two separate joints are limited by launch dispatch, not by the
# GPU; larger batches are GPU-bound and stay on the fixed-layout joints. 0 = off.
_PACKED_JOINT_MAX_B = 1
# Last block of that packed joint on the rows that are read afterwards only (latent + camera of each
# stream). Shapes are fixed for a fixed-layout budget, so no per-layout first-seen cost.
_PACKED_JOINT_KEPT_ROWS = True
# Turbo, single stream: replay the noise + camera refiner as a CUDA graph. After the harness's
# per-step layout read the GPU is idle while this section is dispatched, so its launch overhead is
# step time there (it is not at B=8 or in Idol, where the GPU is the limit). 0 = off.
_REFINE_GRAPH = True
_REFINE_GRAPH_MAX_B = 1
_REFINE_GRAPH_MAX = 16  # recorded signatures kept per model
# The same for the layout-independent start of the step (timestep embedding, point embedding and
# the cell / cube mixers over the whole grid), under the same conditions.
_PRE_GRAPH = True
# The Turbo B=1 joint (all 24 blocks, fixed shapes per budget and phase) as a third replayed graph;
# with `_JOINT_GRAPH_CHAIN` the graph records the residual-chain route (measured: graph alone +0.79%
# per step and bitwise equal; graph + chain only +0.1%, the chain is GPU-slower at one stream).
_JOINT_GRAPH = True
# Since the chain carries the cuBLASLt GELU-epilogue MLP it pays at one stream too: chain in the
# graph measured +2.98% per Turbo B=1 step over graph-only (it was +0.1% before the epilogue MLP).
_JOINT_GRAPH_CHAIN = True
# Idol (CFG) at B <= this: the same three replayed graphs as Turbo B=1 (layout-independent pre
# section, noise + camera refiner, packed CFG joint); shapes are fixed per token budget, so the
# graphs are shared by every object and layout.
_IDOL_GRAPHS = True
_IDOL_GRAPHS_MAX_B = 1
_IDOL_PRE_GRAPH = True
_IDOL_REFINE_GRAPH = True
_IDOL_JOINT_GRAPH = True
_PK_DT = torch.bfloat16  # matmul dtype of the packed stages (what BF16 autocast gives the eager blocks)


def _clamp_mul(x, f):
    f_t = f.tanh()
    return x * f_t + x * (f - f_t)


def _pk_pre(h, mod, idx, rn_w, rn_b, gate_w, content_w, final_w, f0, f1, f2, shift_table, qkv_w, qkv_b, qg, kg):
    """RePo3D + norm1/adaLN + qkv + RoPE + MultiHeadRMSNorm on packed tokens h [T, C] (FP32)."""
    T, C = h.shape[0], h.shape[1]
    hn = F.layer_norm(h, (C,), rn_w, rn_b, 1e-5)
    out = F.linear(F.silu(F.linear(hn, gate_w)) * F.linear(hn, content_w), final_w)
    dp = out.reshape(T, 16, 3)
    ang = torch.cat(
        [
            _clamp_mul(dp[..., 0].unsqueeze(-1), f0) * _PI,
            _clamp_mul(dp[..., 1].unsqueeze(-1), f1) * _PI,
            _clamp_mul(dp[..., 2].unsqueeze(-1), f2) * _PI,
        ],
        dim=-1,
    )
    cos, sin = ang.cos(), ang.sin()
    m = mod + shift_table
    shift_msa, scale_msa = m[:, :C], m[:, C : 2 * C]
    a = F.layer_norm(h, (C,), None, None, 1e-6)
    a = a * (1 + scale_msa)[idx] + shift_msa[idx]
    qkv = F.linear(a.to(_PK_DT), qkv_w, qkv_b).reshape(T, 3, 16, 64)

    def rot_norm(x, g):
        x0, x1 = x.float().reshape(T, 16, 32, 2).unbind(-1)
        r = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2).to(_PK_DT)
        return (F.normalize(r.float(), dim=-1) * g * 8.0).to(_PK_DT)

    return rot_norm(qkv[:, 0], qg), rot_norm(qkv[:, 1], kg), qkv[:, 2].contiguous()


# RePo3D gate_map/content_map as one stacked GEMM in the packed `_pk_pre_qkv` stage.
_PK_STACK_REPO = True


def _pk_pre_qkv(h, mod, idx, rn_w, rn_b, gate_w, content_w, final_w, f0, f1, f2, shift_table, qkv_w, qkv_b, qg, kg):
    """`_pk_pre` up to its two GEMM outputs: qkv [T, 3072] and delta_pos [T, 48] (FP32). The angles,
    cos/sin, rotation and q/k RMSNorm follow in `ops.rope_norm` (same signature as `_pk_pre`; the
    frequency and gamma arguments are not used here)."""
    C = h.shape[1]
    hn = F.layer_norm(h, (C,), rn_w, rn_b, 1e-5)
    if _PK_STACK_REPO:
        # gate_map and content_map as one GEMM on their stacked weights, as on the fixed-layout path:
        # each output column is the same dot product as before.
        r = gate_w.shape[0]
        gc = F.linear(hn, torch.cat([gate_w, content_w]))
        dp = F.linear(F.silu(gc[:, :r]) * gc[:, r:], final_w)
    else:
        dp = F.linear(F.silu(F.linear(hn, gate_w)) * F.linear(hn, content_w), final_w)
    m = mod + shift_table
    shift_msa, scale_msa = m[:, :C], m[:, C : 2 * C]
    a = F.layer_norm(h, (C,), None, None, 1e-6)
    a = a * (1 + scale_msa)[idx] + shift_msa[idx]
    return F.linear(a.to(_PK_DT), qkv_w, qkv_b), dp


def _pk_post(h, o, mod, idx, shift_table, out_w, out_b, w0, b0, w2, b2):
    """attn.out + gated residual + norm2/adaLN + MLP + gated residual on packed tokens."""
    T, C = h.shape[0], h.shape[1]
    m = mod + shift_table
    gate_msa, shift_mlp = m[:, 2 * C : 3 * C], m[:, 3 * C : 4 * C]
    scale_mlp, gate_mlp = m[:, 4 * C : 5 * C], m[:, 5 * C :]
    h = h + F.linear(o.reshape(T, C), out_w, out_b) * gate_msa[idx]
    a = F.layer_norm(h, (C,), None, None, 1e-6)
    a = a * (1 + scale_mlp)[idx] + shift_mlp[idx]
    y = F.linear(F.gelu(F.linear(a.to(_PK_DT), w0, b0), approximate="tanh"), w2, b2)
    return h + y * gate_mlp[idx]


# Attention kernel of the packed path: "cudnn" = one cuDNN SDPA call per group of equal-length
# streams (the two CFG streams of an object), "fa2" = one flash_attn_varlen_func call,
# "sdpa" = the per-group code with PyTorch's default SDPA dispatch (works in FP32; reference only).
_PK_ATTN = "cudnn"


def _packed_attention(q, k, v, cu, max_len, groups):
    """Self-attention confined to each stream of packed q/k/v [T, H, D] -> [T, H, D].

    `groups` is a list of (offset, n_streams, length): n_streams adjacent streams of identical
    length starting at token `offset`. No padding in either mode.
    """
    if _PK_ATTN == "fa2":
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len)
    import contextlib

    from torch.nn.attention import SDPBackend, sdpa_kernel

    hh, dd = q.shape[1], q.shape[2]
    outs = []
    ctx = sdpa_kernel(SDPBackend.CUDNN_ATTENTION) if _PK_ATTN == "cudnn" else contextlib.nullcontext()
    with ctx:
        for a, s, l in groups:
            e = a + s * l
            o = F.scaled_dot_product_attention(
                q[a:e].reshape(s, l, hh, dd).permute(0, 2, 1, 3),
                k[a:e].reshape(s, l, hh, dd).permute(0, 2, 1, 3),
                v[a:e].reshape(s, l, hh, dd).permute(0, 2, 1, 3),
            )
            outs.append(o.permute(0, 2, 1, 3).reshape(s * l, hh, dd))
    return torch.cat(outs)


# Tail split of the packed path's per-group cuDNN calls (see the 128-key-tile note further down):
# keys [main | tail] with len(main) % 128 == 0, both through cuDNN with logsumexp, merged exactly by
#     out = o_tail + sigmoid(lse_main - lse_tail) * (o_main - o_tail)
# once over the whole packed tensor inside the compiled post stage (`_pk_post_split`).
_PK_TAIL_SPLIT = True
_PK_TILE = 128


def _attn_lse(q, k, v):
    """Attention output and per-query log-sum-exp for [S, H, Lq, D] x [S, H, Lk, D]."""
    if _PK_ATTN == "cudnn":
        r = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False)
        return r[0], r[1]
    # reference only (any dtype): explicit scores
    s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    return torch.softmax(s, dim=-1) @ v, torch.logsumexp(s.float(), dim=-1, keepdim=True)


def _packed_attention_split(q, k, v, groups):
    """Tail-split form of `_packed_attention`: returns (o_main, lse_main, o_tail, lse_tail), packed
    [T, H, D] / [T, H, 1]. Groups whose length is already a multiple of the tile (or below it) run
    one call and report it as both parts, for which the merge returns o_main bit-exactly."""
    T, hh, dd = q.shape
    om, ot = torch.empty_like(q), torch.empty_like(q)
    lm = torch.empty((T, hh, 1), device=q.device, dtype=torch.float32)
    lt = torch.empty((T, hh, 1), device=q.device, dtype=torch.float32)
    for a, s, l in groups:
        e = a + s * l
        qp = q[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        kp = k[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        vp = v[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        la = (l // _PK_TILE) * _PK_TILE
        if la == 0 or la == l:
            o1, l1 = _attn_lse(qp, kp, vp)
            o2, l2 = o1, l1
        else:
            o1, l1 = _attn_lse(qp, kp[:, :, :la], vp[:, :, :la])
            o2, l2 = _attn_lse(qp, kp[:, :, la:], vp[:, :, la:])
        om[a:e].view(s, l, hh, dd).copy_(o1.permute(0, 2, 1, 3))
        ot[a:e].view(s, l, hh, dd).copy_(o2.permute(0, 2, 1, 3))
        lm[a:e].view(s, l, hh, 1).copy_(l1.permute(0, 2, 1, 3))
        lt[a:e].view(s, l, hh, 1).copy_(l2.permute(0, 2, 1, 3))
    return om, lm, ot, lt


# Merge of the two key-set results by `ops.merge_pack`: one kernel per group reads the cuDNN outputs
# in place and writes the merged rows into the packed buffer (no packed om/ot/lm/lt copies); the
# post stage is then `_pk_post`. False = `_packed_attention_split` + `_pk_post_split`.
_PK_MERGE_KERNEL = True
# `_UNCOND_COLLAPSE` on the packed pooled path: each object's unconditional stream is packed as
# [latent | camera | one context row]; the row's key is weighted by its multiplicity N through a
# log N offset in the merge (done in `ops.merge_pack.merge_rep_into`, which evaluates that single
# key itself). Needs the caller's check that the context rows are identical (`neg_uniform`).
_PK_UNCOND_COLLAPSE = True
# Packed-path attention through FlashAttention-4 (`ops.fa4`): one call per group over all its keys
# (no tail split); collapsed groups keep the repeated-row merge with a single main part.
_PK_FA4 = True
# ... as ONE variable-length FA4 call over every stream of the packed tensor (cu_seqlens; a collapsed
# stream's repeated last row is excluded from its keys by seqused_k), then the repeated-row merges.
_PK_FA4_VARLEN = True
# Pooled packed joint: last block on the kept rows only (latent + camera of each stream), as the
# fixed and B=1 routes do; under FA4 its kept-row attention has no per-shape setup cost.
_POOLED_KEPT_ROWS = True
# The per-object head + expansion after the packed joint (CPU-bound: ~10 ms of launches for 8
# objects while the GPU idles) replayed as one CUDA graph per layout object (`_layout_graph`).
_POOLED_POST_GRAPH = True
# The whole pooled step (pre-joint, joint, post) as one CUDA graph per layout (supersedes the above).
_POOLED_STEP_GRAPH = False
_LAYOUT_GRAPH_MAX = 8  # recorded signatures kept (all of the current layout)
_LAYOUT_GRAPH_AFTER = 6  # record on the 6th call with a layout (Idol: the step-5 layout, 45 steps)
# The B=1 packed joint's kept-row last block through the same single varlen call (bitwise equal;
# measured -0.13%, i.e. no gain at one object, so off).
_B1_KEPT_VARLEN = False
_FA4_VARLEN_META: dict = {}


def _fa4_varlen_meta(groups, T, device):
    key = (tuple(tuple(g[:3]) + ((True,) if len(g) > 3 else ()) for g in groups), T, device)
    m = _FA4_VARLEN_META.get(key)
    if m is None:
        cu, used, pos = [0], [], 0
        for g in groups:
            a, s, l = g[0], g[1], g[2]
            if a != pos or (len(g) > 3 and s != 1):
                return None
            for _ in range(s):
                pos += l
                cu.append(pos)
                used.append(l - 1 if len(g) > 3 else l)
        if pos != T:
            return None
        ml = max(g[2] for g in groups)
        m = (
            torch.tensor(cu, dtype=torch.int32, device=device),
            torch.tensor(used, dtype=torch.int32, device=device),
            ml,
        )
        if len(_FA4_VARLEN_META) > 64:
            _FA4_VARLEN_META.clear()
        _FA4_VARLEN_META[key] = m
    return m


def _packed_attention_merged(q, k, v, groups):
    """Tail-split attention of the packed path with the exact merge done per group: returns the
    attention output over all keys, packed [T, H*D]. Same cuDNN calls as `_packed_attention_split`."""
    from .ops import merge_pack

    T, hh, dd = q.shape
    out = torch.empty((T, hh * dd), device=q.device, dtype=q.dtype)
    if _PK_FA4 and _PK_ATTN == "cudnn":
        from .ops import fa4

        if fa4.available() and _PK_FA4_VARLEN:
            vm = _fa4_varlen_meta(groups, T, q.device)
            if vm is not None:
                cu, used, ml = vm
                _, lse = fa4.attn_varlen(q, k, v, cu, used, ml, out.view(T, hh, dd))
                for g in groups:
                    if len(g) > 3:
                        a, l = g[0], g[2]
                        e = a + l
                        o_main = out[a:e].view(1, l, hh, dd).permute(0, 2, 1, 3)
                        # in place: each output element is read and then written by the same program
                        merge_pack.merge_rep_into(
                            out[a:e], o_main, lse[:, a:e], None, None, q[a:e], k[e - 1], v[e - 1], g[3]
                        )
                return out
        if fa4.available():
            for g in groups:
                a, s, l = g[0], g[1], g[2]
                e = a + s * l
                qs, ks, vs = q[a:e].view(s, l, hh, dd), k[a:e].view(s, l, hh, dd), v[a:e].view(s, l, hh, dd)
                if len(g) > 3:
                    nm = l - 1
                    o1, l1 = fa4.attn(qs, ks[:, :nm], vs[:, :nm], True)
                    merge_pack.merge_rep_into(
                        out[a:e], o1.permute(0, 2, 1, 3), l1.unsqueeze(-1), None, None,
                        q[a:e], k[e - 1], v[e - 1], g[3],
                    )
                else:
                    fa4.attn(qs, ks, vs, False, out=out[a:e].view(s, l, hh, dd))
            return out
    for g in groups:
        a, s, l = g[0], g[1], g[2]
        e = a + s * l
        qp = q[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        kp = k[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        vp = v[a:e].view(s, l, hh, dd).permute(0, 2, 1, 3)
        if len(g) > 3:
            # One stream whose last row stands for N identical rows (g[3] = log N). Keys: aligned
            # part of the other rows, the rest of them, and the repeated row (inside the merge).
            assert s == 1 and l >= 2
            nm = l - 1
            la = (nm // _PK_TILE) * _PK_TILE
            if la == 0 or la == nm:
                o1, l1 = _attn_lse(qp, kp[:, :, :nm], vp[:, :, :nm])
                o2 = l2 = None
            else:
                o1, l1 = _attn_lse(qp, kp[:, :, :la], vp[:, :, :la])
                o2, l2 = _attn_lse(qp, kp[:, :, la:nm], vp[:, :, la:nm])
            merge_pack.merge_rep_into(out[a:e], o1, l1, o2, l2, q[a:e], k[e - 1], v[e - 1], g[3])
            continue
        la = (l // _PK_TILE) * _PK_TILE
        if la == 0 or la == l:
            o1, _ = _attn_lse(qp, kp, vp)
            out[a:e].view(s, l, hh, dd).copy_(o1.permute(0, 2, 1, 3))
        else:
            o1, l1 = _attn_lse(qp, kp[:, :, :la], vp[:, :, :la])
            o2, l2 = _attn_lse(qp, kp[:, :, la:], vp[:, :, la:])
            merge_pack.merge_into(out[a:e], o1, l1, o2, l2)
    return out


def _pk_post_split(h, om, lm, ot, lt, mod, idx, shift_table, out_w, out_b, w0, b0, w2, b2):
    """`_pk_post` preceded by the exact FP32 merge of the two key sets."""
    T, C = h.shape[0], h.shape[1]
    otf = ot.float()
    o = (otf + torch.sigmoid(lm - lt) * (om.float() - otf)).to(_PK_DT)
    m = mod + shift_table
    gate_msa, shift_mlp = m[:, 2 * C : 3 * C], m[:, 3 * C : 4 * C]
    scale_mlp, gate_mlp = m[:, 4 * C : 5 * C], m[:, 5 * C :]
    h = h + F.linear(o.reshape(T, C), out_w, out_b) * gate_msa[idx]
    a = F.layer_norm(h, (C,), None, None, 1e-6)
    a = a * (1 + scale_mlp)[idx] + shift_mlp[idx]
    y = F.linear(F.gelu(F.linear(a.to(_PK_DT), w0, b0), approximate="tanh"), w2, b2)
    return h + y * gate_mlp[idx]


# Residual-chain route of the packed path (`model._packed_chain`): the residual adds and norms between
# the library sections run in the `ops.resnorm` row kernels with a per-row stream index, as on the
# fixed-layout path (`_RES_CHAIN`): x1 is never written, x2 is read once at the block boundary.
# These two compiled stages are the library sections between the kernels.
_PK_RES_CHAIN = True


# RePo norm of the residual-chain boundary folded into the gate/content GEMM. repo.norm is an affine
# LayerNorm, so with mu, rs = mean, 1/sqrt(var + eps) of the row and Wgc = [gate; content]:
#   Wgc (rs (x - mu) w + b) = rs (Wf x - mu cs) + cb,   Wf = Wgc diag(w), cs = Wf 1, cb = Wgc b.
# The boundary kernel then writes only (mu, rs) per row instead of the FP32 normed row (4 B/elt of
# its ~18 B/elt), and the TF32 GEMM reads the residual x2 the kernel writes anyway. Error vs FP64 of
# delta_pos on real Idol activations: same as the TF32 GEMM on the normed row (mean ratio 1.01;
# |mean|/std of the residual rows <= 0.29, so no cancellation). Off below _REPO_FOLD_MIN_ROWS
# (one-stream steps, where the kernel is not bandwidth-bound and the saving is nil).
_REPO_FOLD = True
_REPO_FOLD_MIN_ROWS = 6000
_REPO_FOLD_CACHE: dict = {}


def _repo_fold(repo):
    """(Wf, cs, cb) for `repo` (FP32; sums in FP64), or None if the fold does not apply."""
    c = _REPO_FOLD_CACHE.get(id(repo))
    if c is not None and c[0] is repo.norm.weight:
        return c[1]
    w, b = repo.norm.weight, repo.norm.bias
    gw, cw = repo.gate_map.weight, repo.content_map.weight
    out = None
    if (
        w is not None and b is not None and w.dtype == torch.float32 and gw.dtype == torch.float32
        and repo.gate_map.bias is None and repo.content_map.bias is None
    ):
        wgc = torch.cat([gw, cw]).detach().double()
        wf = wgc * w.detach().double()[None, :]
        out = (wf.float().contiguous(), wf.sum(1).float(), (wgc @ b.detach().double()).float())
    _REPO_FOLD_CACHE[id(repo)] = (repo.norm.weight, out)
    return out


def _pk_pre_b_st(n1, x2, st, wf, cs, cb, final_w, qkv_w, qkv_b):
    """`_pk_pre_b` with the RePo norm folded into the gate/content GEMM (`_repo_fold`)."""
    r = wf.shape[0] // 2
    g = F.linear(x2, wf)
    mu, rs = st[:, 0:1], st[:, 1:2]
    ga = rs * (g[:, :r] - mu * cs[:r]) + cb[:r]
    co = rs * (g[:, r:] - mu * cs[r:]) + cb[r:]
    dp = F.linear(F.silu(ga) * co, final_w)
    return F.linear(n1, qkv_w, qkv_b), dp


def _pk_pre_b(n1, rn, gc_w, final_w, qkv_w, qkv_b):
    """`_pk_pre_qkv` from the two normed rows the boundary kernel writes: n1 (norm1 + adaLN, BF16)
    and rn (RePo norm, FP32). Returns qkv [T, 3072] and delta_pos [T, 48] (FP32)."""
    r = gc_w.shape[0] // 2
    gc = F.linear(rn, gc_w)
    dp = F.linear(F.silu(gc[:, :r]) * gc[:, r:], final_w)
    return F.linear(n1, qkv_w, qkv_b), dp


# MLP of the packed chain with the up-projection's bias + GELU-tanh in the cuBLASLt GEMM epilogue
# (eager `torch._addmm_activation`): the pre-activation is never written to memory and GELU is applied
# to the FP32 accumulator before the BF16 rounding. 0 = rows never; else used up to this many rows.
_PK_MLP_EPILOGUE_MAX_ROWS = 1 << 30


# MLP up-projection + GELU through quack's sm90 ping-pong GEMM (`ops.qgemm`) instead of cuBLASLt's
# GELU epilogue: ~20-30% faster on these K=1024 shapes at the power cap.
_QUACK_MLP_UP = True


def _mlp_epilogue(n2, w0, b0, w2, b2):
    if _QUACK_MLP_UP and n2.dim() == 2 and n2.is_cuda and n2.dtype == torch.bfloat16:
        from .ops import qgemm

        if qgemm.available():
            return F.linear(qgemm.up_gelu(n2, w0, b0), w2, b2)
    return F.linear(torch._addmm_activation(b0, n2, w0.t(), use_gelu=True), w2, b2)


# The same epilogue MLP in the fixed-layout residual chain (`chain`, rows = S * L).
_FIX_MLP_EPILOGUE_MAX_ROWS = 1 << 30
_MLP_BF16_CACHE: dict = {}


def _mlp_bf16(block):
    """(w0, b0, w2, b2) in BF16 for `block.mlp.mlp` = [Linear, GELU-tanh, Linear] under BF16 autocast:
    the copies autocast would make of plain Linear parameters, or the active phase's merged BF16
    buffers of a `PhaseMergedLinear`. None if neither applies (e.g. a mixed-phase batch)."""
    seq = block.mlp.mlp
    act = seq[1]
    if not (isinstance(act, nn.GELU) and act.approximate == "tanh"):
        return None
    out = []
    for lin in (seq[0], seq[2]):
        if isinstance(lin, PhaseMergedLinear):
            u = lin.state.uniform
            if u is None or lin.bias_bf16 is None:
                return None
            out += [lin.w_slow_bf16 if u else lin.w_fast_bf16, lin.bias_bf16]
        elif type(lin) is nn.Linear and lin.bias is not None:
            c = _MLP_BF16_CACHE.get(id(lin))
            if c is None or c[0] is not lin.weight:
                c = _MLP_BF16_CACHE[id(lin)] = (
                    lin.weight, lin.weight.detach().to(torch.bfloat16), lin.bias.detach().to(torch.bfloat16)
                )
            out += [c[1], c[2]]
        else:
            return None
    return tuple(out)


# qkv projection of the residual-chain blocks (after the boundary kernel) through quack's sm90 GEMM
# (`ops.qgemm`), outside the compiled pre stage. Bitwise equal to the cuBLAS GEMM on these shapes.
_QUACK_QKV = False
_QKV_BF16_CACHE: dict = {}


def _qkv_bf16(block):
    """(w, b) in BF16 for `block.attn.qkv` as BF16 autocast uses them, or None (also when quack is off)."""
    from .ops import qgemm

    if not qgemm.available() or not torch.is_autocast_enabled():
        return None
    lin = block.attn.qkv
    if isinstance(lin, PhaseMergedLinear):
        u = lin.state.uniform
        if u is None or lin.bias_bf16 is None:
            return None
        return (lin.w_slow_bf16 if u else lin.w_fast_bf16, lin.bias_bf16)
    if type(lin) is nn.Linear and lin.bias is not None:
        c = _QKV_BF16_CACHE.get(id(lin))
        if c is None or c[0] is not lin.weight:
            c = _QKV_BF16_CACHE[id(lin)] = (
                lin.weight, lin.weight.detach().to(torch.bfloat16), lin.bias.detach().to(torch.bfloat16)
            )
        return (c[1], c[2])
    return None


def _pk_dp_st(x2, st, wf, cs, cb, final_w):
    """delta_pos part of `_pk_pre_b_st` alone (qkv through `ops.qgemm`)."""
    r = wf.shape[0] // 2
    g = F.linear(x2, wf)
    mu, rs = st[:, 0:1], st[:, 1:2]
    ga = rs * (g[:, :r] - mu * cs[:r]) + cb[:r]
    co = rs * (g[:, r:] - mu * cs[r:]) + cb[r:]
    return F.linear(F.silu(ga) * co, final_w)


def _pk_mlp(n2, w0, b0, w2, b2):
    return F.linear(F.gelu(F.linear(n2, w0, b0), approximate="tanh"), w2, b2)


def _packed_block_params(repo, block):
    bf = _PK_DT
    attn, mlp = block.attn, block.mlp.mlp
    assert attn.num_heads == 16 and attn.head_dim == 64
    assert abs(block.norm1.eps - 1e-6) < 1e-12 and abs(repo.norm.eps - 1e-5) < 1e-12
    assert abs(attn.q_norm.scale - 8.0) < 1e-12
    d = lambda p: p.detach()
    pre = (
        d(repo.norm.weight), d(repo.norm.bias), d(repo.gate_map.weight), d(repo.content_map.weight),
        d(repo.final_map.weight), d(repo.freqs_0), d(repo.freqs_1), d(repo.freqs_2),
        d(block.shift_table).float(), d(attn.qkv.weight).to(bf), d(attn.qkv.bias).to(bf),
        d(attn.q_norm.gamma), d(attn.k_norm.gamma),
    )
    post = (
        d(block.shift_table).float(), d(attn.out.weight).to(bf), d(attn.out.bias).to(bf),
        d(mlp[0].weight).to(bf), d(mlp[0].bias).to(bf), d(mlp[2].weight).to(bf), d(mlp[2].bias).to(bf),
    )
    return pre, post


def _build_budget3d_class(idol_root: str):
    ensure_idol_on_path(idol_root)
    from idol.models.dit import LatentSeqMMFlowModel

    class Budget3DModel(LatentSeqMMFlowModel):
        def __init__(
            self,
            mix_bott=256,
            ipe_bottleneck=256,
            refine_width=128,
            refine_depth=2,
            refine_heads=4,
            refine_zt_skip=True,
            use_hf_skip=True,
            hf_rho=0.25,
            use_ipe=True,
            use_scale_emb=True,
            multiscale_cascade=True,
            ipe_scale=1.0,
            reconstruct_point_features=True,
            **idol_args,
        ):
            super().__init__(**idol_args)
            self.float()
            self.dtype = torch.float32
            d = idol_args["model_channels"]
            c = idol_args["in_channels"]
            self.use_hf_skip, self.hf_rho = use_hf_skip, hf_rho
            self.multiscale_cascade = multiscale_cascade
            self.bf16_blocks = True
            self.reconstruct_point_features = reconstruct_point_features

            self.bp_mixers = nn.ModuleDict({"2": ScaleMixer3D(d, 2, mix_bott), "4": ScaleMixer3D(d, 8, mix_bott)})
            self.bp_ipe = MipNeRFIPE3D(d, ipe_bottleneck, ipe_scale=ipe_scale) if use_ipe else None
            self.bp_scale_emb = nn.Parameter(torch.zeros(4, d)) if use_scale_emb else None
            self.bp_refiners = nn.ModuleDict(
                {
                    "2": RefineStage(2, refine_width, refine_depth, refine_heads, d, c, refine_zt_skip),
                    "4": RefineStage(8, refine_width, refine_depth, refine_heads, d, c, refine_zt_skip),
                }
            )
            self.bp_feat_proj = nn.Sequential()
            self.bp_feat_proj.add_module("norm", RMSNorm(refine_width))
            self.bp_feat_proj.add_module("out", _zero(nn.Linear(refine_width, d)))

            for name, size in (("perm_to_octree", N_SOBOL), ("inv_perm", N_SOBOL)):
                self.register_buffer(name, torch.zeros(size, dtype=torch.long), persistent=False)
            self.register_buffer("cube_to_cells", torch.zeros(N_CUBE, 8, dtype=torch.long), persistent=False)
            self.register_buffer("cell_ctr", torch.zeros(N_CELL, 3), persistent=False)
            self.register_buffer("cube_ctr", torch.zeros(N_CUBE, 3), persistent=False)

        def bind_geometry(self):
            perm, inv = octree_permutation(self.pos_pe[0])
            dev = self.pos_pe.device
            self.perm_to_octree, self.inv_perm = perm.to(dev), inv.to(dev)
            j = torch.arange(N_CUBE, device=dev)
            jx, jy, jz = j // 64, (j // 8) % 8, j % 8
            off = torch.tensor([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=dev)
            self.cube_to_cells = (
                ((2 * jx[:, None] + off[:, 0]) * 16 + (2 * jy[:, None] + off[:, 1])) * 16
                + (2 * jz[:, None] + off[:, 2])
            )
            self.cell_ctr, self.cube_ctr = cell_centers(dev), cube_centers(dev)
            return self

        def embed_context(self, cond):
            h = self.cond_embedder(cond["feature1"]) + self.cond_embedder2(cond["feature2"])
            h = h.type(self.dtype)
            for repo, block in zip(self.context_repo_layers, self.context_refiner):
                h = self._run(repo, block, h)
            return h.float()

        def _embed_consts(self):
            """Step-invariant terms of `embed_tokens`, functions of the weights and fixed geometry only:
            pos_embedder(pos_pe), and the IPE of every cube / cell centre (gathered per layout later).
            Recomputed if the matmul precision mode changes, so a cached value always equals what the
            uncached expression would produce in the current mode."""
            key = (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                torch.is_autocast_enabled(),
                self.pos_pe.device,
            )
            c = self.__dict__.get("_embed_const_cache")
            if c is None or c[0] != key:
                pos = self.pos_embedder(self.pos_pe).type(self.dtype)
                ipe4 = ipe2 = None
                if self.bp_ipe is not None:
                    ipe4 = self.bp_ipe(self.cube_ctr[None], 4)
                    ipe2 = self.bp_ipe(self.cell_ctr[None], 2)
                c = (key, pos, ipe4, ipe2)
                self.__dict__["_embed_const_cache"] = c
            return c

        def embed_tokens(self, z, layout, grid=None):
            cached = _EMBED_CONSTS
            if cached:
                _, pos, ipe4, ipe2 = self._embed_consts()
            else:
                pos = self.pos_embedder(self.pos_pe).type(self.dtype)
            if grid is not None:
                # layout-independent part already computed by `_embed_grid` (octree layouts only)
                h_oct, h2, h4 = grid
                h = h_oct
                b, d = h.shape[0], h.shape[-1]
            else:
                h = self.input_layer(z).type(self.dtype)
                h = h + pos
                if layout.is_dense:
                    return h
                b, d = h.shape[0], h.shape[-1]
                h_oct = h[:, self.perm_to_octree]
                h2 = (
                    self.bp_mixers["2"](h_oct.reshape(b, 16, 16, 16, 2, d))
                    if self.multiscale_cascade
                    else h_oct.reshape(b, 16, 16, 16, 2, d).mean(-2)
                )
                h4 = (
                    self.bp_mixers["4"](cells_to_cubes(h2))
                    if self.multiscale_cascade
                    else cells_to_cubes(h2).mean(-2)
                )
            tok4 = _gather(h4.reshape(b, N_CUBE, d), layout.idx4)
            tok2 = _gather(h2.reshape(b, N_CELL, d), layout.idx2)
            tok1 = _gather(h_oct, self._points_of(layout.idx1))
            if self.bp_ipe is not None and cached:
                # IPE acts on each centre independently, so gathering the per-centre table replaces
                # embedding the gathered centres (bitwise equal on every layout checked, B=1 and B=8)
                tok4 = tok4 + _gather(ipe4.expand(b, -1, -1), layout.idx4).type(tok4.dtype)
                tok2 = tok2 + _gather(ipe2.expand(b, -1, -1), layout.idx2).type(tok2.dtype)
            elif self.bp_ipe is not None:
                tok4 = tok4 + self.bp_ipe(_gather(self.cube_ctr.expand(b, -1, -1), layout.idx4), 4).type(tok4.dtype)
                tok2 = tok2 + self.bp_ipe(_gather(self.cell_ctr.expand(b, -1, -1), layout.idx2), 2).type(tok2.dtype)
            if self.bp_scale_emb is not None:
                e = self.bp_scale_emb.type(h.dtype)
                tok4, tok2, tok1 = tok4 + e[2], tok2 + e[1], tok1 + e[0]
            return torch.cat([tok4, tok2, tok1], dim=1)

        @staticmethod
        def _points_of(cell_idx):
            return (2 * cell_idx.unsqueeze(-1) + torch.arange(2, device=cell_idx.device)).flatten(1)

        def _run(self, repo, block, h, t_mod=None, eager_uncompiled: bool = False):
            if eager_uncompiled:
                rot = type(repo).forward(repo, h)
                with bf16_matmuls(self.bf16_blocks):
                    return type(block).forward(block, h, mod=t_mod, rotary_emb=rot)
            fused = self.__dict__.get("_fused_block")
            if fused is not None and t_mod is not None:
                with bf16_matmuls(self.bf16_blocks):
                    out = fused(block, repo, h, t_mod)
                if out is not None:
                    return out
            if fused is not None and t_mod is None:
                with bf16_matmuls(self.bf16_blocks):
                    out = _ctx_block_forward(block, repo, h)
                if out is not None:
                    return out
            rot = repo(h)
            with bf16_matmuls(self.bf16_blocks):
                return block(h, mod=t_mod, rotary_emb=rot)

        def refine_latent_and_camera(self, h_x, cam, t_mod, eager_uncompiled: bool = False):
            for repo, block in zip(self.noise_repo_layers, self.noise_refiner):
                h_x = self._run(repo, block, h_x, t_mod, eager_uncompiled=eager_uncompiled)
            return h_x.float(), self.cam_refiner(cam).type(self.dtype)

        def _graph_replay(self, name, fn, args):
            """`fn(*args)` (tensors in, tuple of tensors out) replayed as a CUDA graph: the same kernels
            on the same inputs, recorded once per input signature and LoRA phase. The inputs of every
            call are copied into the graph's input buffers before the replay; nothing is reused
            between calls. The returned tensors are the graph's output buffers and are overwritten by
            the next call with the same signature, so the caller must consume them within the step.
            Returns None when the route does not apply (caller then calls `fn` directly)."""
            st = getattr(self, "phase_state", None)
            phase = None if st is None else st.uniform
            if (st is not None and phase is None) or not all(torch.is_tensor(a) and a.is_cuda for a in args):
                return None
            key = (
                name, tuple((tuple(a.shape), a.dtype, a.device) for a in args), phase,
                self.bf16_blocks, torch.is_autocast_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            )
            cache = self.__dict__.setdefault("_step_graphs", {})
            entry = cache.get(key)
            if entry is None:
                if len(cache) >= _REFINE_GRAPH_MAX:
                    return None
                # First use of this signature: the direct call produces this step's result (and
                # finishes any compile / plan setup for the shape); the graph is recorded after it.
                out = fn(*args)
                try:
                    ins = tuple(a.clone() for a in args)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        outs = fn(*ins)
                    cache[key] = (graph, ins, outs)
                except Exception:
                    cache[key] = False
                return out
            if entry is False:
                return None
            graph, ins, outs = entry
            for s, a in zip(ins, args):
                s.copy_(a)
            graph.replay()
            return outs

        def _turbo_joint(self, h_x, h_cond, h_cam, t_mod):
            """`joint` as recorded into the Turbo B=1 joint graph; inside a graph extra launches cost
            nothing, so the residual chain is used at one stream too (`_JOINT_GRAPH_CHAIN`)."""
            global _RES_CHAIN_MIN_STREAMS
            saved = _RES_CHAIN_MIN_STREAMS
            if _JOINT_GRAPH_CHAIN:
                _RES_CHAIN_MIN_STREAMS = 1
            try:
                return tuple(self.joint(h_x, h_cond, h_cam, t_mod))
            finally:
                _RES_CHAIN_MIN_STREAMS = saved

        def _embed_grid(self, z):
            """The part of `embed_tokens` that does not depend on the layout (octree layouts): point
            tokens in octree order and the cell / cube mixtures over the whole grid."""
            if _EMBED_CONSTS:
                pos = self._embed_consts()[1]
            else:
                pos = self.pos_embedder(self.pos_pe).type(self.dtype)
            h = self.input_layer(z).type(self.dtype)
            h = h + pos
            b, d = h.shape[0], h.shape[-1]
            h_oct = h[:, self.perm_to_octree]
            h2 = (
                self.bp_mixers["2"](h_oct.reshape(b, 16, 16, 16, 2, d))
                if self.multiscale_cascade
                else h_oct.reshape(b, 16, 16, 16, 2, d).mean(-2)
            )
            h4 = (
                self.bp_mixers["4"](cells_to_cubes(h2))
                if self.multiscale_cascade
                else cells_to_cubes(h2).mean(-2)
            )
            return h_oct, h2, h4

        def _turbo_pre(self, z, t):
            t_emb = _t_embed(self.t_embedder, t)
            t_mod = self.adaLN_modulation(t_emb).type(self.dtype)
            return (t_emb, t_mod) + self._embed_grid(z)

        def joint(self, h_x, h_cond, h_cam, t_mod, eager_uncompiled: bool = False):
            n, n_cam = h_x.shape[1], h_cam.shape[1]
            h = torch.cat([h_x, h_cond, h_cam], dim=1)
            pairs = list(zip(self.repo_layers, self.blocks))
            fused = self.__dict__.get("_fused_block")
            if (
                _LAST_BLOCK_KEPT_ROWS
                and fused is not None
                and not eager_uncompiled
                and t_mod is not None
                and len(pairs) > 0
                and 0 < n
                and 0 < n_cam
                and n + n_cam < h.shape[1]
            ):
                # Of the last block's output only the latent and camera rows are returned below; the
                # context rows are never read. So in that block only those rows are queries and only
                # they go through the post-attention stage. Its keys/values are still every token.
                chain = getattr(fused, "chain", None)
                if chain is not None:
                    with bf16_matmuls(self.bf16_blocks):
                        out = chain(pairs, h, t_mod, keep=(n, n_cam))
                    if out is not None:
                        return out[:, :n], out[:, n:]
                for repo, block in pairs[:-1]:
                    h = self._run(repo, block, h, t_mod)
                repo, block = pairs[-1]
                with bf16_matmuls(self.bf16_blocks):
                    out = fused(block, repo, h, t_mod, keep=(n, n_cam))
                if out is not None:
                    out = out.float()
                    return out[:, :n], out[:, n:]
                h = self._run(repo, block, h, t_mod)
            else:
                for repo, block in pairs:
                    h = self._run(repo, block, h, t_mod, eager_uncompiled=eager_uncompiled)
            h = h.float()
            return h[:, :n], h[:, -n_cam:]

        def joint_collapsed(self, h_x, ctx_row, h_cam, t_mod, mult: int):
            """`joint` for a stream whose context is `mult` identical copies of `ctx_row` [S, 1, C].

            Identical context rows get identical q/k/v and identical outputs in every block, and
            attention over N identical keys equals attention over one of them with its logit raised by
            log N. So the stream is run as [latent | camera | one context row] with that offset in
            the merge of the key sets. Returns None if the route does not apply (caller uses `joint`)."""
            fused = self.__dict__.get("_fused_block")
            fwd = getattr(fused, "collapsed", None)
            if fwd is None or t_mod is None or mult < 1:
                return None
            n, n_cam = h_x.shape[1], h_cam.shape[1]
            h = torch.cat([h_x, h_cam, ctx_row], dim=1)
            logn = math.log(mult)
            chain = getattr(fused, "chain", None)
            if chain is not None:
                with bf16_matmuls(self.bf16_blocks):
                    out = chain(list(zip(self.repo_layers, self.blocks)), h, t_mod, n_main=n + n_cam, logn=logn)
                if out is not None:
                    return out[:, :n], out[:, n : n + n_cam]
            with bf16_matmuls(self.bf16_blocks):
                for repo, block in zip(self.repo_layers, self.blocks):
                    h = fwd(block, repo, h, t_mod, n + n_cam, logn)
                    if h is None:
                        return None
            h = h.float()
            return h[:, :n], h[:, n : n + n_cam]

        def head(self, h_x, h_cam, t_emb, z_dtype, cam_dtype):
            h_x = F.layer_norm(h_x.type(z_dtype), h_x.shape[-1:])
            h_cam = F.layer_norm(h_cam.type(cam_dtype), h_cam.shape[-1:])
            shift, scale = (self.shift_table + t_emb.unsqueeze(1)).chunk(2, dim=1)
            return h_x * (1 + scale) + shift, h_cam * (1 + scale) + shift

        @torch.no_grad()
        def forward_cfg(
            self, z, cam, t, h_pos, h_neg, layout, cfg=3.0, eager_uncompiled: bool = False, neg_uniform: bool = False
        ):
            b = z.shape[0]
            graphs = _IDOL_GRAPHS and b <= _IDOL_GRAPHS_MAX_B and not eager_uncompiled and cfg != 0.0
            pre = None
            if graphs and _IDOL_PRE_GRAPH and not layout.is_dense:
                pre = self._graph_replay("idol_pre", self._turbo_pre, (z, t))
            if pre is not None:
                t_emb, t_mod = pre[0], pre[1]
                h_x = self.embed_tokens(z, layout, grid=pre[2:])
            else:
                t_emb = _t_embed(self.t_embedder, t)
                t_mod = self.adaLN_modulation(t_emb).type(self.dtype)
                h_x = self.embed_tokens(z, layout)
            refined = None
            if graphs and _IDOL_REFINE_GRAPH:
                refined = self._graph_replay("idol_refine", self.refine_latent_and_camera, (h_x, cam, t_mod))
            if refined is not None:
                h_x, h_cam = refined
            else:
                h_x, h_cam = self.refine_latent_and_camera(h_x, cam, t_mod, eager_uncompiled=eager_uncompiled)

            if cfg != 0.0:
                unc = None
                both = None
                if (
                    _PACKED_JOINT_MAX_B >= b
                    and _UNCOND_COLLAPSE
                    and neg_uniform
                    and not eager_uncompiled
                    and h_neg.shape[1] > 1
                ):
                    if graphs and _IDOL_JOINT_GRAPH:
                        both = self._graph_replay(
                            "idol_joint", self._joint_cfg_packed, (h_x, h_pos, h_neg, h_cam, t_mod)
                        )
                    if both is None:
                        both = self._joint_cfg_packed(h_x, h_pos, h_neg, h_cam, t_mod)
                if both is not None:
                    h_x, h_cam = both
                elif _UNCOND_COLLAPSE and neg_uniform and not eager_uncompiled and h_neg.shape[1] > 1:
                    # Caller has verified that every row of h_neg is the same vector.
                    unc = self.joint_collapsed(h_x, h_neg[:, :1].expand(b, -1, -1), h_cam, t_mod, h_neg.shape[1])
                if both is not None:
                    pass
                elif unc is not None:
                    hx_c, hc_c = self.joint(h_x, h_pos.expand(b, -1, -1), h_cam, t_mod)
                    h_x, h_cam = torch.cat([hx_c, unc[0]]), torch.cat([hc_c, unc[1]])
                else:
                    h_cond = torch.cat([h_pos.expand(b, -1, -1), h_neg.expand(b, -1, -1)])
                    h_x, h_cam = self.joint(
                        torch.cat([h_x, h_x]),
                        h_cond,
                        torch.cat([h_cam, h_cam]),
                        torch.cat([t_mod, t_mod]),
                        eager_uncompiled=eager_uncompiled,
                    )
                with bf16_matmuls(False):
                    h_tok, h_cam = self.head(h_x, h_cam, torch.cat([t_emb, t_emb]), z.dtype, cam.dtype)
                    v_tok = self.out_layer(h_tok)
                    v_cam = self.cam_out_layer(h_cam)
                v_cam = (1 + cfg) * v_cam[:b] - cfg * v_cam[b:]
                if layout.is_dense:
                    v = (1 + cfg) * v_tok[:b] - cfg * v_tok[b:]
                else:
                    two = Layout(
                        layout.idx4.repeat(2, 1),
                        layout.idx2.repeat(2, 1),
                        layout.idx1.repeat(2, 1),
                        layout.k4,
                        layout.k2,
                    )
                    with bf16_matmuls(False):
                        v_pts = self._expand(v_tok, h_tok, torch.cat([z, z]), torch.cat([t, t]), two)
                    v = v_pts.reshape(2 * b, N_SOBOL, -1)[:, self.inv_perm]
                    v = (1 + cfg) * v[:b] - cfg * v[b:]
                return v, v_cam

            # Unconditional / guidance-free single pass
            h_x, h_cam = self.joint(h_x, h_pos.expand(b, -1, -1), h_cam, t_mod, eager_uncompiled=eager_uncompiled)
            with bf16_matmuls(False):
                h_tok, h_cam = self.head(h_x, h_cam, t_emb, z.dtype, cam.dtype)
                v_tok = self.out_layer(h_tok)
                v_cam = self.cam_out_layer(h_cam)
            if layout.is_dense:
                return v_tok, v_cam
            with bf16_matmuls(False):
                v_pts = self._expand(v_tok, h_tok, z, t, layout)
            return v_pts.reshape(b, N_SOBOL, -1)[:, self.inv_perm], v_cam

        def _packed_block_kept(self, repo, block, h, mod, idx, keep, keep_sidx, b, n, l_c, l_u, logn):
            """`_packed_block` for the last block of `_joint_cfg_packed`: h [b*(l_c+l_u), C] packed per
            object as [latent | context | camera] (l_c rows) + [latent | camera | one context row]
            (l_u = n+2 rows). Returns the block output for the kept rows only, per object
            [latent, camera] of the conditional stream then [latent, camera] of the unconditional one
            (2n+2 rows). Same arithmetic per kept row as the full block."""
            from .ops import merge_pack, rope_norm

            T = h.shape[0]
            cache = self.__dict__.setdefault("_packed_param_cache", {})
            params = cache.get(id(block))
            if params is None:
                params = cache[id(block)] = _packed_block_params(repo, block)
            stages = self._packed_stages
            qkv, dp = stages[3](h, mod, idx, *params[0])
            q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, block.attn))
            v = qkv.view(T, 3, 16, 64)[:, 2]
            out = self._packed_kept_attention(q, k, v, b, n, l_c, l_u, logn)
            return stages[1](h[keep], out, mod, keep_sidx, *params[1])

        def _kept_meta(self, meta):
            """Kept-row indices / varlen tables for a collapsed packed joint (per object n_i): kept rows
            of object i = latent rows + camera row of its conditional stream, then latent + camera
            rows of its unconditional stream (2 n_i + 2 rows, in that order)."""
            km = meta.get("kept")
            if km is None:
                ns, n_ctx, dev = meta["ns"], meta["n_ctx"], meta["dev"]
                keep, cu_q, used, reps, pos, qpos = [], [0], [], [], 0, 0
                for n in ns:
                    l_c, l_u = n + n_ctx + 1, n + 2
                    keep += list(range(pos, pos + n)) + [pos + l_c - 1]
                    keep += list(range(pos + l_c, pos + l_c + n + 1))
                    cu_q += [cu_q[-1] + n + 1, cu_q[-1] + 2 * n + 2]
                    used += [l_c, n + 1]
                    # (kept-row offset of the unconditional part, its length, packed row of the rep key)
                    reps.append((qpos + n + 1, n + 1, pos + l_c + l_u - 1))
                    pos += l_c + l_u
                    qpos += 2 * n + 2
                keep_t = torch.tensor(keep, device=dev)
                km = meta["kept"] = {
                    "keep": keep_t,
                    "keep_sidx": meta["j_idx"][keep_t],
                    "cu_q": torch.tensor(cu_q, dtype=torch.int32, device=dev),
                    "used": torch.tensor(used, dtype=torch.int32, device=dev),
                    "max_q": max(ns) + 1,
                    "reps": reps,
                    "logn": math.log(n_ctx),
                }
            return km

        def _packed_kept_attention_var(self, q, k, v, meta):
            """Kept-row attention of a collapsed packed joint with per-object lengths: one FA4 varlen
            call (queries = kept rows, keys = each stream's rows without the repeated one), then the
            repeated-row merge per unconditional stream. Returns [sum(2 n_i + 2), H*D]."""
            from .ops import fa4, merge_pack

            km = self._kept_meta(meta)
            keep = km["keep"]
            qk = q.index_select(0, keep)
            Tq = qk.shape[0]
            out = torch.empty((Tq, 1024), device=q.device, dtype=q.dtype)
            _, lse = fa4.attn_varlen_qk(
                qk, k, v, km["cu_q"], meta["j_cu"], km["used"], km["max_q"], meta["j_max"], out.view(Tq, 16, 64)
            )
            for a, l, r in km["reps"]:
                e = a + l
                merge_pack.merge_rep_into(
                    out[a:e], out[a:e].view(1, l, 16, 64).permute(0, 2, 1, 3), lse[:, a:e], None, None,
                    qk[a:e], k[r], v[r], km["logn"],
                )
            return out

        def _packed_kept_attention(self, q, k, v, b, n, l_c, l_u, logn):
            """Attention of `_packed_block_kept`: queries = kept rows only (per object latent + camera of
            each stream), keys = every row. Returns [b * 2(n+1), H*D] in the kept-row order."""
            from .ops import merge_pack

            from .ops import fa4

            nk = n + 1
            out = torch.empty((b * 2 * nk, 1024), device=q.device, dtype=q.dtype)
            use_fa4 = _PK_FA4 and _PK_ATTN == "cudnn" and fa4.available()
            pm = lambda x, l: x.view(1, l, 16, 64).permute(0, 2, 1, 3)
            for i in range(b):
                a = i * (l_c + l_u)
                e = a + l_c
                o = i * 2 * nk
                # conditional stream: queries = latent rows + camera row (last), keys = all its rows
                qc = torch.cat([q[a : a + n], q[e - 1 : e]])
                if use_fa4:
                    sv = lambda x, l: x.view(1, l, 16, 64)
                    fa4.attn(sv(qc, nk), sv(k[a:e], l_c), sv(v[a:e], l_c), False, out=sv(out[o : o + nk], nk))
                    e2 = e + l_u
                    qu = q[e : e + nk]
                    o1, l1 = fa4.attn(sv(qu, nk), sv(k[e:e2], l_u)[:, :nk], sv(v[e:e2], l_u)[:, :nk], True)
                    merge_pack.merge_rep_into(
                        out[o + nk : o + 2 * nk], o1.permute(0, 2, 1, 3), l1.unsqueeze(-1), None, None,
                        qu, k[e2 - 1], v[e2 - 1], logn,
                    )
                    continue
                qp = pm(qc, nk)
                kp, vp = pm(k[a:e], l_c), pm(v[a:e], l_c)
                la = (l_c // _PK_TILE) * _PK_TILE
                if la == 0 or la == l_c:
                    o1, _ = _attn_lse(qp, kp, vp)
                    out[o : o + nk].view(1, nk, 16, 64).copy_(o1.permute(0, 2, 1, 3))
                else:
                    o1, l1 = _attn_lse(qp, kp[:, :, :la], vp[:, :, :la])
                    o2, l2 = _attn_lse(qp, kp[:, :, la:], vp[:, :, la:])
                    merge_pack.merge_into(out[o : o + nk], o1, l1, o2, l2)
                # unconditional stream: queries = latent + camera rows (its first n+1), keys = those
                # rows plus the repeated context row (handled inside the merge)
                e2 = e + l_u
                qu = q[e : e + nk]
                qp, kp, vp = pm(qu, nk), pm(k[e:e2], l_u), pm(v[e:e2], l_u)
                la = (nk // _PK_TILE) * _PK_TILE
                if la == 0 or la == nk:
                    o1, l1 = _attn_lse(qp, kp[:, :, :nk], vp[:, :, :nk])
                    o2 = l2 = None
                else:
                    o1, l1 = _attn_lse(qp, kp[:, :, :la], vp[:, :, :la])
                    o2, l2 = _attn_lse(qp, kp[:, :, la:nk], vp[:, :, la:nk])
                merge_pack.merge_rep_into(out[o + nk : o + 2 * nk], o1, l1, o2, l2, qu, k[e2 - 1], v[e2 - 1], logn)
            return out

        def _packed_chain(self, pairs, h, mod, idx, groups, kept=None):
            """All blocks in `pairs` on packed tokens h [T, C] with the residual / norm passes in the
            `ops.resnorm` row kernels (stream of each row from idx), as `_packed_block` applied block by
            block otherwise. `kept=(keep, keep_sidx, b, n, l_c, l_u, logn)` restricts the last block to
            the kept rows as `_packed_block_kept`. Returns the last block's output (FP32), or None
            when the route does not apply."""
            from .ops import qgemm, resnorm, rope_norm

            stages = getattr(self, "_packed_stages", None)
            if (
                not _PK_RES_CHAIN
                or stages is None
                or len(stages) < 6
                or len(pairs) == 0
                or not (_ROPE_KERNEL and _PK_TAIL_SPLIT and _PK_MERGE_KERNEL and _PK_ATTN == "cudnn")
                or torch.is_autocast_enabled()
                or mod.dtype != torch.float32
                or h.dim() != 2
                or not h.is_cuda
                or idx.dtype != torch.int64
            ):
                return None
            for repo, block in pairs:
                attn = block.attn
                if (
                    not block.modulation
                    or attn.num_heads != rope_norm.HEADS
                    or attn.head_dim != rope_norm.HEAD_DIM
                    or block.norm1.elementwise_affine
                    or block.norm2.elementwise_affine
                    or not repo.norm.elementwise_affine
                    or repo.norm.weight.dtype != torch.float32
                ):
                    return None
            cache = self.__dict__.setdefault("_packed_param_cache", {})
            ccache = self.__dict__.setdefault("_packed_chain_cache", {})
            plist, clist = [], []
            for repo, block in pairs:
                params = cache.get(id(block))
                if params is None:
                    params = cache[id(block)] = _packed_block_params(repo, block)
                plist.append(params)
                cp = ccache.get(id(block))
                if cp is None:
                    pre = params[0]
                    # stacked gate/content weight; final_w, qkv_w, qkv_b as in the pre stage
                    cp = ccache[id(block)] = (torch.cat([pre[2], pre[3]]).contiguous(), pre[4], pre[9], pre[10])
                clist.append(cp)
            key = ("st", id(pairs[0][1]), len(pairs))
            st = ccache.get(key)
            if st is None:
                st = ccache[key] = torch.stack([b.shift_table.detach().float() for _, b in pairs])
            ms = (mod.unsqueeze(0) + st).contiguous()  # [blocks, S, 6C]
            T = h.shape[0]
            x = h if h.dtype == torch.float32 else h.float()
            x = x.contiguous()
            repo, block = pairs[0]
            qkv, dp = stages[3](h, mod, idx, *plist[0][0])
            last = len(pairs) - 1
            own = False  # x is a buffer of this function (may be overwritten in place)
            for i, (repo, block) in enumerate(pairs):
                q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, block.attn))
                v = qkv.view(T, 3, 16, 64)[:, 2]
                post = plist[i][1]  # shift_table, out_w, out_b, w0, b0, w2, b2
                if i == last and kept is not None:
                    if len(kept) == 3:  # (keep, keep_sidx, meta): per-object lengths, varlen FA4
                        keep, keep_sidx, kmeta = kept
                        o = self._packed_kept_attention_var(q, k, v, kmeta)
                    else:
                        keep, keep_sidx, b, n, l_c, l_u, logn = kept
                        o = self._packed_kept_attention(q, k, v, b, n, l_c, l_u, logn)
                    x, ridx = x[keep], keep_sidx
                else:
                    o = _packed_attention_merged(q, k, v, groups)
                    ridx = idx
                h1 = F.linear(o, post[1], post[2])
                eps2 = block.norm2.eps
                n2 = resnorm.mid(x, h1, ms[i], eps2, idx=ridx)
                if n2.shape[0] <= _PK_MLP_EPILOGUE_MAX_ROWS:
                    h2 = _mlp_epilogue(n2, *post[3:])
                else:
                    h2 = stages[5](n2, *post[3:])
                if i == last:
                    return resnorm.final(x, h1, h2, ms[i], idx=ridx)
                repo_n, block_n = pairs[i + 1]
                fold = (
                    _repo_fold(repo_n)
                    if _REPO_FOLD and len(stages) > 6 and x.shape[0] >= _REPO_FOLD_MIN_ROWS
                    else None
                )
                if fold is not None:
                    x, n1, st_ = resnorm.boundary_stats(
                        x, h1, h2, ms[i], ms[i + 1], block_n.norm1.eps, repo_n.norm.eps,
                        out=x if own else None, idx=idx,
                    )
                    own = True
                    if _QUACK_QKV and len(stages) > 7 and qgemm.available():
                        dp = stages[7](x, st_, *fold, clist[i + 1][1])
                        qkv = qgemm.linear(n1, clist[i + 1][2], clist[i + 1][3])
                    else:
                        qkv, dp = stages[6](n1, x, st_, *fold, *clist[i + 1][1:])
                    continue
                x, n1, rn = resnorm.boundary(
                    x, h1, h2, ms[i], ms[i + 1], repo_n.norm.weight, repo_n.norm.bias,
                    block_n.norm1.eps, repo_n.norm.eps, out=x if own else None, idx=idx,
                )
                own = True
                qkv, dp = stages[4](n1, rn, *clist[i + 1])

        def _joint_cfg_packed(self, h_x, h_pos, h_neg, h_cam, t_mod):
            """Both CFG streams of a fixed-layout batch through the joint as one packed pass (the
            pooled path's blocks): per object the conditional stream [latent | context | camera] and
            the unconditional stream as [latent | camera | one context row]. Same per-token math as
            `joint` + `joint_collapsed`, with one set of GEMM / elementwise launches per block instead
            of two. Returns (h_x [2b, n, C], h_cam [2b, 1, C]) in [conditional..., unconditional...]
            order, or None when the route does not apply. Caller has verified h_neg rows identical."""
            stages = getattr(self, "_packed_stages", None)
            b, n, _ = h_x.shape
            n_ctx = h_pos.shape[1]
            if not (
                _PK_UNCOND_COLLAPSE
                and stages is not None
                and len(stages) > 3
                and _ROPE_KERNEL
                and _PK_TAIL_SPLIT
                and _PK_MERGE_KERNEL
                and _PK_ATTN == "cudnn"
                and h_neg.shape[1] == n_ctx
                and h_cam.shape[1] == 1
                and all(blk.attn.num_heads == 16 and blk.attn.head_dim == 64 for blk in self.blocks)
            ):
                return None
            dev = h_x.device
            shims = self.__dict__.setdefault("_packed_joint_shims", {})
            shim = shims.get((b, n))
            if shim is None:
                shim = shims[(b, n)] = types.SimpleNamespace(n_tokens_per_item=[n] * b)
            meta = self._packed_meta(shim, n_ctx, dev, True)
            h_pos, h_neg = h_pos.expand(b, -1, -1), h_neg.expand(b, -1, -1)
            pieces = []
            for i in range(b):
                pieces += [h_x[i], h_pos[i], h_cam[i], h_x[i], h_cam[i], h_neg[i][:1]]
            h = torch.cat(pieces)
            t_mod2 = t_mod.repeat_interleave(2, dim=0)
            l_c, l_u = n + n_ctx + 1, n + 2
            pairs = list(zip(self.repo_layers, self.blocks))
            if _PACKED_JOINT_KEPT_ROWS and len(pairs) > 0:
                # Of the last block's output only latent and camera rows are returned below, so in that
                # block only those rows are queries and only they go through the post stage (every
                # operation there is row-wise). Its keys / values are still every row.
                keep = meta.get("keep_idx")
                if keep is None:
                    ar = torch.arange(l_c + l_u, device=dev)
                    one = torch.cat([ar[:n], ar[l_c - 1 : l_c], ar[l_c : l_c + n + 1]])
                    keep = (one.unsqueeze(0) + torch.arange(b, device=dev).unsqueeze(1) * (l_c + l_u)).reshape(-1)
                    meta["keep_idx"], meta["keep_sidx"] = keep, meta["j_idx"][keep]
                kept = (keep, meta["keep_sidx"], b, n, l_c, l_u, math.log(n_ctx))
                if _B1_KEPT_VARLEN and _PK_FA4:
                    from .ops import fa4

                    if fa4.available():
                        km = self._kept_meta(meta)
                        kept = (km["keep"], km["keep_sidx"], meta)
                hk = self._packed_chain(pairs, h, t_mod2, meta["j_idx"], meta["j_groups"], kept=kept)
                if hk is None:
                    for repo, block in pairs[:-1]:
                        h = self._packed_block(
                            repo, block, h, t_mod2, meta["j_idx"], meta["j_cu"], meta["j_max"], meta["j_groups"]
                        )
                    repo, block = pairs[-1]
                    hk = self._packed_block_kept(
                        repo, block, h, t_mod2, meta["j_idx"], keep, meta["keep_sidx"], b, n, l_c, l_u, math.log(n_ctx)
                    )
                hk = hk.float().view(b, 2 * n + 2, hk.shape[-1])
                return (
                    torch.cat([hk[:, :n], hk[:, n + 1 : 2 * n + 1]]),
                    torch.cat([hk[:, n : n + 1], hk[:, 2 * n + 1 :]]),
                )
            for repo, block in pairs:
                h = self._packed_block(
                    repo, block, h, t_mod2, meta["j_idx"], meta["j_cu"], meta["j_max"], meta["j_groups"]
                )
            h = h.float()
            hs = h.view(b, l_c + l_u, h.shape[-1])
            p, q = hs[:, :l_c], hs[:, l_c:]
            return torch.cat([p[:, :n], q[:, :n]]), torch.cat([p[:, l_c - 1 :], q[:, n : n + 1]])

        # ---- packed 1D variable-length CFG path (pooled layouts) -----------------------------

        def _packed_meta(self, layout, n_ctx: int, dev, collapse: bool = False):
            meta = getattr(layout, "_packed_meta", None)
            if (
                meta is not None
                and meta["n_ctx"] == n_ctx
                and meta["dev"] == dev
                and meta["collapse"] == collapse
            ):
                return meta
            ns = [int(n) for n in layout.n_tokens_per_item]
            b = len(ns)
            lat_len = torch.tensor(ns, device=dev)
            if collapse:
                # per object: conditional stream [latent | context | camera], then the unconditional
                # stream as [latent | camera | one context row]
                j_lens = [l for n in ns for l in (n + n_ctx + 1, n + 2)]
            else:
                j_lens = [n + n_ctx + 1 for n in ns for _ in (0, 1)]
            j_len = torch.tensor(j_lens, device=dev)
            meta = {
                "n_ctx": n_ctx,
                "dev": dev,
                "collapse": collapse,
                "ns": ns,
                "lat_cu": F.pad(lat_len.cumsum(0), (1, 0)).to(torch.int32),
                "lat_idx": torch.repeat_interleave(torch.arange(b, device=dev), lat_len),
                "lat_max": max(ns),
                "j_lens": j_lens,
                "j_cu": F.pad(j_len.cumsum(0), (1, 0)).to(torch.int32),
                "j_idx": torch.repeat_interleave(torch.arange(2 * b, device=dev), j_len),
                "j_max": max(j_lens),
            }
            # groups of adjacent equal-length streams: (token offset, n_streams, length)
            lat_groups, j_groups, o_lat, o_j = [], [], 0, 0
            for n in ns:
                lat_groups.append((o_lat, 1, n))
                o_lat += n
                if collapse:
                    j_groups.append((o_j, 1, n + n_ctx + 1))
                    o_j += n + n_ctx + 1
                    j_groups.append((o_j, 1, n + 2, math.log(n_ctx)))
                    o_j += n + 2
                else:
                    j_groups.append((o_j, 2, n + n_ctx + 1))
                    o_j += 2 * (n + n_ctx + 1)
            meta["lat_groups"], meta["j_groups"] = lat_groups, j_groups
            layout._packed_meta = meta
            return meta

        def _packed_block(self, repo, block, h, mod, idx, cu, max_len, groups):
            """One modulated block on packed tokens h [T, C]; mod [S, 6C]; idx [T] stream of each token.

            Same per-token math as `UnifiedTransformerBlock.forward`; attention is confined to each
            stream (`cu` / `groups`, see `_packed_attention`), so no padding tokens exist anywhere.
            """
            from idol.models.layers import apply_rotary_emb

            T, C = h.shape
            stages = getattr(self, "_packed_stages", None)
            if stages is not None:
                cache = self.__dict__.setdefault("_packed_param_cache", {})
                params = cache.get(id(block))
                if params is None:
                    params = cache[id(block)] = _packed_block_params(repo, block)
                pre, post, post_split = stages[:3]
                attn = block.attn
                if _ROPE_KERNEL and len(stages) > 3 and attn.num_heads == 16 and attn.head_dim == 64:
                    from .ops import rope_norm

                    qkv, dp = stages[3](h, mod, idx, *params[0])
                    q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, attn))
                    v = qkv.view(T, 3, 16, 64)[:, 2]  # strided view, as on the fixed-layout path
                    if _PK_ATTN == "fa2":
                        v = v.contiguous()
                else:
                    q, k, v = pre(h, mod, idx, *params[0])
                if _PK_TAIL_SPLIT and _PK_MERGE_KERNEL and _PK_ATTN == "cudnn":
                    o = _packed_attention_merged(q, k, v, groups)
                    return post(h, o, mod, idx, *params[1])
                if _PK_TAIL_SPLIT and _PK_ATTN != "fa2":
                    om, lm, ot, lt = _packed_attention_split(q, k, v, groups)
                    return post_split(h, om, lm, ot, lt, mod, idx, *params[1])
                o = _packed_attention(q, k, v, cu, max_len, groups)
                return post(h, o, mod, idx, *params[1])
            rot = type(repo).forward(repo, h.unsqueeze(0))[0]
            with bf16_matmuls(self.bf16_blocks):
                m = mod + block.shift_table.type(mod.dtype)
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = m.chunk(6, dim=1)
                a = block.norm1(h)
                a = a * (1 + scale_msa).index_select(0, idx) + shift_msa.index_select(0, idx)
                attn = block.attn
                q, k, v = attn.qkv(a).reshape(T, 3, attn.num_heads, attn.head_dim).unbind(1)
                q = attn.q_norm(apply_rotary_emb(q, rot))
                k = attn.k_norm(apply_rotary_emb(k, rot))
                o = _packed_attention(q, k, v, cu, max_len, groups)
                h = h + attn.out(o.reshape(T, C)) * gate_msa.index_select(0, idx)
                a = block.norm2(h)
                a = a * (1 + scale_mlp).index_select(0, idx) + shift_mlp.index_select(0, idx)
                return h + block.mlp(a) * gate_mlp.index_select(0, idx)

        @torch.no_grad()
        def _forward_cfg_packed(self, z, cam, t, h_pos, h_neg, layout, cfg=3.0, neg_uniform: bool = False):
            """CFG forward for a `PooledOctreeLayout`: all 2B streams in one packed no-pad pass.

            `neg_uniform`: the caller has verified that every row of h_neg is the same vector; the
            unconditional streams are then packed with one context row (see `_PK_UNCOND_COLLAPSE`)."""
            b = z.shape[0]
            dev = z.device
            items = layout.per_item_layouts
            stages = getattr(self, "_packed_stages", None)
            collapse = bool(
                _PK_UNCOND_COLLAPSE
                and neg_uniform
                and h_neg.shape[1] > 1
                and h_neg.shape[1] == h_pos.shape[1]
                and stages is not None
                and len(stages) > 3
                and _ROPE_KERNEL
                and _PK_TAIL_SPLIT
                and _PK_MERGE_KERNEL
                and _PK_ATTN == "cudnn"
                and all(blk.attn.num_heads == 16 and blk.attn.head_dim == 64 for blk in self.blocks)
            )
            meta = self._packed_meta(layout, h_pos.shape[1], dev, collapse)
            ns = meta["ns"]
            t_emb = _t_embed(self.t_embedder, t)
            t_mod = self.adaLN_modulation(t_emb).type(self.dtype)

            h_lat = torch.cat([self.embed_tokens(z[i : i + 1], items[i])[0] for i in range(b)])
            nr_pairs = list(zip(self.noise_repo_layers, self.noise_refiner))
            out = self._packed_chain(nr_pairs, h_lat, t_mod, meta["lat_idx"], meta["lat_groups"])
            if out is not None:
                h_lat = out
            else:
                for repo, block in nr_pairs:
                    h_lat = self._packed_block(
                        repo, block, h_lat, t_mod, meta["lat_idx"], meta["lat_cu"], meta["lat_max"],
                        meta["lat_groups"],
                    )
            h_lat = h_lat.float()
            h_cam = self.cam_refiner(cam).type(self.dtype)

            pieces, off = [], 0
            for i in range(b):
                hx = h_lat[off : off + ns[i]]
                off += ns[i]
                if collapse:
                    assert h_cam[i].shape[0] == 1
                    pieces += [hx, h_pos[i], h_cam[i], hx, h_cam[i], h_neg[i][:1]]
                else:
                    pieces += [hx, h_pos[i], h_cam[i], hx, h_neg[i], h_cam[i]]
            h = torch.cat(pieces)
            t_mod2 = t_mod.repeat_interleave(2, dim=0)
            j_pairs = list(zip(self.repo_layers, self.blocks))
            kept_rows = False
            if _POOLED_KEPT_ROWS and collapse and len(j_pairs) > 0:
                from .ops import fa4

                if _PK_FA4 and fa4.available():
                    km = self._kept_meta(meta)
                    out = self._packed_chain(
                        j_pairs, h, t_mod2, meta["j_idx"], meta["j_groups"], kept=(km["keep"], km["keep_sidx"], meta)
                    )
                    kept_rows = out is not None
            if not kept_rows:
                out = self._packed_chain(j_pairs, h, t_mod2, meta["j_idx"], meta["j_groups"])
            if kept_rows:
                h = out
            elif out is not None:
                h = out
            else:
                for repo, block in j_pairs:
                    h = self._packed_block(
                        repo, block, h, t_mod2, meta["j_idx"], meta["j_cu"], meta["j_max"], meta["j_groups"]
                    )
            h = h.float()

            def post(h, z, t, t_emb):
                return self._packed_post(h, z, t, t_emb, cam.dtype, items, meta, kept_rows, collapse, cfg)

            if _POOLED_POST_GRAPH and not _POOLED_STEP_GRAPH:
                res = self._layout_graph("pooled_post", layout, post, (h, z, t, t_emb), (kept_rows, collapse, float(cfg)))
                if res is not None:
                    return res[0].clone(), res[1].clone()
            return post(h, z, t, t_emb)

        def forward_cfg_packed(self, z, cam, t, h_pos, h_neg, layout, cfg=3.0, neg_uniform: bool = False):
            if _POOLED_STEP_GRAPH:
                def step(z, cam, t):
                    return self._forward_cfg_packed(z, cam, t, h_pos, h_neg, layout, cfg, neg_uniform)

                # h_pos / h_neg (the condition, fixed for a batch) are read in place: their ids are in
                # the key and the entry keeps them alive.
                extra = (id(h_pos), id(h_neg), tuple(h_pos.shape), tuple(h_neg.shape), float(cfg), bool(neg_uniform))
                res = self._layout_graph("pooled_step", layout, step, (z, cam, t), extra, keep=(h_pos, h_neg))
                if res is not None:
                    return res[0].clone(), res[1].clone()
            return self._forward_cfg_packed(z, cam, t, h_pos, h_neg, layout, cfg, neg_uniform)

        def _layout_graph(self, name, layout, fn, args, extra, keep=None):
            """`fn(*args)` replayed as a CUDA graph recorded once per layout object (whose index
            tensors the graph reads in place; the entry keeps the layout alive so its id cannot be
            reused) and input signature. Inputs are copied into the graph's buffers before each replay;
            the outputs are the graph's buffers (the caller clones them). Entries of other layouts are
            dropped when a new layout is seen. Recording costs ~50 ms, so it happens on the
            `_LAYOUT_GRAPH_AFTER`-th call of a signature (a layout used for only a few steps is never
            recorded); earlier calls return None (the caller runs `fn` directly). On the recording call
            the direct result is returned and the graph is recorded after it."""
            if not all(torch.is_tensor(a) and a.is_cuda for a in args):
                return None
            cache = self.__dict__.setdefault("_layout_graphs", {})
            key = (
                name, id(layout), tuple((tuple(a.shape), a.dtype, a.device) for a in args), extra,
                self.bf16_blocks, torch.is_autocast_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
            )
            entry = cache.get(key)
            if entry is None or entry[1] is None:
                if entry is None:
                    for k in [k for k, e in cache.items() if e[0] is not layout]:
                        del cache[k]
                    if len(cache) >= _LAYOUT_GRAPH_MAX:
                        return None
                calls = 1 if entry is None else entry[2] + 1
                if calls < _LAYOUT_GRAPH_AFTER:
                    cache[key] = (layout, None, calls, None, keep)
                    return None
                out = fn(*args)
                try:
                    ins = tuple(a.clone() for a in args)
                    # One memory pool reused across layouts (saves re-allocating it for every new
                    # layout); shared only while no other recorded graph is alive, so graphs never
                    # overwrite each other's live buffers.
                    pool = self.__dict__.get("_layout_graph_pool")
                    if pool is None or any(e[1] for e in cache.values()):
                        pool = torch.cuda.graph_pool_handle()
                        self.__dict__["_layout_graph_pool"] = pool
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        outs = fn(*ins)
                    cache[key] = (layout, graph, ins, outs, keep)
                except Exception:
                    cache[key] = (layout, False, None, None, keep)
                return out
            _, graph, ins, outs, _ = entry
            if graph is False:
                return None
            for s, a in zip(ins, args):
                s.copy_(a)
            graph.replay()
            return outs

        def _packed_post(self, h, z, t, t_emb, cam_dtype, items, meta, kept_rows, collapse, cfg):
            """Per-object head, expansion and CFG combination after the packed joint."""
            b = z.shape[0]
            ns = meta["ns"]
            vs, vcs, off = [], [], 0
            for i in range(b):
                n, lay = ns[i], items[i]
                if kept_rows:
                    # kept rows of object i: [latent, camera] of each stream
                    hk = h[off : off + 2 * n + 2]
                    off += 2 * n + 2
                    h_x = torch.stack([hk[:n], hk[n + 1 : 2 * n + 1]])
                    h_c = torch.stack([hk[n : n + 1], hk[2 * n + 1 :]])
                else:
                    l_i, l_u = meta["j_lens"][2 * i], meta["j_lens"][2 * i + 1]
                    p, q = h[off : off + l_i], h[off + l_i : off + l_i + l_u]
                    off += l_i + l_u
                    h_x = torch.stack([p[:n], q[:n]])
                    # camera row: last row of the conditional stream; row n of a collapsed unconditional one
                    h_c = torch.stack([p[-1:], q[n : n + 1] if collapse else q[-1:]])
                z_i, t_i = z[i : i + 1], t[i : i + 1]
                te = t_emb[i : i + 1]
                with bf16_matmuls(False):
                    h_tok, h_c = self.head(h_x, h_c, torch.cat([te, te]), z.dtype, cam_dtype)
                    v_tok = self.out_layer(h_tok)
                    v_cam = self.cam_out_layer(h_c)
                v_cam = (1 + cfg) * v_cam[:1] - cfg * v_cam[1:]
                if lay.is_dense:
                    v = (1 + cfg) * v_tok[:1] - cfg * v_tok[1:]
                else:
                    two = Layout(lay.idx4.repeat(2, 1), lay.idx2.repeat(2, 1), lay.idx1.repeat(2, 1), lay.k4, lay.k2)
                    with bf16_matmuls(False):
                        v_pts = self._expand(v_tok, h_tok, torch.cat([z_i, z_i]), torch.cat([t_i, t_i]), two)
                    v = v_pts.reshape(2, N_SOBOL, -1)[:, self.inv_perm]
                    v = (1 + cfg) * v[:1] - cfg * v[1:]
                vs.append(v)
                vcs.append(v_cam)
            return torch.cat(vs, dim=0), torch.cat(vcs, dim=0)

        @torch.no_grad()
        def forward_turbo(self, z, cam, t, h_cond, layout, phase_set: bool = False):
            b = z.shape[0]
            if not phase_set:
                self.phase_state.set_from_t01(t.float() / 1000.0)
            graphs = _REFINE_GRAPH and b <= _REFINE_GRAPH_MAX_B
            pre = None
            if graphs and _PRE_GRAPH and not layout.is_dense:
                pre = self._graph_replay("pre", self._turbo_pre, (z, t))
            if pre is not None:
                t_emb, t_mod = pre[0], pre[1]
                h_x = self.embed_tokens(z, layout, grid=pre[2:])
            else:
                t_emb = _t_embed(self.t_embedder, t)
                t_mod = self.adaLN_modulation(t_emb).type(self.dtype)
                h_x = self.embed_tokens(z, layout)
            refined = None
            if graphs:
                refined = self._graph_replay("refine", self.refine_latent_and_camera, (h_x, cam, t_mod))
            h_x, h_cam = refined if refined is not None else self.refine_latent_and_camera(h_x, cam, t_mod)
            joined = None
            if graphs and _JOINT_GRAPH:
                joined = self._graph_replay("joint", self._turbo_joint, (h_x, h_cond.expand(b, -1, -1), h_cam, t_mod))
            h_x, h_cam = joined if joined is not None else self.joint(h_x, h_cond.expand(b, -1, -1), h_cam, t_mod)
            with bf16_matmuls(False):
                h_tok, h_cam = self.head(h_x, h_cam, t_emb, z.dtype, cam.dtype)
                v_tok = self.out_layer(h_tok)
                v_cam = self.cam_out_layer(h_cam)
            if layout.is_dense:
                return v_tok, v_cam
            with bf16_matmuls(False):
                v_pts = self._expand(v_tok, h_tok, z, t, layout)
            return v_pts.reshape(b, N_SOBOL, -1)[:, self.inv_perm], v_cam

        def _expand(self, v_tok, h_tok, z, t, layout):
            b, d = h_tok.shape[0], h_tok.shape[-1]
            n4, n2 = layout.n4, layout.n2
            dev = z.device
            z_oct = z[:, self.perm_to_octree].reshape(b, N_CELL, 2, -1)
            c = z_oct.shape[-1]
            v_pts = z.new_zeros(b, N_CELL, 2, c)
            gain = wiener_hf_gain(t.float() / 1000.0, self.hf_rho).to(dev) if self.use_hf_skip else None

            def scatter(cells, v_cell):
                idx = cells.unsqueeze(-1).unsqueeze(-1)
                v_pts.scatter_(1, idx.expand(-1, -1, 2, c), v_cell)

            def per_row(g, n):
                return g.reshape(b, 1).expand(b, n).reshape(b * n, 1, 1)

            if layout.k2:
                v1 = v_tok[:, n4 + n2 :].reshape(b, layout.k2, 2, c)
                scatter(layout.idx1, v1)

            if n2:
                z_cell = _take(z_oct, layout.idx2)
                m = b * n2
                v, _ = _chunked(
                    self.bp_refiners["2"],
                    MAX_REFINE_ROWS,
                    v_tok[:, n4 : n4 + n2].reshape(m, c),
                    h_tok[:, n4 : n4 + n2].reshape(m, d),
                    cell_child_offsets(dev),
                    z_cell.reshape(m, 2, c),
                )
                zs = z_cell.reshape(m, 2, c)
                if gain is not None:
                    v = v + per_row(gain, n2) * (zs - zs.mean(1, keepdim=True))
                scatter(layout.idx2, v.reshape(b, n2, 2, c))

            if n4:
                cells = self.cube_to_cells[layout.idx4]
                z_cell = _take(z_oct, cells.flatten(1)).reshape(b, n4, 8, 2, c)
                par_v, par_h = v_tok[:, :n4], h_tok[:, :n4]
                m = b * n4
                cell_v, cell_h = _chunked(
                    self.bp_refiners["4"],
                    MAX_REFINE_ROWS,
                    par_v.reshape(m, c),
                    par_h.reshape(m, d),
                    cube_child_offsets(dev),
                    z_cell.mean(-2).reshape(m, 8, c),
                )
                m8 = m * 8
                cond8 = par_h.unsqueeze(2).expand(-1, -1, 8, -1).reshape(m8, d)
                zs = z_cell.reshape(m8, 2, c)
                v, _ = _chunked(
                    self.bp_refiners["2"],
                    MAX_REFINE_ROWS,
                    cell_v.reshape(m8, c),
                    cond8,
                    cell_child_offsets(dev),
                    zs,
                    carry=cell_h.reshape(m8, -1),
                )
                if gain is not None:
                    cube_mean = z_cell.reshape(b, n4, 16, c).mean(2)
                    cube_mean = cube_mean.unsqueeze(2).expand(b, n4, 8, c).reshape(m8, 1, c)
                    v = v + per_row(gain, n4 * 8) * (zs - cube_mean)
                scatter(cells.reshape(b, n4 * 8), v.reshape(b, n4 * 8, 2, c))

            return v_pts

    return Budget3DModel


def inject_turbo_lora(model, lora_path: str):
    state = PhaseState(allow_uniform_fastpath=True)
    for blocks in (model.noise_refiner, model.context_refiner, model.blocks):
        for blk in blocks:
            blk.attn.qkv = PhaseLoRALinear(blk.attn.qkv, LORA_RANK, LORA_ALPHA, state)
            blk.attn.out = PhaseLoRALinear(blk.attn.out, LORA_RANK, LORA_ALPHA, state)
            blk.mlp.mlp[0] = PhaseLoRALinear(blk.mlp.mlp[0], LORA_RANK, LORA_ALPHA, state)
            blk.mlp.mlp[2] = PhaseLoRALinear(blk.mlp.mlp[2], LORA_RANK, LORA_ALPHA, state)
    sd = load_file(lora_path)
    expected = {f"{prefix}.{key}" for prefix, layer in model.named_modules()
                if isinstance(layer, PhaseLoRALinear) for key, _ in layer.named_parameters(recurse=False)}
    if expected != sd.keys():
        raise ValueError(f"Incompatible Turbo LoRA; missing: {sorted(expected - sd.keys())[:5]}, "
                         f"unexpected: {sorted(sd.keys() - expected)[:5]}")
    model.load_state_dict(sd, strict=False)  # the adapter only provides the two phase projections
    model.phase_state = state
    return model


def _load_release_weights(model, sd):
    # The two releases omit only the fixed Sobol positions supplied by Idol.
    # Check before copying: a Turbo LoRA alone is a valid subset of the Turbo keys.
    expected = model.state_dict().keys()
    missing = expected - sd.keys() - {"pos_pe"}
    unexpected = sd.keys() - expected
    if missing or unexpected:
        raise ValueError(f"Expected a complete Budget3D checkpoint (check --ckpt, --turbo and --lora); "
                         f"missing {len(missing)} keys: {sorted(missing)[:5]}, "
                         f"unexpected {len(unexpected)} keys: {sorted(unexpected)[:5]}")
    model.load_state_dict({"pos_pe": model.pos_pe, **sd}, strict=True)


def load_budget3d_model(
    ckpt_path: str,
    weights_dir: str,
    idol_root: str,
    *,
    turbo: bool = False,
    lora_path: str | None = None,
    device: str = "cuda",
):
    ModelCls = _build_budget3d_class(idol_root)
    with open(os.path.join(weights_dir, "config.json")) as f:
        cfg = json.load(f)
    args = {**ADAPTER_DEFAULTS, **cfg["denoiser"]["args"]}
    model = ModelCls(**args)
    model.load_state_dict(load_file(os.path.join(weights_dir, "denoiser.safetensors")), strict=False)
    model = model.to(device).bind_geometry()
    if turbo:
        if not lora_path:
            raise ValueError("Turbo requires an Idol-Turbo LoRA file")
        inject_turbo_lora(model, lora_path)
    _load_release_weights(model, load_file(ckpt_path))
    model = model.bind_geometry().eval().requires_grad_(False)
    if turbo:
        # Every weight source is loaded at this point, so the two-phase merge is exact.
        merge_turbo_lora(model)
    return model


# ---- exact log-sum-exp tail split around cuDNN's 128-key-tile fast path ------------------------
#
# cuDNN's SDPA kernel is ~12-14% faster when the KEY length is a multiple of 128 (query length
# does not matter). Softmax attention over keys [main | tail] is exactly
#     out = w * out_main + (1 - w) * out_tail,   w = sigmoid(lse_main - lse_tail),
# where out_x / lse_x are the attention output and per-query log-sum-exp over key set x. Both
# parts go through cuDNN (which returns the log-sum-exp for free); the merge is FP32 pointwise.
_TAIL_SPLIT = True
_TAIL_TILE = 128
_TAIL_MIN_STREAMS = 1  # raise to skip the split for small batches; at one stream (Turbo B=1) it still measured ~3-5% faster
_TAIL_STAGES = None


def _tail_split_stages(idol_layers):
    """Two compiled halves of a modulated `UnifiedTransformerBlock.forward`, split at attention.

    The two cuDNN calls run between them, outside any compiled graph, on strided views of the q/k/v
    the first half materialises once. (Inside a single Inductor graph each cuDNN call gets its own
    copy of q and the key slices go through an FP32 intermediate; a graph break inside the nested
    attention call instead splits the block into five graphs with unfused casts.)
    """
    global _TAIL_STAGES
    if _TAIL_STAGES is not None:
        return _TAIL_STAGES
    apply_rotary_emb = idol_layers.apply_rotary_emb

    def pre(self, x, mod, rotary_emb):
        c = x.shape[-1]
        m = mod + self.shift_table.type(mod.dtype)
        shift_msa, scale_msa = m[:, :c], m[:, c : 2 * c]
        h = self.norm1(x)
        h = h * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn = self.attn
        b, l, _ = h.shape
        q, k, v = attn.qkv(h).reshape(b, l, 3, attn.num_heads, attn.head_dim).unbind(2)
        q = attn.q_norm(apply_rotary_emb(q, rotary_emb))
        k = attn.k_norm(apply_rotary_emb(k, rotary_emb))
        return q, k, v

    def post(self, x, mod, om, lm, ot, lt):
        b, l, c = x.shape
        # Exact merge of the two key sets, in [N, L, H, D] index order (the memory order of the
        # cuDNN outputs), written once in the layout attn.out consumes.
        omf, otf = om.permute(0, 2, 1, 3).float(), ot.permute(0, 2, 1, 3).float()
        w = torch.sigmoid(lm - lt).permute(0, 2, 1, 3)
        a = (otf + w * (omf - otf)).to(om.dtype)
        h = self.attn.out(a.reshape(b, l, c))
        m = mod + self.shift_table.type(mod.dtype)
        gate_msa, shift_mlp = m[:, 2 * c : 3 * c], m[:, 3 * c : 4 * c]
        scale_mlp, gate_mlp = m[:, 4 * c : 5 * c], m[:, 5 * c :]
        x = x + h * gate_msa.unsqueeze(1)
        h = self.norm2(x)
        h = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        h = self.mlp(h)
        return x + h * gate_mlp.unsqueeze(1)

    def repo_forward(repo, x):
        # `RePo3DRotaryEmbedding.forward` (real-valued branch) with gate_map and content_map applied as
        # one GEMM on their stacked weights: each output column is the same dot product as before.
        h = repo.norm(x.float())
        r = repo.gate_map.weight.shape[0]
        gc = F.linear(h, torch.cat([repo.gate_map.weight, repo.content_map.weight]))
        out = repo.final_map(repo.act(gc[..., :r]) * gc[..., r:])
        b, l, _ = out.shape
        dp = out.reshape(b, l, repo.num_heads, 3)
        ang = torch.cat(
            [
                _clamp_mul(dp[..., 0].unsqueeze(-1), repo.freqs_0) * torch.pi,
                _clamp_mul(dp[..., 1].unsqueeze(-1), repo.freqs_1) * torch.pi,
                _clamp_mul(dp[..., 2].unsqueeze(-1), repo.freqs_2) * torch.pi,
            ],
            dim=-1,
        )
        return torch.stack([ang.cos(), ang.sin()], dim=-1)

    def pre_fused(self, repo, x, mod):
        # RePo3D traced into the same graph as the rest of the pre-attention work, so (cos, sin) need
        # not round-trip through memory between two graphs. It keeps its own precision: outside this
        # function it runs with autocast off, so autocast is switched off around it here too.
        with torch.autocast("cuda", enabled=False):
            rot = repo_forward(repo, x)
        return pre(self, x, mod, rot)

    def pre_qkv(self, repo, x, mod):
        # The pre-attention work up to the two GEMM outputs the rotation kernel consumes: delta_pos
        # from RePo3D (FP32, autocast off as in `pre_fused`) and qkv (BF16 under autocast). The
        # angles, cos/sin, rotation and q/k RMSNorm follow in `ops.rope_norm`.
        with torch.autocast("cuda", enabled=False):
            h = repo.norm(x.float())
            r = repo.gate_map.weight.shape[0]
            gc = F.linear(h, torch.cat([repo.gate_map.weight, repo.content_map.weight]))
            dp = repo.final_map(repo.act(gc[..., :r]) * gc[..., r:])
        c = x.shape[-1]
        m = mod + self.shift_table.type(mod.dtype)
        shift_msa, scale_msa = m[:, :c], m[:, c : 2 * c]
        h = self.norm1(x)
        h = h * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        return self.attn.qkv(h), dp

    def post_kept(self, x, mod, om, lm, ot, lt, n):
        # `post` for a block whose output is only read on its first `n` rows and its last rows (the
        # attention outputs passed in cover exactly those query rows, in that order). Every operation
        # of `post` is row-wise, so the kept rows get the same arithmetic as in the full-row stage.
        l, nk = x.shape[1], om.shape[2]
        xs = torch.cat([x[:, :n], x[:, l - (nk - n) :]], dim=1)
        return post(self, xs, mod, om, lm, ot, lt)

    def post3(self, x, mod, om, lm, ot, lt, oc, lc, logn):
        # `post` with an exact merge of THREE key sets; the third set's log-sum-exp is raised by
        # `logn` (= log N when that set stands for N identical copies of its keys).
        b, l, c = x.shape
        omf, otf, ocf = om.permute(0, 2, 1, 3).float(), ot.permute(0, 2, 1, 3).float(), oc.permute(0, 2, 1, 3).float()
        w = torch.softmax(torch.stack([lm, lt, lc + logn], dim=0), dim=0).permute(0, 1, 3, 2, 4)
        a = (w[0] * omf + w[1] * otf + w[2] * ocf).to(om.dtype)
        h = self.attn.out(a.reshape(b, l, c))
        m = mod + self.shift_table.type(mod.dtype)
        gate_msa, shift_mlp = m[:, 2 * c : 3 * c], m[:, 3 * c : 4 * c]
        scale_mlp, gate_mlp = m[:, 4 * c : 5 * c], m[:, 5 * c :]
        x = x + h * gate_msa.unsqueeze(1)
        h = self.norm2(x)
        h = h * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        h = self.mlp(h)
        return x + h * gate_mlp.unsqueeze(1)

    # Library sections of a block for the residual-chain route (`ops.resnorm` does the residual and
    # norm passes between them): the same expressions as in `post` / `post3` / `pre_qkv`, cut at the
    # points where the row kernels take over.
    def post_a(self, om, lm, ot, lt):
        b, l = om.shape[0], om.shape[2]
        omf, otf = om.permute(0, 2, 1, 3).float(), ot.permute(0, 2, 1, 3).float()
        w = torch.sigmoid(lm - lt).permute(0, 2, 1, 3)
        a = (otf + w * (omf - otf)).to(om.dtype)
        return self.attn.out(a.reshape(b, l, -1))

    def post_a3(self, om, lm, ot, lt, oc, lc, logn):
        b, l = om.shape[0], om.shape[2]
        omf, otf, ocf = om.permute(0, 2, 1, 3).float(), ot.permute(0, 2, 1, 3).float(), oc.permute(0, 2, 1, 3).float()
        w = torch.softmax(torch.stack([lm, lt, lc + logn], dim=0), dim=0).permute(0, 1, 3, 2, 4)
        a = (w[0] * omf + w[1] * otf + w[2] * ocf).to(om.dtype)
        return self.attn.out(a.reshape(b, l, -1))

    def post_b(self, n2):
        return self.mlp(n2)

    def pre_b(self, repo, n1, rn):
        with torch.autocast("cuda", enabled=False):
            r = repo.gate_map.weight.shape[0]
            gc = F.linear(rn, torch.cat([repo.gate_map.weight, repo.content_map.weight]))
            dp = repo.final_map(repo.act(gc[..., :r]) * gc[..., r:])
        return self.attn.qkv(n1), dp

    def pre_b_st(self, repo, n1, x2, st, wf, cs, cb):
        # `pre_b` with the RePo norm folded into the gate/content GEMM (see `_repo_fold`): the GEMM
        # reads the raw residual x2 and the per-row affine (x2 - mean) * rstd is applied to its output.
        with torch.autocast("cuda", enabled=False):
            r = repo.gate_map.weight.shape[0]
            g = F.linear(x2, wf)
            mu, rs = st[..., 0:1], st[..., 1:2]
            ga = rs * (g[..., :r] - mu * cs[:r]) + cb[:r]
            co = rs * (g[..., r:] - mu * cs[r:]) + cb[r:]
            dp = repo.final_map(repo.act(ga) * co)
        return self.attn.qkv(n1), dp

    def dp_st(self, repo, x2, st, wf, cs, cb):
        # delta_pos part of `pre_b_st` alone (qkv then runs outside the graph, see `_QUACK_QKV`).
        with torch.autocast("cuda", enabled=False):
            r = repo.gate_map.weight.shape[0]
            g = F.linear(x2, wf)
            mu, rs = st[..., 0:1], st[..., 1:2]
            ga = rs * (g[..., :r] - mu * cs[:r]) + cb[:r]
            co = rs * (g[..., r:] - mu * cs[r:]) + cb[r:]
            return repo.final_map(repo.act(ga) * co)

    _TAIL_STAGES = (
        torch.compile(pre, dynamic=False),
        torch.compile(post, dynamic=False),
        torch.compile(pre_fused, dynamic=False),
        torch.compile(pre_qkv, dynamic=False),
        torch.compile(post_kept, dynamic=False),
        torch.compile(post3, dynamic=False),
        torch.compile(post_a, dynamic=False),
        torch.compile(post_a3, dynamic=False),
        torch.compile(post_b, dynamic=False),
        torch.compile(pre_b, dynamic=False),
        torch.compile(pre_b_st, dynamic=False),
        torch.compile(dp_st, dynamic=False),
    )
    return _TAIL_STAGES


# RePo3D inside the compiled pre-attention stage (fixed-layout path), wherever the tail split applies.
_FUSE_REPO = True
# Fixed-layout joints with at least this many streams: residual adds and norms between the library
# sections in the `ops.resnorm` row kernels (x1 is not written, x2 is read once at the block
# boundary). One-stream steps keep the per-block route: they would pay three more stage calls per
# block out of the CPU slack they have. False = per-block route everywhere, as before.
_RES_CHAIN = True
_RES_CHAIN_MIN_STREAMS = 2
# Rotation + q/k RMSNorm in the hand-written kernel (`ops.rope_norm`), fed by the `pre_qkv` stage;
# (cos, sin) is then never written to memory. False = the all-Inductor `pre_fused` stage.
_ROPE_KERNEL = True
# Attention of the fixed-layout block routes through FlashAttention-4's Hopper kernel (`ops.fa4`):
# one call over all keys instead of the cuDNN main + tail calls and their merge.
_FA4_ATTN = True
# Collapsed stream under FA4: the repeated key handled by `ops.merge_pack.merge_rep_into` (logit and
# merge in one row kernel) instead of a one-key cuDNN call plus the compiled merge.
_FIX_REP_KERNEL = True
_REP_CFG = (16, 1)
# Per-block fixed route under FA4 also for key lengths that are a multiple of the cuDNN tile.
_FA4_ALL_LENGTHS = True


# Unmodulated blocks (the context refiner run by `embed_context`, i.e. in prepare_*_condition) through
# the same pieces as the modulated route: compiled RePo + norm1 + qkv stage, the rope / q-k RMSNorm
# kernel, one FA4 call over all keys, compiled out-proj + residual + norm2 + MLP + residual stage.
# Before: the whole compiled block, whose (cos, sin) tensor round-trips through memory and whose
# cuDNN attention pays the 128-tile tail at the 4101-token context length.
_CTX_FAST = True
_CTX_STAGES = None


def _ctx_stages():
    global _CTX_STAGES
    if _CTX_STAGES is None:

        def ctx_pre(self, repo, x):
            with torch.autocast("cuda", enabled=False):
                h = repo.norm(x.float())
                r = repo.gate_map.weight.shape[0]
                gc = F.linear(h, torch.cat([repo.gate_map.weight, repo.content_map.weight]))
                dp = repo.final_map(repo.act(gc[..., :r]) * gc[..., r:])
            return self.attn.qkv(self.norm1(x)), dp

        def ctx_post(self, x, o):
            x = x + self.attn.out(o)
            return x + self.mlp(self.norm2(x))

        _CTX_STAGES = (torch.compile(ctx_pre, dynamic=False), torch.compile(ctx_post, dynamic=False))
    return _CTX_STAGES


def _ctx_block_forward(block, repo, x):
    """Unmodulated block forward (`block(x, None, repo(x))`) by the fast route, or None."""
    from .ops import fa4, rope_norm

    attn = block.attn
    if (
        not _CTX_FAST
        or block.modulation
        or not repo.real_valued
        or not fa4.available()
        or attn.num_heads != rope_norm.HEADS
        or attn.head_dim != rope_norm.HEAD_DIM
        or not torch.is_autocast_enabled()
        or x.dim() != 3
        or not x.is_cuda
    ):
        return None
    s, l, c = x.shape
    pre, post = _ctx_stages()
    qkv, dp = pre(block, repo, x)
    q, k = rope_norm.rope_rmsnorm(qkv.contiguous(), dp.contiguous(), rope_norm.tables(repo, attn))
    v = qkv.view(s, l, 3, rope_norm.HEADS, rope_norm.HEAD_DIM)[:, :, 2]
    o, _ = fa4.attn(q, k, v, False)
    return post(block, x, o.view(s, l, c))


def _fused_block_forward(idol_layers):
    """`forward(block, repo, x, mod)`: RePo3D + pre stage as one graph, the two cuDNN calls, post stage.
    Returns None when the tail split does not apply; the caller then takes the unfused route."""
    _, post, pre_fused, pre_qkv, post_kept, post3, post_a, post_a3, post_b, pre_b, pre_b_st, dp_st = (
        _tail_split_stages(idol_layers)
    )
    cudnn_attn = torch.ops.aten._scaled_dot_product_cudnn_attention
    from .ops import fa4, merge_pack, qgemm, rope_norm, resnorm

    shift_tables: dict = {}

    def chain(pairs, x, mod, keep=None, n_main=None, logn=None):
        """All joint blocks of one stream group with the residual / norm passes in `ops.resnorm`.

        `pairs` = [(repo, block), ...]; x [S, L, C] FP32. Plain stream: keys split as in `forward`;
        `keep=(n, n_cam)` restricts the last block to those first / last rows, as `forward(keep=)`.
        Collapsed stream (`n_main`, `logn` given): layout and key sets as in `forward_collapsed`.
        Returns the last block's output (kept rows only when `keep` is given), or None when the
        route does not apply; the caller then runs the blocks one by one as before."""
        s, l, c = x.shape
        collapsed = n_main is not None
        nk = n_main if collapsed else l
        la = (nk // _TAIL_TILE) * _TAIL_TILE
        if (
            not _RES_CHAIN
            or s < _RES_CHAIN_MIN_STREAMS
            or not (_ROPE_KERNEL and _FUSE_REPO and _TAIL_SPLIT)
            or mod is None
            or len(pairs) == 0
            or la == 0
            or la == nk
            or (collapsed and l != n_main + 1)
            or idol_layers.ATTN_BACKEND != "sdpa_cudnn"
            or not torch.is_autocast_enabled()
            or x.dtype != torch.float32
            or mod.dtype != torch.float32
            or not x.is_cuda
        ):
            return None
        for repo, block in pairs:
            attn = block.attn
            if (
                not block.modulation
                or not repo.real_valued
                or attn.num_heads != rope_norm.HEADS
                or attn.head_dim != rope_norm.HEAD_DIM
                or block.norm1.elementwise_affine
                or block.norm2.elementwise_affine
                or not repo.norm.elementwise_affine
                or repo.norm.weight.dtype != torch.float32
            ):
                return None
        key = (id(pairs[0][1]), len(pairs), mod.dtype, mod.device)
        st = shift_tables.get(key)
        if st is None:
            st = shift_tables[key] = torch.stack([b.shift_table.detach().type(mod.dtype) for _, b in pairs])
        ms = (mod.unsqueeze(0) + st).contiguous()  # [blocks, S, 6C]: mod + shift_table of every block
        x = x.contiguous()
        use_fa4 = _FA4_ATTN and fa4.available()
        repo, block = pairs[0]
        qkv, dp = pre_qkv(block, repo, x, mod)
        last = len(pairs) - 1
        own = False  # x is a buffer of this function (may be overwritten in place)
        for i, (repo, block) in enumerate(pairs):
            q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, block.attn))
            v = qkv.view(s, l, 3, rope_norm.HEADS, rope_norm.HEAD_DIM)[:, :, 2]
            if i == last and keep is not None:
                q = torch.cat([q[:, : keep[0]], q[:, l - keep[1] :]], dim=1)
                x = torch.cat([x[:, : keep[0]], x[:, l - keep[1] :]], dim=1)
            qp, kp, vp = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
            if use_fa4:
                if collapsed:
                    # FA4 over the n_main ordinary keys, the repeated row as before; two-way merge.
                    o, lse = fa4.attn(q, k[:, :n_main], v[:, :n_main], True)
                    if _FIX_REP_KERNEL:
                        # The repeated key's logit and the merge in one row kernel per stream (each
                        # stream has its own repeated row), in place on the FA4 output.
                        merge_pack.merge_rep_streams(o, lse, q, k[:, n_main], v[:, n_main], logn, *_REP_CFG)
                        h1 = block.attn.out(o.view(o.shape[0], o.shape[1], c))
                    else:
                        rep = cudnn_attn(qp, kp[:, :, n_main:], vp[:, :, n_main:], None, True, 0.0, False, False)
                        h1 = post_a(block, o.permute(0, 2, 1, 3), lse.unsqueeze(-1), rep[0], rep[1] + logn)
                else:
                    o, _ = fa4.attn(q, k, v, False)
                    h1 = block.attn.out(o.view(o.shape[0], o.shape[1], c))
            elif collapsed:
                main = cudnn_attn(qp, kp[:, :, :la], vp[:, :, :la], None, True, 0.0, False, False)
                tail = cudnn_attn(qp, kp[:, :, la:n_main], vp[:, :, la:n_main], None, True, 0.0, False, False)
                rep = cudnn_attn(qp, kp[:, :, n_main:], vp[:, :, n_main:], None, True, 0.0, False, False)
                h1 = post_a3(block, main[0], main[1], tail[0], tail[1], rep[0], rep[1], logn)
            else:
                main = cudnn_attn(qp, kp[:, :, :la], vp[:, :, :la], None, True, 0.0, False, False)
                tail = cudnn_attn(qp, kp[:, :, la:], vp[:, :, la:], None, True, 0.0, False, False)
                h1 = post_a(block, main[0], main[1], tail[0], tail[1])
            n2 = resnorm.mid(x, h1, ms[i], block.norm2.eps)
            wts = _mlp_bf16(block) if n2.numel() // c <= _FIX_MLP_EPILOGUE_MAX_ROWS else None
            if wts is not None:
                h2 = _mlp_epilogue(n2.view(-1, c), *wts).view(n2.shape)
            else:
                h2 = post_b(block, n2)
            if i == last:
                return resnorm.final(x, h1, h2, ms[i])
            repo_n, block_n = pairs[i + 1]
            fold = _repo_fold(repo_n) if _REPO_FOLD and s * l >= _REPO_FOLD_MIN_ROWS else None
            if fold is not None:
                x, n1, st_ = resnorm.boundary_stats(
                    x, h1, h2, ms[i], ms[i + 1], block_n.norm1.eps, repo_n.norm.eps, out=x if own else None,
                )
                own = True
                wq = _qkv_bf16(block_n) if _QUACK_QKV else None
                if wq is not None:
                    dp = dp_st(block_n, repo_n, x, st_, *fold)
                    qkv = qgemm.linear(n1.view(-1, c), *wq).view(s, l, -1)
                else:
                    qkv, dp = pre_b_st(block_n, repo_n, n1, x, st_, *fold)
                continue
            x, n1, rn = resnorm.boundary(
                x, h1, h2, ms[i], ms[i + 1], repo_n.norm.weight, repo_n.norm.bias,
                block_n.norm1.eps, repo_n.norm.eps, out=x if own else None,
            )
            own = True
            qkv, dp = pre_b(block_n, repo_n, n1, rn)

    def forward_collapsed(block, repo, x, mod, n_main, logn):
        """Block forward for a stream laid out as [n_main rows | one row standing for N identical rows],
        logn = log N. Keys: aligned part of the main rows, the rest of the main rows, and the
        repeated row, whose log-sum-exp is raised by log N in the exact three-way merge. Returns None
        when the route does not apply."""
        l = x.shape[1]
        la = (n_main // _TAIL_TILE) * _TAIL_TILE
        attn = block.attn
        if (
            not _ROPE_KERNEL
            or mod is None
            or not block.modulation
            or not repo.real_valued
            or la == 0
            or la == n_main
            or l != n_main + 1
            or idol_layers.ATTN_BACKEND != "sdpa_cudnn"
            or not torch.is_autocast_enabled()
            or attn.num_heads != rope_norm.HEADS
            or attn.head_dim != rope_norm.HEAD_DIM
        ):
            return None
        qkv, dp = pre_qkv(block, repo, x, mod)
        q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, attn))
        v = qkv.view(x.shape[0], l, 3, rope_norm.HEADS, rope_norm.HEAD_DIM)[:, :, 2]
        qp, kp, vp = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        main = cudnn_attn(qp, kp[:, :, :la], vp[:, :, :la], None, True, 0.0, False, False)
        tail = cudnn_attn(qp, kp[:, :, la:n_main], vp[:, :, la:n_main], None, True, 0.0, False, False)
        rep = cudnn_attn(qp, kp[:, :, n_main:], vp[:, :, n_main:], None, True, 0.0, False, False)
        return post3(block, x, mod, main[0], main[1], tail[0], tail[1], rep[0], rep[1], logn)

    def forward(block, repo, x, mod, keep=None):
        l = x.shape[1]
        la = (l // _TAIL_TILE) * _TAIL_TILE
        attn = block.attn
        # FA4 covers all keys in one call, so key lengths that are a multiple of the tile (the noise
        # refiner's latent-only streams) take this route too instead of the whole compiled block.
        fa = (
            _FA4_ATTN and _FA4_ALL_LENGTHS and _ROPE_KERNEL and fa4.available()
            and attn.num_heads == rope_norm.HEADS and attn.head_dim == rope_norm.HEAD_DIM
        )
        if (
            not _FUSE_REPO
            or not _TAIL_SPLIT
            or mod is None
            or not block.modulation
            or not repo.real_valued
            or (not fa and (la == 0 or la == l))
            or x.shape[0] < _TAIL_MIN_STREAMS
            or idol_layers.ATTN_BACKEND != "sdpa_cudnn"
            or not torch.is_autocast_enabled()
        ):
            return None
        attn = block.attn
        if _ROPE_KERNEL and attn.num_heads == rope_norm.HEADS and attn.head_dim == rope_norm.HEAD_DIM:
            qkv, dp = pre_qkv(block, repo, x, mod)
            q, k = rope_norm.rope_rmsnorm(qkv, dp, rope_norm.tables(repo, attn))
            v = qkv.view(x.shape[0], l, 3, rope_norm.HEADS, rope_norm.HEAD_DIM)[:, :, 2]
        else:
            q, k, v = pre_fused(block, repo, x, mod)
        if keep is not None:
            # Only the first keep[0] and last keep[1] rows of this block's output are read by the
            # caller: those rows are the only queries. Keys and values are still all rows.
            q = torch.cat([q[:, : keep[0]], q[:, l - keep[1] :]], dim=1)
        qp, kp, vp = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        if fa:
            # One FA4 call over all keys, passed as both parts: the merge then returns it exactly
            # (o + w * (o - o) = o in FP32).
            o, lse = fa4.attn(q, k, v, True)
            main = tail = (o.permute(0, 2, 1, 3), lse.unsqueeze(-1))
        else:
            main = cudnn_attn(qp, kp[:, :, :la], vp[:, :, :la], None, True, 0.0, False, False)
            tail = cudnn_attn(qp, kp[:, :, la:], vp[:, :, la:], None, True, 0.0, False, False)
        if keep is not None:
            return post_kept(block, x, mod, main[0], main[1], tail[0], tail[1], keep[0])
        return post(block, x, mod, main[0], main[1], tail[0], tail[1])

    forward.collapsed = forward_collapsed
    forward.chain = chain
    return forward


def _tail_split_forward(idol_layers, whole):
    """Block forward that takes the tail split when it applies and `whole` (the compiled original
    forward) otherwise: unmodulated blocks, key length already a multiple of 128 or below it, too
    few streams, non-cuDNN backend, or no BF16 autocast."""
    pre, post = _tail_split_stages(idol_layers)[:2]
    cudnn_attn = torch.ops.aten._scaled_dot_product_cudnn_attention

    def forward(self, x, mod, rotary_emb):
        l = x.shape[1]
        la = (l // _TAIL_TILE) * _TAIL_TILE
        if (
            not _TAIL_SPLIT
            or mod is None
            or not self.modulation
            or la == 0
            or la == l
            or x.shape[0] < _TAIL_MIN_STREAMS
            or idol_layers.ATTN_BACKEND != "sdpa_cudnn"
            or not torch.is_autocast_enabled()
        ):
            return whole(self, x, mod, rotary_emb)
        q, k, v = pre(self, x, mod, rotary_emb)
        qp, kp, vp = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        main = cudnn_attn(qp, kp[:, :, :la], vp[:, :, :la], None, True, 0.0, False, False)
        tail = cudnn_attn(qp, kp[:, :, la:], vp[:, :, la:], None, True, 0.0, False, False)
        return post(self, x, mod, main[0], main[1], tail[0], tail[1])

    return forward


# Compile `RefineStage.forward` with a dynamic row count (rows = streams x tokens of a scale, which
# changes with every layout). The whole stage, including both of its blocks, still runs.
_COMPILE_REFINERS = True


def _compiled_refiner(stage):
    eager = stage.forward
    compiled = torch.compile(eager, dynamic=True)

    def forward(lat_parent, cond, rel_pos, z_stage=None, carry=None):
        # A dimension of size 0/1 is specialised by the compiler; keep that rare case eager so it
        # can never trigger a recompile inside a step.
        if lat_parent.shape[0] < 2:
            return eager(lat_parent, cond, rel_pos, z_stage, carry)
        return compiled(lat_parent, cond, rel_pos, z_stage, carry)

    forward._eager = eager
    return forward


def _warm_refiners(model):
    """Trace each compiled refiner call pattern `_expand` uses (stage 2 with and without carry, stage 4
    without) once at load time, with row counts that equal no other dimension. The compiler ties
    dimensions that are equal at first trace; tracing here, rather than on whatever layout comes
    first, keeps the graphs general, so no refiner graph is ever built inside a step."""
    dev = model.pos_pe.device
    with torch.no_grad(), bf16_matmuls(False):
        for name, stage in model.bp_refiners.items():
            c, w, d = stage.embed.in_features, stage.embed.out_features, stage.blocks[0].ada.in_features
            offs = cube_child_offsets(dev) if stage.n_ratio == 8 else cell_child_offsets(dev)
            for rows in (37, 41):
                z = lambda *s: torch.zeros(*s, device=dev)
                stage.forward(z(rows, c), z(rows, d), offs, z(rows, stage.n_ratio, c))
                if name == "2":
                    stage.forward(z(rows, c), z(rows, d), offs, z(rows, stage.n_ratio, c), carry=z(rows, w))


def optimize_model_fast(model, idol_root: str, *, compile_blocks: bool = True, compile_adapters: bool = True):
    """Exact Budget3D `fast.py` baseline: bf16_blocks + TF32 + cuDNN SDPA + real RoPE + torch.compile."""
    ensure_idol_on_path(idol_root)
    from idol.models import layers as idol_layers

    for m in model.modules():
        if hasattr(m, "bf16_blocks"):
            m.bf16_blocks = True
        if isinstance(m, idol_layers.RePo3DRotaryEmbedding):
            m.real_valued = True

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    idol_layers.ATTN_BACKEND = "sdpa_cudnn"

    if compile_blocks or compile_adapters:
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 256)
        if hasattr(dynamo.config, "accumulated_cache_size_limit"):
            dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 1024)

    if compile_blocks and not getattr(model, "_compiled_blocks", False):
        kinds = (idol_layers.UnifiedTransformerBlock, idol_layers.RePo3DRotaryEmbedding)
        compiled = {}
        for mod in model.modules():
            if isinstance(mod, kinds):
                key = type(mod)
                if key not in compiled:
                    compiled[key] = torch.compile(key.forward, dynamic=False)
                    if key is idol_layers.UnifiedTransformerBlock:
                        compiled[key] = _tail_split_forward(idol_layers, compiled[key])
                mod.forward = types.MethodType(compiled[key], mod)
        model.__dict__["_fused_block"] = _fused_block_forward(idol_layers)
        model._compiled_blocks = True
        if _FA4_ATTN:
            from .ops import fa4

            fa4.warm(model.pos_pe.device)

    if compile_blocks and getattr(model, "_packed_stages", None) is None:
        # Pure tensor functions: T (packed tokens) and S (streams) become dynamic on first reuse,
        # weights are arguments, so a single compiled artifact serves every block and layout.
        model._packed_stages = (
            torch.compile(_pk_pre),
            torch.compile(_pk_post),
            torch.compile(_pk_post_split),
            torch.compile(_pk_pre_qkv),
            torch.compile(_pk_pre_b),
            torch.compile(_pk_mlp),
            torch.compile(_pk_pre_b_st),
            torch.compile(_pk_dp_st),
        )

    if compile_adapters and not getattr(model, "_compiled_adapters", False):
        for m in model.bp_mixers.values():
            m.forward = torch.compile(m.forward, dynamic=False)
        if _COMPILE_REFINERS:
            for stage in model.bp_refiners.values():
                stage.forward = _compiled_refiner(stage)
            _warm_refiners(model)
        model._compiled_adapters = True

    return model
