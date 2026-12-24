"""FlashAttention-4 (CuTe DSL, `flash_attn.cute`) Hopper forward, called without the autograd wrapper.

On this machine's shapes (head_dim 64, 16 heads, 3k-12k tokens) its sm90 kernel (192x128 tiles,
wgmma + TMA) runs at 480-560 TFLOP/s against ~450 for cuDNN's SDPA, and it has no penalty for key
lengths that are not a multiple of 128, so one call covers all keys (no main/tail split + merge).
q/k/v are [S, L, H, D] (any strides with unit last stride); returns out [S, Lq, H, D] and, when asked,
the natural-log log-sum-exp [S, H, Lq] in FP32.
"""
from __future__ import annotations

import torch

_fwd = None


def available() -> bool:
    global _fwd
    if _fwd is None:
        try:
            from flash_attn.cute.interface import _flash_attn_fwd

            _fwd = _flash_attn_fwd
        except Exception:  # pragma: no cover - package missing
            _fwd = False
    return _fwd is not False


def attn(q, k, v, return_lse: bool = False, out=None):
    r = _fwd(q, k, v, return_lse=return_lse, out=out)
    return r[0], r[1]


def attn_varlen(q, k, v, cu, used, max_len: int, out=None):
    """Packed q/k/v [T, H, D]; sequence i = rows cu[i]:cu[i+1], its keys = the first used[i] of them.
    Returns out [T, H, D] and lse [H, T] (FP32, natural log)."""
    r = _fwd(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, seqused_k=used,
        max_seqlen_q=max_len, max_seqlen_k=max_len, return_lse=True, out=out,
    )
    return r[0], r[1]


def attn_varlen_qk(q, k, v, cu_q, cu_k, used_k, max_q: int, max_k: int, out=None):
    """Like `attn_varlen` with separate query packing: sequence i has queries q[cu_q[i]:cu_q[i+1]]
    and keys k[cu_k[i] : cu_k[i] + used_k[i]]. Returns out [Tq, H, D] and lse [H, Tq]."""
    r = _fwd(
        q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, seqused_k=used_k,
        max_seqlen_q=max_q, max_seqlen_k=max_k, return_lse=True, out=out,
    )
    return r[0], r[1]


def warm(device) -> None:
    """Compile the configurations the model uses (with / without lse) once, outside any step."""
    if not available():
        return
    for s, l in ((2, 300), (1, 200)):
        x = torch.zeros(s, l, 16, 64, device=device, dtype=torch.bfloat16)
        attn(x, x, x, True)
        attn(x, x, x, False)
    x = torch.zeros(500, 16, 64, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 300, 500], dtype=torch.int32, device=device)
    used = torch.tensor([300, 199], dtype=torch.int32, device=device)
    attn_varlen(x, x, x, cu, used, 300)
    torch.cuda.synchronize(device)
