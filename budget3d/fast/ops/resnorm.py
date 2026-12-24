"""Residual-stream row kernels for the modulated joint blocks (fixed-layout path).

Per block the eager / compiled code moves the FP32 residual `x` [S, L, C] through memory three
times around the two library sections (attention, MLP):

    x1 = x + h_attn * gate_msa            (write x1)   n2 = adaLN(norm2(x1))   -> MLP
    x2 = x1 + h_mlp * gate_mlp            (read x1, write x2)
    n1 = adaLN'(norm1'(x2)),  rn = repo'.norm(x2)      (read x2 again; ' = next block)

Every one of those passes runs at memory bandwidth, so their cost is the bytes they move. The
three kernels here keep a row in registers instead:

    MID       reads x, h_attn                 writes n2 (BF16) only; x1 is not written
    BOUNDARY  reads x, h_attn, h_mlp          writes x2, n1 (BF16) and rn (FP32) of the next block
    FINAL     reads x, h_attn, h_mlp          writes x2                      (last block)

x2 = (x + h_attn * gate_msa) + h_mlp * gate_mlp is evaluated in that order in FP32, as before; x1
is simply recomputed from the same operands instead of being stored. Norms are
(v - mean) / sqrt(var + eps) with the biased variance, as `F.layer_norm`; only the association
order of the two row sums differs from the library's. `m` is `mod + block.shift_table`, laid out
[S, 6C] = shift_msa | scale_msa | gate_msa | shift_mlp | scale_mlp | gate_mlp.
"""
import torch
import triton
import triton.language as tl

MID, BOUNDARY, FINAL = 0, 1, 2
# rows per program / warps per program: 1/1, 2/2 and 4/4 measured the same (all at bandwidth), 16 rows slower
_ROWS = 2
_WARPS = 2


@triton.jit
def _res_norm_kernel(
    x_ptr,  # [N, C] fp32
    h1_ptr,  # [N, C] bf16   attention branch output
    h2_ptr,  # [N, C] bf16   MLP branch output (BOUNDARY, FINAL)
    m_ptr,  # [S, 6C] fp32  this block's modulation
    mn_ptr,  # [S, 6C] fp32  next block's modulation (BOUNDARY)
    rw_ptr,  # [C] fp32      next block's RePo norm weight (BOUNDARY)
    rb_ptr,  # [C] fp32      next block's RePo norm bias (BOUNDARY)
    xo_ptr,  # [N, C] fp32   out (BOUNDARY, FINAL)
    n_ptr,  # [N, C] bf16   out (MID: n2; BOUNDARY: n1 of the next block)
    rn_ptr,  # [N, C] fp32   out (BOUNDARY)
    idx_ptr,  # [N] int64     stream of each row (IDX)
    st_ptr,  # [N, 2] fp32   out (BOUNDARY with STATS): row mean, 1/sqrt(var + eps_r)
    n_rows,
    L,  # rows per stream (not IDX)
    eps_n,
    eps_r,
    C: tl.constexpr,
    R: tl.constexpr,
    MODE: tl.constexpr,
    IDX: tl.constexpr,
    STATS: tl.constexpr = False,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    rmask = rows < n_rows
    mask = rmask[:, None] & (cols[None, :] < C)
    if IDX:
        s = tl.load(idx_ptr + rows, mask=rmask, other=0).to(tl.int32)
    else:
        s = tl.where(rmask, rows // L, 0)
    off = rows[:, None].to(tl.int64) * C + cols[None, :]
    soff = s[:, None] * (6 * C) + cols[None, :]

    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    h1 = tl.load(h1_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = x + h1 * tl.load(m_ptr + soff + 2 * C)
    if MODE != 0:
        h2 = tl.load(h2_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x = x + h2 * tl.load(m_ptr + soff + 5 * C)
        tl.store(xo_ptr + off, x, mask=mask)
    if MODE != 2:
        mean = tl.sum(x, axis=1) / C
        d = x - mean[:, None]
        var = tl.sum(d * d, axis=1) / C
        z = d / tl.sqrt(var + eps_n)[:, None]
        if MODE == 0:
            n = z * (1 + tl.load(m_ptr + soff + 4 * C)) + tl.load(m_ptr + soff + 3 * C)
        else:
            n = z * (1 + tl.load(mn_ptr + soff + C)) + tl.load(mn_ptr + soff)
            if STATS:
                # The RePo norm is applied by its consumer (folded into the gate/content GEMM), which
                # needs only these two row statistics instead of the normed FP32 row.
                tl.store(st_ptr + rows.to(tl.int64) * 2, mean, mask=rmask)
                tl.store(st_ptr + rows.to(tl.int64) * 2 + 1, 1.0 / tl.sqrt(var + eps_r), mask=rmask)
            else:
                zr = d / tl.sqrt(var + eps_r)[:, None]
                rn = zr * tl.load(rw_ptr + cols)[None, :] + tl.load(rb_ptr + cols)[None, :]
                tl.store(rn_ptr + off, rn, mask=mask)
        tl.store(n_ptr + off, n.to(tl.bfloat16), mask=mask)


def _check(x, h, m, idx=None):
    assert x.dtype == torch.float32 and h.dtype == torch.bfloat16 and m.dtype == torch.float32
    assert x.is_contiguous() and h.is_contiguous() and m.is_contiguous()
    c = x.shape[-1]
    assert h.shape == x.shape and m.dim() == 2 and m.shape[1] == 6 * c
    if idx is None:
        # [S, L, C]: stream = row // L
        s, l, _ = x.shape
        assert m.shape[0] == s
    else:
        # packed [N, C] with the stream of each row in idx [N] (int64)
        assert x.dim() == 2 and idx.dtype == torch.int64 and idx.is_contiguous() and idx.shape == (x.shape[0],)


def _launch(mode, x, h1, h2, m, mn, rw, rb, xo, n, rn, eps_n, eps_r, idx=None, st=None):
    c = x.shape[-1]
    rows = x.numel() // c
    l = x.shape[1] if idx is None else 1
    _res_norm_kernel[(triton.cdiv(rows, _ROWS),)](
        x, h1, h2, m, mn, rw, rb, xo, n, rn, x if idx is None else idx, x if st is None else st,
        rows, l, eps_n, eps_r,
        C=c, R=_ROWS, MODE=mode, IDX=idx is not None, STATS=st is not None, num_warps=_WARPS,
    )


def mid(x, h1, m, eps, idx=None):
    """n2 = adaLN_mlp(norm2(x + h1 * gate_msa)) as BF16; x is left untouched."""
    _check(x, h1, m, idx)
    n = torch.empty_like(h1)
    _launch(MID, x, h1, h1, m, m, m, m, x, n, x, eps, eps, idx)
    return n


def boundary(x, h1, h2, m, m_next, repo_w, repo_b, eps_n, eps_r, out=None, idx=None):
    """x2 = x + h1 * gate_msa + h2 * gate_mlp; returns (x2, n1 of the next block as BF16, RePo-normed
    x2 of the next block as FP32). `out` may be `x` itself (each row is read before it is written)."""
    _check(x, h1, m, idx)
    assert h2.shape == h1.shape and h2.dtype == torch.bfloat16 and h2.is_contiguous()
    assert m_next.shape == m.shape and m_next.dtype == torch.float32 and m_next.is_contiguous()
    assert repo_w.dtype == torch.float32 and repo_b.dtype == torch.float32 and repo_w.numel() == x.shape[-1]
    xo = torch.empty_like(x) if out is None else out
    n = torch.empty_like(h1)
    rn = torch.empty_like(x)
    _launch(BOUNDARY, x, h1, h2, m, m_next, repo_w, repo_b, xo, n, rn, eps_n, eps_r, idx)
    return xo, n, rn


def boundary_stats(x, h1, h2, m, m_next, eps_n, eps_r, out=None, idx=None):
    """`boundary` without the RePo-normed row: returns (x2, n1 as BF16, st [..., 2] FP32) with
    st = (row mean, 1 / sqrt(var + eps_r)) of x2, so that repo.norm(x2) = (x2 - st0) * st1 * w + b."""
    _check(x, h1, m, idx)
    assert h2.shape == h1.shape and h2.dtype == torch.bfloat16 and h2.is_contiguous()
    assert m_next.shape == m.shape and m_next.dtype == torch.float32 and m_next.is_contiguous()
    xo = torch.empty_like(x) if out is None else out
    n = torch.empty_like(h1)
    st = torch.empty(*x.shape[:-1], 2, device=x.device, dtype=torch.float32)
    _launch(BOUNDARY, x, h1, h2, m, m_next, m, m, xo, n, x, eps_n, eps_r, idx, st=st)
    return xo, n, st


def final(x, h1, h2, m, idx=None):
    """x2 = x + h1 * gate_msa + h2 * gate_mlp."""
    _check(x, h1, m, idx)
    assert h2.shape == h1.shape and h2.dtype == torch.bfloat16 and h2.is_contiguous()
    xo = torch.empty_like(x)
    _launch(FINAL, x, h1, h2, m, m, m, m, xo, h1, x, 0.0, 0.0, idx)
    return xo
