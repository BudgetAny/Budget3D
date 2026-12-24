"""Exact merge of the two key-set attention results of the packed path, written straight into the
packed buffer.

For one group of `s` equal-length streams the tail-split attention yields, from cuDNN,
    o_main, o_tail : [s, 16, l, 64] BF16 views whose memory order is [s, l, 16, 64]
    lse_main, lse_tail : [s, 16, l, 1] FP32 (per-query log-sum-exp over each key set)
and the attention output over all keys is
    out = o_tail + sigmoid(lse_main - lse_tail) * (o_main - o_tail)        (FP32, rounded to BF16 once)
This kernel reads the four tensors where cuDNN left them and writes `out` into rows [a, a + s*l) of
the packed [T, 1024] buffer, the layout attn.out consumes. It replaces four copies per group into
packed om/ot/lm/lt buffers followed by the same merge inside the compiled post stage.
"""
import torch
import triton
import triton.language as tl

HEADS = 16
HEAD_DIM = 64
# (token, head) rows per program / warps per program.
_ROWS_PER_PROGRAM = 16
_NUM_WARPS = 1


@triton.jit
def _merge_kernel(
    om_ptr,  # [s*l, 16, 64] bf16
    ot_ptr,  # [s*l, 16, 64] bf16
    lm_ptr,  # [s, 16, l] fp32
    lt_ptr,  # [s, 16, l] fp32
    out_ptr,  # [s*l, 16, 64] bf16 out (a slice of the packed buffer)
    n_rows,  # s * l * 16
    L,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < n_rows
    tok = rows // 16
    head = rows % 16
    lidx = ((tok // L) * 16 + head) * L + tok % L
    lm = tl.load(lm_ptr + lidx, mask=rmask, other=0.0)
    lt = tl.load(lt_ptr + lidx, mask=rmask, other=0.0)
    w = tl.sigmoid(lm - lt)
    j = tl.arange(0, 64)
    off = rows[:, None] * 64 + j[None, :]
    mask = rmask[:, None] & (j[None, :] < 64)
    om = tl.load(om_ptr + off, mask=mask, other=0.0).to(tl.float32)
    ot = tl.load(ot_ptr + off, mask=mask, other=0.0).to(tl.float32)
    o = ot + w[:, None] * (om - ot)
    tl.store(out_ptr + off, o.to(tl.bfloat16), mask=mask)


@triton.jit
def _merge_rep_kernel(
    om_ptr,  # [s*l, 16, 64] bf16
    ot_ptr,  # [s*l, 16, 64] bf16 (unused when not HAS_TAIL)
    lm_ptr,  # [s, 16, l] fp32
    lt_ptr,  # [s, 16, l] fp32 (unused when not HAS_TAIL)
    q_ptr,  # [s*l, 16, 64] bf16 queries of the group
    kr_ptr,  # [16, 64] bf16 key of the repeated row
    vr_ptr,  # [16, 64] bf16 value of the repeated row
    out_ptr,  # [s*l, 16, 64] bf16 out
    n_rows,  # s * l * 16
    L,
    logn,  # log of the repeated row's multiplicity
    ROWS: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    PER_STREAM: tl.constexpr = False,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < n_rows
    tok = rows // 16
    head = rows % 16
    lidx = ((tok // L) * 16 + head) * L + tok % L
    j = tl.arange(0, 64)
    off = rows[:, None] * 64 + j[None, :]
    mask = rmask[:, None] & (j[None, :] < 64)
    hoff = head[:, None] * 64 + j[None, :]
    if PER_STREAM:
        # kr / vr are [s, 16, 64]: every stream has its own repeated row
        hoff = hoff + ((tok // L) * 1024)[:, None]
    # Third key set: one key standing for N identical keys. Its attention output is its value and
    # its log-sum-exp is its logit (q.k / sqrt(64)) plus log N.
    q = tl.load(q_ptr + off, mask=mask, other=0.0).to(tl.float32)
    kr = tl.load(kr_ptr + hoff, mask=mask, other=0.0).to(tl.float32)
    vr = tl.load(vr_ptr + hoff, mask=mask, other=0.0).to(tl.float32)
    lc = tl.sum(q * kr, axis=1) * 0.125 + logn
    lm = tl.load(lm_ptr + lidx, mask=rmask, other=0.0)
    om = tl.load(om_ptr + off, mask=mask, other=0.0).to(tl.float32)
    if HAS_TAIL:
        lt = tl.load(lt_ptr + lidx, mask=rmask, other=0.0)
        ot = tl.load(ot_ptr + off, mask=mask, other=0.0).to(tl.float32)
        mx = tl.maximum(tl.maximum(lm, lt), lc)
        em = tl.exp(lm - mx)
        et = tl.exp(lt - mx)
        ec = tl.exp(lc - mx)
        inv = 1.0 / (em + et + ec)
        o = (em * inv)[:, None] * om + (et * inv)[:, None] * ot + (ec * inv)[:, None] * vr
    else:
        w = tl.sigmoid(lm - lc)
        o = vr + w[:, None] * (om - vr)
    tl.store(out_ptr + off, o.to(tl.bfloat16), mask=mask)


def merge_rep_into(out: torch.Tensor, o_main, lse_main, o_tail, lse_tail, q, k_rep, v_rep, logn: float) -> None:
    """`merge_into` with a third key set: one key (k_rep, v_rep: [16, 64] BF16) that stands for N
    identical keys, logn = log N. q [s*l, 16, 64] BF16 are the group's queries. o_tail / lse_tail may
    be None (two key sets: main and the repeated key)."""
    s, hh, l, dd = o_main.shape
    assert hh == HEADS and dd == HEAD_DIM and out.shape == (s * l, hh * dd)
    om = o_main.permute(0, 2, 1, 3)
    if not om.is_contiguous():
        om = om.contiguous()
    lm = lse_main
    if lm.dtype != torch.float32 or not lm.is_contiguous():
        lm = lm.float().contiguous()
    has_tail = o_tail is not None
    if has_tail:
        ot = o_tail.permute(0, 2, 1, 3)
        if not ot.is_contiguous():
            ot = ot.contiguous()
        lt = lse_tail
        if lt.dtype != torch.float32 or not lt.is_contiguous():
            lt = lt.float().contiguous()
        assert ot.dtype == torch.bfloat16 and lt.numel() == s * hh * l
    else:
        ot, lt = om, lm
    if not q.is_contiguous():
        q = q.contiguous()
    if not k_rep.is_contiguous():
        k_rep = k_rep.contiguous()
    if not v_rep.is_contiguous():
        v_rep = v_rep.contiguous()
    assert om.dtype == torch.bfloat16 and out.dtype == torch.bfloat16 and q.dtype == torch.bfloat16
    assert k_rep.dtype == torch.bfloat16 and v_rep.dtype == torch.bfloat16
    assert q.shape == (s * l, hh, dd) and k_rep.shape == (hh, dd) and v_rep.shape == (hh, dd)
    assert out.is_contiguous() and lm.numel() == s * hh * l
    n_rows = s * l * hh
    assert n_rows * dd < 2**31
    grid = (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)
    _merge_rep_kernel[grid](
        om, ot, lm, lt, q, k_rep, v_rep, out, n_rows, l, float(logn),
        ROWS=_ROWS_PER_PROGRAM, HAS_TAIL=has_tail, num_warps=_NUM_WARPS,
    )


def merge_rep_streams(o: torch.Tensor, lse: torch.Tensor, q: torch.Tensor, k_rep, v_rep, logn: float,
                      rows_per_program: int = 16, num_warps: int = 1) -> None:
    """In place on o [s, l, 16, 64] BF16 (contiguous; attention over each stream's main keys, lse
    [s, 16, l] FP32): merge in each stream's own repeated key k_rep / v_rep [s, 16, 64] (standing for
    N = exp(logn) identical keys). q [s, l, 16, 64] are the queries."""
    s, l, hh, dd = o.shape
    assert hh == HEADS and dd == HEAD_DIM and o.is_contiguous() and o.dtype == torch.bfloat16
    assert lse.shape == (s, hh, l) and lse.is_contiguous() and lse.dtype == torch.float32
    q = q.contiguous()
    k_rep, v_rep = k_rep.contiguous(), v_rep.contiguous()
    assert q.shape == o.shape and q.dtype == torch.bfloat16
    assert k_rep.shape == (s, hh, dd) and v_rep.shape == (s, hh, dd)
    n_rows = s * l * hh
    assert n_rows * dd < 2**31
    grid = (triton.cdiv(n_rows, rows_per_program),)
    _merge_rep_kernel[grid](
        o, o, lse, lse, q, k_rep, v_rep, o, n_rows, l, float(logn),
        ROWS=rows_per_program, HAS_TAIL=False, PER_STREAM=True, num_warps=num_warps,
    )


def merge_into(out: torch.Tensor, o_main, lse_main, o_tail, lse_tail) -> None:
    """out [s*l, 1024] BF16 (contiguous slice of the packed buffer) <- merged attention output.
    o_* are the [s, 16, l, 64] cuDNN outputs, lse_* their [s, 16, l, 1] log-sum-exps."""
    s, hh, l, dd = o_main.shape
    assert hh == HEADS and dd == HEAD_DIM and out.shape == (s * l, hh * dd)
    om, ot = o_main.permute(0, 2, 1, 3), o_tail.permute(0, 2, 1, 3)
    if not om.is_contiguous():
        om = om.contiguous()
    if not ot.is_contiguous():
        ot = ot.contiguous()
    lm, lt = lse_main, lse_tail
    if lm.dtype != torch.float32 or not lm.is_contiguous():
        lm = lm.float().contiguous()
    if lt.dtype != torch.float32 or not lt.is_contiguous():
        lt = lt.float().contiguous()
    assert om.dtype == torch.bfloat16 and ot.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
    assert out.is_contiguous() and lm.numel() == s * hh * l and lt.numel() == s * hh * l
    n_rows = s * l * hh
    assert n_rows * dd < 2**31  # int32 offsets in the kernel
    grid = (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)
    _merge_kernel[grid](om, ot, lm, lt, out, n_rows, l, ROWS=_ROWS_PER_PROGRAM, num_warps=_NUM_WARPS)
