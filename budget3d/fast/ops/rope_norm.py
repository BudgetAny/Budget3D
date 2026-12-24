"""RePo3D RoPE rotation + MultiHeadRMSNorm for q and k as one Triton kernel.

Replaces, per block, the chain
    ang = cat_a(clamp_mul(delta_pos[..., a], freqs_a) * pi);  (cos, sin) = (ang.cos(), ang.sin())
    q = q_norm(apply_rotary_emb(q, (cos, sin)));  k = k_norm(apply_rotary_emb(k, (cos, sin)))
with a single pass that reads the qkv GEMM output and delta_pos and writes q and k. The (cos, sin)
tensor ([S, L, 16, 32, 2] FP32) is never written to memory: angles, cos and sin live in FP32
registers and are computed once per (token, head, pair) for q and k together.

Precision: angles, cos/sin, the rotation and the normalisation (x / max(||x||, 1e-12) * gamma * scale)
in FP32, result rounded to BF16 once.

Intermediate rounding. Read literally, the eager code rounds the rotated values to BF16 between
the rotation and the normalisation (apply_rotary_emb returns the dtype of its input, q_norm then
calls .float()). The torch.compile'd stages this kernel replaces do NOT perform that rounding: the
compiler folds fp32 -> bf16 -> fp32 away, so they normalise the unrounded FP32 rotation (measured:
compiled stage vs an eager reference differs on ~26% of elements with the rounding and ~0.002%
without). `_ROUND_MID = False` reproduces the compiled stages (and is the more precise of the two);
`True` reproduces the literal eager arithmetic. Besides that, only the association order of the
sum of squares differs (pairs first, then a tree over 32).
"""
import torch
import triton
import triton.language as tl

HEADS = 16
HEAD_DIM = 64
PAIRS = HEAD_DIM // 2
# (token, head) rows per program / warps per program. With contiguous [ROWS, 64] loads/stores and the
# (even, odd) pair split done in registers (tl.split / tl.join), 8 rows / 2 warps was the fastest of
# {4..64} x {1, 2, 4, 8} at 16x8198, 8x8198, 1x8198, 16x4098, 16x12294 tokens on the GH200
# (1.30-1.36x over the former stride-2 gather kernel, ~3.3 TB/s).
_ROWS_PER_PROGRAM = 8
_NUM_WARPS = 2
_ROUND_MID = False


@triton.jit
def _round_bf16(x):
    # Explicit BF16 rounding boundary. The integer bitcast round trip keeps the compiler from
    # folding fp32 -> bf16 -> fp32 away.
    return x.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.bfloat16, bitcast=True).to(tl.float32)


@triton.jit
def _rot_norm(x_ptr, base, c64, mask, c, s, g_ptr, head, out_ptr, obase, scale,
              ROWS: tl.constexpr, ROUND_MID: tl.constexpr):
    x = tl.load(x_ptr + base[:, None] + c64[None, :], mask=mask, other=0.0).to(tl.float32)
    x0, x1 = tl.split(tl.reshape(x, (ROWS, 32, 2)))
    r0 = x0 * c - x1 * s
    r1 = x0 * s + x1 * c
    if ROUND_MID:
        r0 = _round_bf16(r0)
        r1 = _round_bf16(r1)
    den = tl.maximum(tl.sqrt(tl.sum(r0 * r0 + r1 * r1, axis=1)), 1e-12)
    g = tl.load(g_ptr + head[:, None] * 64 + c64[None, :])
    g0, g1 = tl.split(tl.reshape(g, (ROWS, 32, 2)))
    o0 = (r0 / den[:, None]) * g0 * scale
    o1 = (r1 / den[:, None]) * g1 * scale
    o = tl.reshape(tl.join(o0, o1), (ROWS, 64))
    tl.store(out_ptr + obase[:, None] + c64[None, :], o.to(tl.bfloat16), mask=mask)


@triton.jit
def _rope_rmsnorm_kernel(
    qkv_ptr,  # [N, 3, 16, 64] bf16
    dp_ptr,  # [N, 16, 3] fp32
    fa_ptr,  # [32] fp32  tanh(f)
    fb_ptr,  # [32] fp32  f - tanh(f)
    ax_ptr,  # [32] int32 axis (0, 1, 2) of each rotation pair
    gq_ptr,  # [16, 64] fp32
    gk_ptr,  # [16, 64] fp32
    q_ptr,  # [N, 16, 64] bf16 out
    k_ptr,  # [N, 16, 64] bf16 out
    n_rows,  # N * 16
    scale,
    ROWS: tl.constexpr,
    ROUND_MID: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < n_rows
    tok = rows // 16
    head = rows % 16
    j = tl.arange(0, 32)
    c64 = tl.arange(0, 64)
    mask = rmask[:, None] & (j[None, :] < 32)
    mask64 = rmask[:, None] & (c64[None, :] < 64)

    ax = tl.load(ax_ptr + j)
    fa = tl.load(fa_ptr + j)
    fb = tl.load(fb_ptr + j)
    d = tl.load(dp_ptr + (tok * 48 + head * 3)[:, None] + ax[None, :], mask=mask, other=0.0)
    # clamp_mul(d, f) * pi with clamp_mul(x, f) = x * tanh(f) + x * (f - tanh(f)), all FP32
    ang = (d * fa[None, :] + d * fb[None, :]) * 3.141592653589793
    c = tl.cos(ang)
    s = tl.sin(ang)

    base = tok * 3072 + head * 64
    obase = rows * 64
    _rot_norm(qkv_ptr, base, c64, mask64, c, s, gq_ptr, head, q_ptr, obase, scale, ROWS, ROUND_MID)
    _rot_norm(qkv_ptr, base + 1024, c64, mask64, c, s, gk_ptr, head, k_ptr, obase, scale, ROWS, ROUND_MID)


_TABLES: dict = {}


def tables(repo, attn):
    """Per-block constants of the kernel (functions of the weights only), built once."""
    key = (id(repo), id(attn))
    t = _TABLES.get(key)
    if t is None:
        f0, f1, f2 = repo.freqs_0.detach().float(), repo.freqs_1.detach().float(), repo.freqs_2.detach().float()
        assert f0.numel() + f1.numel() + f2.numel() == PAIRS
        assert attn.num_heads == HEADS and attn.head_dim == HEAD_DIM
        f = torch.cat([f0, f1, f2])
        fa = f.tanh()
        fb = f - fa
        ax = torch.cat([torch.full((x.numel(),), i, dtype=torch.int32, device=f.device) for i, x in enumerate((f0, f1, f2))])
        gq = attn.q_norm.gamma.detach().float().contiguous()
        gk = attn.k_norm.gamma.detach().float().contiguous()
        assert gq.shape == (HEADS, HEAD_DIM) and gk.shape == (HEADS, HEAD_DIM)
        t = _TABLES[key] = (fa.contiguous(), fb.contiguous(), ax.contiguous(), gq, gk, float(attn.q_norm.scale))
        assert abs(float(attn.k_norm.scale) - t[5]) < 1e-12
    return t


def rope_rmsnorm(qkv: torch.Tensor, dp: torch.Tensor, tabs):
    """qkv [..., 3*16*64] BF16 and delta_pos [..., 48] FP32 (same leading shape, both contiguous)
    -> q, k [..., 16, 64] BF16."""
    lead = qkv.shape[:-1]
    n = qkv.numel() // (3 * HEADS * HEAD_DIM)
    assert qkv.dtype == torch.bfloat16 and dp.dtype == torch.float32
    assert qkv.is_contiguous() and dp.is_contiguous() and dp.numel() == n * HEADS * 3
    assert n * 3 * HEADS * HEAD_DIM < 2**31  # int32 offsets in the kernel
    fa, fb, ax, gq, gk, scale = tabs
    q = torch.empty(*lead, HEADS, HEAD_DIM, device=qkv.device, dtype=torch.bfloat16)
    k = torch.empty(*lead, HEADS, HEAD_DIM, device=qkv.device, dtype=torch.bfloat16)
    n_rows = n * HEADS
    grid = (triton.cdiv(n_rows, _ROWS_PER_PROGRAM),)
    _rope_rmsnorm_kernel[grid](
        qkv, dp, fa, fb, ax, gq, gk, q, k, n_rows, scale,
        ROWS=_ROWS_PER_PROGRAM, ROUND_MID=_ROUND_MID, num_warps=_NUM_WARPS,
    )
    return q, k
