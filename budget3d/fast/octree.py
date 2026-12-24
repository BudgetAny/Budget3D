"""3-level 3D Sobol octree layouts (fixed no-pad + pooled variable-length) for Budget3D.

Based on BudgetAny/Budget3D (`budget3d/octree.py`, MIT License) plus pooled variable-length
batching across heterogeneous 3D objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

N_SOBOL = 8192
N_CELL = 4096          # 16^3 cells, each holding 2 Sobol points
N_CUBE = 512           # 8^3 cubes, each holding 8 cells / 16 Sobol points
SCALES = (1, 2, 4)
SCALE_IDX = {1: 0, 2: 1, 4: 2}
THRESHOLDS = (2.1, 1.5)
SCORE_SCALE = 0.08


def octree_permutation(pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """pos [8192, 3] in [0, 1]^3 -> (perm_to_octree, inv_perm), both [8192] long."""
    pos = pos.detach().float()
    ix = (pos[:, 0] * 16).long().clamp(0, 15)
    iy = (pos[:, 1] * 16).long().clamp(0, 15)
    iz = (pos[:, 2] * 16).long().clamp(0, 15)
    hx = (pos[:, 0] * 32).long() % 2
    oct_key = ((ix * 16 + iy) * 16 + iz) * 2 + hx
    if torch.unique(oct_key).numel() != N_SOBOL:
        raise ValueError("pos_pe is not an exact 16^3 x 2 stratified Sobol set")
    perm_to_octree = torch.argsort(oct_key, stable=True)
    return perm_to_octree, torch.argsort(perm_to_octree)


def cell_centers(device=None, dtype=torch.float32) -> torch.Tensor:
    g = (torch.arange(16, device=device, dtype=dtype) + 0.5) / 16
    c = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1)
    return c.reshape(N_CELL, 3)


def cube_centers(device=None, dtype=torch.float32) -> torch.Tensor:
    g = (torch.arange(8, device=device, dtype=dtype) + 0.5) / 8
    c = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1)
    return c.reshape(N_CUBE, 3)


def cells_to_cubes(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    tail = x.shape[4:]
    x = x.reshape(B, 8, 2, 8, 2, 8, 2, *tail)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, *range(7, 7 + len(tail)))
    return x.reshape(B, 8, 8, 8, 8, *tail)


# The child-offset tables are constants of the octree geometry. Building one from a Python list on a
# CUDA device is a blocking host-to-device copy: called inside a step it stalls the caller until the
# GPU has finished everything queued before it. They are therefore built once per (device, dtype)
# and the same read-only tensor is returned afterwards. Callers must not modify the result in place.
_CACHE_CHILD_OFFSETS = True
_CHILD_OFFSETS: dict = {}


def _cube_child_offsets(device, dtype) -> torch.Tensor:
    o = torch.tensor([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=device, dtype=dtype)
    return o - 0.5


def _cell_child_offsets(device, dtype) -> torch.Tensor:
    return torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], device=device, dtype=dtype)


def _child_offsets(kind: str, build, device, dtype) -> torch.Tensor:
    if not _CACHE_CHILD_OFFSETS:
        return build(device, dtype)
    key = (kind, str(device), dtype)
    t = _CHILD_OFFSETS.get(key)
    if t is None:
        t = _CHILD_OFFSETS[key] = build(device, dtype)
    return t


def cube_child_offsets(device=None, dtype=torch.float32) -> torch.Tensor:
    return _child_offsets("cube", _cube_child_offsets, device, dtype)


def cell_child_offsets(device=None, dtype=torch.float32) -> torch.Tensor:
    return _child_offsets("cell", _cell_child_offsets, device, dtype)


def detail_scores(z_oct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """z_oct [B, 16, 16, 16, 2, C] -> (score_4 [B, 512], score_2 [B, 4096])."""
    B = z_oct.shape[0]
    cell = z_oct.reshape(B, N_CELL, 2, -1)
    s2 = cell.var(dim=2, unbiased=False).mean(-1)
    cube = cells_to_cubes(z_oct).reshape(B, N_CUBE, 16, -1)
    s4 = cube.var(dim=2, unbiased=False).mean(-1)
    to_bits = lambda v: torch.log2(1 + torch.sqrt(v + 1e-8) / SCORE_SCALE)
    return to_bits(s4), to_bits(s2)


def k4_bounds(n_tokens: int) -> Tuple[int, int]:
    n = int(n_tokens)
    if n == N_CUBE:
        return 0, 0
    lo = -(-(n - N_CUBE) // 15)
    hi = min(N_CUBE, (n - N_CUBE) // 7)
    if hi < lo:
        raise ValueError(f"{n} tokens is not realisable; use 512 or 519..8192")
    return lo, hi


def snap_realizable_tokens(n_tokens: float) -> int:
    n = int(round(float(n_tokens)))
    n = max(N_CUBE, min(N_SOBOL, n))
    if N_CUBE < n < N_CUBE + 7:
        n = N_CUBE if n - N_CUBE < 4 else N_CUBE + 7
    return n


def split_counts(n_tokens: int, k4: int | None = None) -> Tuple[int, int]:
    n = int(n_tokens)
    lo, hi = k4_bounds(n)
    k4 = hi if k4 is None else int(min(max(int(k4), lo), hi))
    k2 = n - N_CUBE - 7 * k4
    assert 0 <= k2 <= 8 * k4 or n == N_CUBE, (n, k4, k2)
    return k4, k2


_CUBE_CHILDREN = None  # [N_CUBE, 8] cell indices of each cube, same nesting as the `elig` expand below


def _cube_children() -> np.ndarray:
    global _CUBE_CHILDREN
    if _CUBE_CHILDREN is None:
        j = np.arange(N_CELL)
        x, y, z = j // 256, (j // 16) % 16, j % 16
        parent = ((x // 2) * 8 + (y // 2)) * 8 + (z // 2)
        _CUBE_CHILDREN = np.argsort(parent, kind="stable").reshape(N_CUBE, 8)
    return _CUBE_CHILDREN


def _balance_splits_host(score4: torch.Tensor, score2: torch.Tensor, n: int, thresholds, iters: int):
    """The bisection of `balance_splits` on host copies of the scores (one GPU->CPU read instead of
    one blocking read and ~12 launches per iteration).

    Only used when the batch is a power of two: every quantity in the comparison is then an exact
    multiple of 1/B below 2**13, so the float32 arithmetic is exact and the result cannot depend on
    how either library rounds a mean. Thresholds are rounded to float32 before comparing, as torch
    does for a float32 tensor against a Python float.
    """
    tau4, tau2 = thresholds
    b = score4.shape[0]
    both = torch.cat([score4, score2], dim=1).cpu().numpy()
    s4 = both[:, :N_CUBE]
    s2c = both[:, N_CUBE:][:, _cube_children()]  # [B, N_CUBE, 8]
    f32 = np.float32
    lo, hi = -16.0, 16.0

    def counts(delta: float):
        split4 = s4 > f32(tau4 + delta)
        split2 = (s2c > f32(tau2 + delta)) & split4[:, :, None]
        m4 = f32(split4.sum()) / f32(b)
        m2 = f32(split2.sum()) / f32(b)
        return m4, f32(N_CUBE) + f32(7) * m4 + m2

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if counts(mid)[1] > n:
            lo = mid
        else:
            hi = mid
    return int(round(float(counts(hi)[0])))


_HOST_BISECTION = True

# The same bisection as one Triton program on the GPU (used where the host path applies and B*512 is
# small). The host path has to wait for the scores and then runs ~0.3 ms (B=1) to ~1.7 ms (B=8) of
# numpy while the GPU idles. Turbo rebuilds the layout every step, so that idle repeats each step.
# Here the scores never leave the GPU and the only host read is the final split count. The arithmetic
# matches `_balance_splits_host` exactly: deltas in float64, thresholds rounded to float32, and the
# count comparison done in integers. The host comparison f32(512) + f32(7)*c4/B + c2/B > n is exact
# for power-of-two B, so 512*B + 7*c4 + c2 > n*B is the same test.
_GPU_BISECTION = True
_GPU_BISECTION_MAX_CUBES = 16 * N_CUBE
_DEV_CACHE: dict = {}

try:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["n_cubes", "b", "n", "klo", "khi"])
    def _bisect_kernel(s4_ptr, s2c_ptr, tau_ptr, out_ptr, n_cubes, b, n, klo, khi, ITERS: tl.constexpr, NC: tl.constexpr):
        # out: [k4, k2] of `split_counts(n, round(c4 / b))` at the final delta (b a power of two)
        lhs_base = 512 * b
        rhs = n * b
        i = tl.arange(0, NC)
        m = i < n_cubes
        s4 = tl.load(s4_ptr + i, mask=m, other=float("-inf"))
        j = tl.arange(0, 8)
        s2 = tl.load(s2c_ptr + i[:, None] * 8 + j[None, :], mask=m[:, None], other=float("-inf"))
        tau4 = tl.load(tau_ptr)
        tau2 = tl.load(tau_ptr + 1)
        lo = tl.load(tau_ptr + 2)
        hi = tl.load(tau_ptr + 3)
        for _ in range(ITERS):
            mid = 0.5 * (lo + hi)
            sp4 = s4 > (tau4 + mid).to(tl.float32)
            sp2 = (s2 > (tau2 + mid).to(tl.float32)) & sp4[:, None]
            c4 = tl.sum(sp4.to(tl.int32), axis=0)
            c2 = tl.sum(tl.sum(sp2.to(tl.int32), axis=1), axis=0)
            gt = lhs_base + 7 * c4 + c2 > rhs
            lo = tl.where(gt, mid, lo)
            hi = tl.where(gt, hi, mid)
        sp4 = s4 > (tau4 + hi).to(tl.float32)
        c4 = tl.sum(sp4.to(tl.int32), axis=0)
        # Python round() of the exact quotient c4 / b: half to even
        q = c4 // b
        r2 = 2 * (c4 - q * b)
        q = tl.where((r2 > b) | ((r2 == b) & ((q % 2) == 1)), q + 1, q)
        k4 = tl.minimum(tl.maximum(q, klo), khi)
        tl.store(out_ptr, k4)
        tl.store(out_ptr + 1, n - 512 - 7 * k4)

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


def _dev_consts(device, thresholds):
    key = (str(device), float(thresholds[0]), float(thresholds[1]))
    c = _DEV_CACHE.get(key)
    if c is None:
        tau = torch.tensor([float(thresholds[0]), float(thresholds[1]), -16.0, 16.0], dtype=torch.float64, device=device)
        ch = torch.from_numpy(_cube_children().reshape(-1).astype(np.int64)).to(device)
        out = torch.zeros(2, dtype=torch.int32, device=device)
        c = _DEV_CACHE[key] = (tau, ch, out)
    return c


def warm_gpu_bisection(device, batches=(1, 2, 4, 8, 16)) -> None:
    """Compile the bisection kernel for the batch sizes the harness uses, outside any timed step."""
    if not (_GPU_BISECTION and _HAVE_TRITON):
        return
    for b in batches:
        if b * N_CUBE > _GPU_BISECTION_MAX_CUBES:
            continue
        s4 = torch.zeros(b, N_CUBE, device=device)
        s2 = torch.zeros(b, N_CELL, device=device)
        _balance_splits_gpu(s4, s2, 4096, THRESHOLDS, 24)


def _split_counts_dev(score4: torch.Tensor, score2: torch.Tensor, n: int, thresholds, iters: int) -> torch.Tensor:
    """`balance_splits(...)` as an int32 device tensor [k4, k2], without any host read."""
    b = score4.shape[0]
    tau, ch, _ = _dev_consts(score4.device, thresholds)
    lo_k4, hi_k4 = k4_bounds(n)
    s4 = score4.contiguous()
    s2c = score2.index_select(1, ch).contiguous()  # [B, 512*8], cube-children order
    nc = b * N_CUBE
    out = torch.empty(2, dtype=torch.int32, device=score4.device)
    _bisect_kernel[(1,)](
        s4, s2c, tau, out, nc, b, int(n), lo_k4, hi_k4,
        ITERS=iters, NC=triton.next_power_of_2(nc), num_warps=8,  # 14 us at B=1, 28 us at B=8
    )
    return out


def _balance_splits_gpu(score4: torch.Tensor, score2: torch.Tensor, n: int, thresholds, iters: int) -> int:
    k4, _ = _split_counts_dev(score4, score2, n, thresholds, iters).tolist()
    return int(k4)


def balance_splits(score4: torch.Tensor, score2: torch.Tensor, n_tokens: int, thresholds=THRESHOLDS, iters: int = 24):
    n = snap_realizable_tokens(n_tokens)
    lo_k4, hi_k4 = k4_bounds(n)
    if lo_k4 == hi_k4:
        return split_counts(n, lo_k4)
    tau4, tau2 = thresholds
    b = score4.shape[0]
    if (
        _HOST_BISECTION
        and score4.is_cuda
        and b & (b - 1) == 0
        and b <= 1024
        and score4.dtype == torch.float32
        and score2.dtype == torch.float32
    ):
        if _GPU_BISECTION and _HAVE_TRITON and b * N_CUBE <= _GPU_BISECTION_MAX_CUBES:
            return split_counts(n, _balance_splits_gpu(score4, score2, n, thresholds, iters))
        return split_counts(n, _balance_splits_host(score4, score2, n, thresholds, iters))
    lo, hi = -16.0, 16.0

    def counts(delta: float):
        split4 = score4 > (tau4 + delta)
        elig = split4.view(b, 8, 8, 8)[:, :, None, :, None, :, None].expand(b, 8, 2, 8, 2, 8, 2).reshape(b, N_CELL)
        split2 = elig & (score2 > (tau2 + delta))
        return split4.sum(1).float().mean(), N_CUBE + 7 * split4.sum(1).float().mean() + split2.sum(1).float().mean()

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if counts(mid)[1] > n:
            lo = mid
        else:
            hi = mid
    k4 = int(round(float(counts(hi)[0])))
    return split_counts(n, k4)


def token_counts(k4: int, k2: int) -> Tuple[int, int, int]:
    return N_CUBE - k4, 8 * k4 - k2, 2 * k2


class Layout:
    """Rectangular no-pad batch layout: shared (k4, k2), per-example indices."""

    def __init__(self, idx4: torch.Tensor, idx2: torch.Tensor, idx1: torch.Tensor, k4: int, k2: int):
        self.idx4, self.idx2, self.idx1 = idx4, idx2, idx1
        self.k4, self.k2 = k4, k2
        self.n4, self.n2, self.n1 = token_counts(k4, k2)
        self.n_tokens = self.n4 + self.n2 + self.n1
        self.batch = max(idx4.shape[0], idx2.shape[0], idx1.shape[0])
        assert self.k2 + self.n2 + 8 * self.n4 == N_CELL, (k4, k2, self.n4, self.n2, self.n1)
        assert idx4.shape[1] == self.n4 and idx2.shape[1] == self.n2 and idx1.shape[1] == self.k2

    @property
    def is_dense(self) -> bool:
        return self.k4 == N_CUBE and self.k2 == N_CELL

    def to(self, device) -> "Layout":
        return Layout(self.idx4.to(device), self.idx2.to(device), self.idx1.to(device), self.k4, self.k2)


@dataclass
class PooledOctreeLayout:
    """Variable-length per-object 3D octree layouts for a pooled batch."""

    per_item_layouts: List[Layout]
    n_tokens_per_item: List[int]
    delta: float

    @property
    def batch(self) -> int:
        return len(self.per_item_layouts)

    @property
    def is_dense(self) -> bool:
        return all(l.is_dense for l in self.per_item_layouts)


# `_rows_of` without `nonzero` (which reads its result size back to the host, i.e. a sync per call):
# the caller knows every row holds exactly n_per_row True entries, so each True entry's slot is its
# running count. Same values and order as `nonzero` (ascending column within each row).
_SYNC_FREE_ROWS = True
_ARANGE: dict = {}


def _rows_of(mask: torch.Tensor, n_per_row: int) -> torch.Tensor:
    B = mask.shape[0]
    if n_per_row == 0:
        return mask.new_zeros((B, 0), dtype=torch.long)
    if _SYNC_FREE_ROWS and mask.is_cuda and mask.dim() == 2:
        M = mask.shape[1]
        key = (str(mask.device), M)
        ar = _ARANGE.get(key)
        if ar is None:
            ar = _ARANGE[key] = torch.arange(M, device=mask.device, dtype=torch.long)
        slot = torch.where(mask, mask.cumsum(1) - 1, n_per_row)
        out = torch.empty((B, n_per_row + 1), dtype=torch.long, device=mask.device)
        out.scatter_(1, slot, ar.expand(B, M))
        return out[:, :n_per_row].contiguous()
    idx = mask.nonzero(as_tuple=True)[1]
    return idx.view(B, n_per_row)


# The whole fixed-layout build queued on the GPU before the one host read of (k4, k2): the split
# counts come from the bisection kernel as a device tensor, the top-k selections become a stable
# descending sort plus `rank < k` (the same sets as topk; on exact ties the lower index is taken), and
# the index lists are extracted with known-size scatters. The caller's CPU then never waits on the GPU
# mid-build: everything is queued behind the previous step and the single read happens last.
_ASYNC_BUILD = True


def _rows_dev(mask: torch.Tensor) -> torch.Tensor:
    """[B, M] bool -> [B, M + 1] long whose first count(row) entries are that row's True columns in
    ascending order (the rest is scratch)."""
    B, M = mask.shape
    ar = _arange(mask.device, M)
    slot = torch.where(mask, mask.cumsum(1) - 1, M)
    out = torch.empty((B, M + 1), dtype=torch.long, device=mask.device)
    out.scatter_(1, slot, ar.expand(B, M))
    return out


def _arange(device, m):
    key = (str(device), m)
    ar = _ARANGE.get(key)
    if ar is None:
        ar = _ARANGE[key] = torch.arange(m, device=device, dtype=torch.long)
    return ar


def _top_mask(scores: torch.Tensor, k_dev: torch.Tensor) -> torch.Tensor:
    B, M = scores.shape
    order = torch.sort(scores, dim=1, descending=True, stable=True).indices
    sel = (_arange(scores.device, M) < k_dev).expand(B, M)
    return torch.zeros((B, M), dtype=torch.bool, device=scores.device).scatter_(1, order, sel)


def _build_layout_async(score4, score2, n: int, thresholds) -> Layout:
    B = score4.shape[0]
    kk = _split_counts_dev(score4, score2, n, thresholds, 24)
    split4 = _top_mask(score4, kk[0])
    elig = split4.view(B, 8, 8, 8)[:, :, None, :, None, :, None].expand(B, 8, 2, 8, 2, 8, 2).reshape(B, N_CELL)
    split2 = _top_mask(score2.masked_fill(~elig, float("-inf")), kk[1])
    r4, r2, r1 = _rows_dev(~split4), _rows_dev(elig & ~split2), _rows_dev(split2)
    k4, k2 = (int(v) for v in kk.tolist())  # the one host read
    n4, n2, _ = token_counts(k4, k2)
    assert 0 <= k2 <= 8 * k4 or n == N_CUBE, (n, k4, k2)
    if B == 1:
        return Layout(r4[:, :n4], r2[:, :n2], r1[:, :k2], k4, k2)
    return Layout(r4[:, :n4].contiguous(), r2[:, :n2].contiguous(), r1[:, :k2].contiguous(), k4, k2)


def build_layout(score4: torch.Tensor, score2: torch.Tensor, n_tokens: int, thresholds=THRESHOLDS) -> Layout:
    """Exact-budget rectangular no-pad layout from per-example salience."""
    n = snap_realizable_tokens(n_tokens)
    b = score4.shape[0]
    lo_k4, hi_k4 = k4_bounds(n)
    if (
        _ASYNC_BUILD and _GPU_BISECTION and _HAVE_TRITON and _HOST_BISECTION
        and lo_k4 != hi_k4
        and score4.is_cuda
        and b & (b - 1) == 0
        and b * N_CUBE <= _GPU_BISECTION_MAX_CUBES
        and score4.dtype == torch.float32
        and score2.dtype == torch.float32
    ):
        return _build_layout_async(score4, score2, n, thresholds)
    k4, k2 = balance_splits(score4, score2, n_tokens, thresholds)
    B, device = score4.shape[0], score4.device
    split4 = torch.zeros(B, N_CUBE, dtype=torch.bool, device=device)
    if k4:
        split4.scatter_(1, score4.topk(k4, dim=1).indices, True)
    elig = split4.view(B, 8, 8, 8)[:, :, None, :, None, :, None].expand(B, 8, 2, 8, 2, 8, 2).reshape(B, N_CELL)
    split2 = torch.zeros(B, N_CELL, dtype=torch.bool, device=device)
    if k2:
        masked = score2.masked_fill(~elig, float("-inf"))
        split2.scatter_(1, masked.topk(k2, dim=1).indices, True)
    n4, n2, _ = token_counts(k4, k2)
    return Layout(_rows_of(~split4, n4), _rows_of(elig & ~split2, n2), _rows_of(split2, k2), k4, k2)


def build_pooled_layout(
    score4: torch.Tensor,
    score2: torch.Tensor,
    mean_tokens: int,
    thresholds=THRESHOLDS,
    iters: int = 28,
) -> PooledOctreeLayout:
    """Global-threshold bisection across B objects so sum_b N_b <= mean_tokens * B."""
    b = score4.shape[0]
    target_mean = max(N_CUBE, min(N_SOBOL, int(round(float(mean_tokens)))))
    target_total = target_mean * b
    dev = score4.device

    if target_mean >= N_SOBOL:
        cells = torch.arange(N_CELL, device=dev, dtype=torch.long).unsqueeze(0)
        empty = torch.zeros((1, 0), device=dev, dtype=torch.long)
        items = [Layout(empty, empty, cells.clone(), N_CUBE, N_CELL) for _ in range(b)]
        return PooledOctreeLayout(per_item_layouts=items, n_tokens_per_item=[N_SOBOL] * b, delta=-32.0)

    tau4, tau2 = thresholds
    s_min = float(min(score4.min().item(), score2.min().item()))
    s_max = float(max(score4.max().item(), score2.max().item()))
    lo = min(-16.0, s_min - max(tau4, tau2) - 1.0)
    hi = max(16.0, s_max - min(tau4, tau2) + 1.0)

    def eval_delta(delta: float):
        sp4 = score4 > (tau4 + delta)
        elig = sp4.view(b, 8, 8, 8)[:, :, None, :, None, :, None].expand(b, 8, 2, 8, 2, 8, 2).reshape(b, N_CELL)
        sp2 = elig & (score2 > (tau2 + delta))
        k4 = sp4.sum(dim=1)
        k2 = sp2.sum(dim=1)
        return sp4, elig, sp2, k4, k2, N_CUBE + 7 * k4 + k2

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if int(eval_delta(mid)[5].sum().item()) > target_total:
            lo = mid
        else:
            hi = mid

    sp4, elig, sp2, k4_t, k2_t, n_tok_t = eval_delta(hi)
    delta = hi
    if int(n_tok_t.sum().item()) > target_total:
        delta = hi + 1e-6
        sp4, elig, sp2, k4_t, k2_t, n_tok_t = eval_delta(delta)

    items: List[Layout] = []
    n_tok_list: List[int] = []
    for i in range(b):
        k4_i = int(k4_t[i].item())
        k2_i = int(k2_t[i].item())
        idx4_i = (~sp4[i]).nonzero(as_tuple=False).reshape(1, -1)
        idx2_i = (elig[i] & ~sp2[i]).nonzero(as_tuple=False).reshape(1, -1)
        idx1_i = sp2[i].nonzero(as_tuple=False).reshape(1, -1)
        lay = Layout(idx4_i, idx2_i, idx1_i, k4_i, k2_i)
        items.append(lay)
        n_tok_list.append(lay.n_tokens)
    return PooledOctreeLayout(per_item_layouts=items, n_tokens_per_item=n_tok_list, delta=float(delta))


def dense_layout(batch: int, device) -> Layout:
    k4, k2 = N_CUBE, N_CELL
    cells = torch.arange(N_CELL, device=device).expand(batch, N_CELL)
    empty = torch.zeros(batch, 0, dtype=torch.long, device=device)
    return Layout(empty, empty, cells.contiguous(), k4, k2)


def layout_to_metadata(layout: Layout | PooledOctreeLayout) -> dict[str, torch.Tensor]:
    """Convert either fixed Layout or PooledOctreeLayout into canonical plain tensors:
      - split4:   bool  [B, 512]   (which 8^3 cubes opened)
      - split2:   bool  [B, 4096]  (which 16^3 cells opened into 2 Sobol points)
      - n_tokens: int32 [B]        (total latent tokens per object)
    """
    if isinstance(layout, PooledOctreeLayout):
        B = layout.batch
        dev = layout.per_item_layouts[0].idx1.device
        split4 = torch.ones((B, N_CUBE), dtype=torch.bool, device=dev)
        split2 = torch.zeros((B, N_CELL), dtype=torch.bool, device=dev)
        n_tok = torch.empty((B,), dtype=torch.int32, device=dev)
        for i, lay in enumerate(layout.per_item_layouts):
            if lay.n4:
                split4[i, lay.idx4[0]] = False
            if lay.k2:
                split2[i, lay.idx1[0]] = True
            n_tok[i] = lay.n_tokens
        return {"split4": split4, "split2": split2, "n_tokens": n_tok}

    B = layout.batch
    dev = layout.idx1.device
    split4 = torch.ones((B, N_CUBE), dtype=torch.bool, device=dev)
    if layout.n4:
        split4.scatter_(1, layout.idx4, False)
    split2 = torch.zeros((B, N_CELL), dtype=torch.bool, device=dev)
    if layout.k2:
        split2.scatter_(1, layout.idx1, True)
    n_tok = torch.full((B,), int(layout.n_tokens), dtype=torch.int32, device=dev)
    return {"split4": split4, "split2": split2, "n_tokens": n_tok}
