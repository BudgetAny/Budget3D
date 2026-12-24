"""Check exact coverage and allocation of the Hopper octree on CPU."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from budget3d.octree import N_CELL, N_CUBE, N_SOBOL, detail_scores
from budget3d.fast.octree import build_pooled_layout


def verify_pooled_layout(layout, cube_to_cells):
    for item, count in zip(layout.per_item_layouts, layout.n_tokens_per_item, strict=True):
        covered = torch.cat((item.idx1.flatten(), item.idx2.flatten(), cube_to_cells[item.idx4].flatten()))
        assert torch.equal(covered.sort().values, torch.arange(N_CELL))
        assert count == item.n_tokens


def _make_cube_to_cells():
    j = torch.arange(N_CUBE)
    jx, jy, jz = j // 64, (j // 8) % 8, j % 8
    off = torch.tensor([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    return (((2 * jx[:, None] + off[:, 0]) * 16 + (2 * jy[:, None] + off[:, 1])) * 16
            + (2 * jz[:, None] + off[:, 2]))


def test_heterogeneous_batch_allocation():
    torch.manual_seed(0)
    cube_to_cells = _make_cube_to_cells()
    B = 8
    # Construct 4 simple (low-variance) objects and 4 complex (high-variance) objects
    z_oct = torch.zeros(B, 16, 16, 16, 2, 16)
    for b in range(B):
        scale = 0.03 if b < 4 else 0.45
        z_oct[b] = torch.randn(16, 16, 16, 2, 16) * scale
    s4, s2 = detail_scores(z_oct)

    for mean_budget in (1.0, 0.75, 0.5, 0.4, 0.25):
        mean_tokens = int(round(mean_budget * N_SOBOL))
        lay = build_pooled_layout(s4, s2, mean_tokens)
        verify_pooled_layout(lay, cube_to_cells)
        mean = sum(lay.n_tokens_per_item) / B
        assert mean <= mean_tokens
        if 0.25 <= mean_budget <= 0.75:
            simple_mean = sum(lay.n_tokens_per_item[:4]) / 4.0
            complex_mean = sum(lay.n_tokens_per_item[4:]) / 4.0
            assert complex_mean > simple_mean * 1.5, (
                f"budget={mean_budget}: expected complex ({complex_mean:.0f}) >> simple ({simple_mean:.0f})"
            )
            # Check budget efficiency: should not waste > 2% of budget
            assert mean >= mean_tokens * 0.98
        print(f"  [ok] pooled {mean_budget:4.0%}: mean={mean:6.1f}, per_item={lay.n_tokens_per_item}")


def test_boundary_budgets():
    torch.manual_seed(123)
    cube_to_cells = _make_cube_to_cells()
    z_oct = torch.randn(4, 16, 16, 16, 2, 16) * 0.2
    s4, s2 = detail_scores(z_oct)

    lay_min = build_pooled_layout(s4, s2, N_CUBE)
    verify_pooled_layout(lay_min, cube_to_cells)
    assert lay_min.n_tokens_per_item == [N_CUBE] * 4

    lay_max = build_pooled_layout(s4, s2, N_SOBOL)
    verify_pooled_layout(lay_max, cube_to_cells)
    assert lay_max.is_dense
    assert lay_max.n_tokens_per_item == [N_SOBOL] * 4
    print("  [ok] boundary budgets (512 and 8192) exact")


if __name__ == "__main__":
    print("=== test_pooled_octree.py ===")
    test_heterogeneous_batch_allocation()
    test_boundary_budgets()
    print("all pooled octree tests passed")
