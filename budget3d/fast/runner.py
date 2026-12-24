"""Hopper inference with packed octrees and compiled BF16 blocks for:
  - Budget3D-Idol       (50 Euler steps, CFG=3.0)
  - Budget3D-Idol-Turbo (5 guidance-free Euler steps, dual-phase rank-32 LoRA)
"""
from __future__ import annotations

from typing import Any, Tuple

import torch
from tensordict import TensorDict

from .model import PHASE_THRESHOLD, load_budget3d_model, optimize_model_fast
from .octree import (
    N_SOBOL,
    Layout,
    PooledOctreeLayout,
    build_layout,
    build_pooled_layout,
    dense_layout,
    detail_scores,
    layout_to_metadata,
    snap_realizable_tokens,
)


# Turbo condition prep (both LoRA phases) replayed as a CUDA graph per input shape.
_PREP_GRAPH = True
# Only where the prep is CPU-bound: B=1 2.90 -> 1.77 ms; at B=4/8 it is GPU-bound and the graph's
# input copies / output clones make it ~2% slower.
_PREP_GRAPH_MAX_B = 2


class Budget3DRunner:
    def __init__(
        self,
        ckpt: str,
        weights_dir: str,
        *,
        turbo: bool = False,
        lora: str | None = None,
        device: str = "cuda",
        compile_models: bool = True,
    ):
        from ..upstream import IDOL_ROOT
        from ..models.turbo import lora_path

        self.device = torch.device(device)
        if (self.device.type != "cuda" or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(self.device) != (9, 0)):
            raise RuntimeError("Hopper inference requires a CUDA sm_90 device")
        if not str(ckpt).endswith(".safetensors"):
            raise ValueError("Use a released .safetensors checkpoint for Hopper inference")
        self.is_turbo = turbo
        self.packed_pooled = True
        self.model = load_budget3d_model(
            ckpt, weights_dir, IDOL_ROOT, turbo=turbo, device=device,
            lora_path=(lora or lora_path()) if turbo else None,
        )
        optimize_model_fast(self.model, IDOL_ROOT, compile_blocks=compile_models, compile_adapters=compile_models)
        from .octree import warm_gpu_bisection

        warm_gpu_bisection(self.device)

    @torch.no_grad()
    def sample(self, cond, budget=1.0, *, steps=None, cfg=3.0, rescale_t=3.0, seed=42,
               warmup_steps=0, pooled=False, noise=None):
        """Sample from an Idol conditioning TensorDict, using the standard time grid and refresh schedule."""
        from ..sampling.sampler import time_grid

        if steps is None:
            steps = 5 if self.is_turbo else 50
        if steps < 1 or warmup_steps < 0 or not 1 / 16 <= budget <= 1:
            raise ValueError("Expected positive steps, nonnegative warmup and budget in [1/16,1]")
        if self.is_turbo and (pooled or warmup_steps):
            raise ValueError("Turbo uses fixed budgets without dense warmup")
        b = cond.batch_size[0]
        features = cond["feature1"], cond["feature2"]
        if self.is_turbo:
            state = self.prepare_turbo_condition(*features)
        else:
            state = self.prepare_idol_condition(*features, cfg=cfg)
        if noise is None:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            z = torch.randn(b, N_SOBOL, self.model.in_channels, device=self.device, generator=gen)
            cam = torch.randn(b, 1, self.model.cam_channels, device=self.device, generator=gen)
        else:
            z, cam = noise
        n = snap_realizable_tokens(budget * N_SOBOL)
        grid = time_grid(steps, rescale_t)
        clean = z
        layout = self.dense_layout(b) if warmup_steps or n == N_SOBOL else None
        for i in range(steps):
            t, tn = float(grid[i]), float(grid[i + 1])
            if n < N_SOBOL and (self.is_turbo or i - warmup_steps in (0, 5)):
                layout = self.build_layout(clean, n, pooled=pooled)
            tt = torch.full((b,), 1000 * t, device=self.device)
            if self.is_turbo:
                v, vc = self.predict_turbo_step(z, cam, tt, state, layout)
            else:
                v, vc = self.predict_idol_cfg(z, cam, tt, state, layout, cfg=cfg)
            clean = z - t * v
            z, cam = z - (t - tn) * v, cam - (t - tn) * vc
        return z, cam, layout

    @torch.no_grad()
    def prepare_idol_condition(
        self, feature1: torch.Tensor, feature2: torch.Tensor, cfg: float = 3.0
    ) -> dict[str, torch.Tensor]:
        f1 = feature1.to(self.device, dtype=torch.float32, non_blocking=True)
        f2 = feature2.to(self.device, dtype=torch.float32, non_blocking=True)
        b = f1.shape[0]
        cond = TensorDict({"feature1": f1, "feature2": f2}, batch_size=b)
        h_pos = self.model.embed_context(cond)
        h_neg = self.model.embed_context(cond.apply(torch.zeros_like)) if cfg != 0.0 else None
        # Zero features make every unconditional context token the same vector. Checked here, once
        # per condition, on the actual tensor: the model may only use the identical-rows form of the
        # unconditional stream when this holds exactly.
        neg_uniform = h_neg is not None and h_neg.shape[1] > 1 and bool((h_neg == h_neg[:, :1]).all())
        return {"h_pos": h_pos, "h_neg": h_neg, "neg_uniform": neg_uniform}

    @torch.no_grad()
    def prepare_turbo_condition(
        self, feature1: torch.Tensor, feature2: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        f1 = feature1.to(self.device, dtype=torch.float32, non_blocking=True)
        f2 = feature2.to(self.device, dtype=torch.float32, non_blocking=True)
        b = f1.shape[0]
        out = self._turbo_prep_graphed(f1, f2) if _PREP_GRAPH else None
        if out is None:
            out = self._turbo_prep(f1, f2)
        return {"h_slow": out[0], "h_fast": out[1]}

    def _turbo_prep(self, f1: torch.Tensor, f2: torch.Tensor):
        b = f1.shape[0]
        cond = TensorDict({"feature1": f1, "feature2": f2}, batch_size=b)
        self.model.phase_state.set_uniform(True, b, self.device)
        h_slow = self.model.embed_context(cond)
        self.model.phase_state.set_uniform(False, b, self.device)
        h_fast = self.model.embed_context(cond)
        return h_slow, h_fast

    def _turbo_prep_graphed(self, f1: torch.Tensor, f2: torch.Tensor):
        """`_turbo_prep` replayed as one CUDA graph per input shape. The condition prep is timed once
        per batch and at B=1 its ~70 launches cost more CPU time than the GPU work. The features of
        every call are copied into the graph's input buffers before the replay, and the outputs are
        cloned, so nothing is reused between calls. The first call with a shape runs directly (this
        also finishes any compile for the shape) and the graph is recorded right after it."""
        if not (f1.is_cuda and f2.is_cuda) or f1.shape[0] > _PREP_GRAPH_MAX_B:
            return None
        key = (tuple(f1.shape), tuple(f2.shape), f1.dtype, f2.dtype, torch.is_autocast_enabled())
        cache = self.__dict__.setdefault("_prep_graphs", {})
        entry = cache.get(key)
        b = f1.shape[0]
        if entry is None:
            out = self._turbo_prep(f1, f2)
            if len(cache) >= 8:
                return out
            try:
                ins = (f1.clone(), f2.clone())
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    outs = self._turbo_prep(*ins)
                cache[key] = (graph, ins, outs)
            except Exception:
                cache[key] = False
            self.model.phase_state.set_uniform(False, b, self.device)
            return out
        if entry is False:
            return None
        graph, ins, outs = entry
        ins[0].copy_(f1)
        ins[1].copy_(f2)
        graph.replay()
        # host-side phase state as the direct call leaves it
        self.model.phase_state.set_uniform(False, b, self.device)
        return outs[0].clone(), outs[1].clone()

    def dense_layout(self, batch: int) -> Layout:
        return dense_layout(batch, self.device)

    @torch.no_grad()
    def build_layout(self, z_ref: torch.Tensor, n_tokens: int, pooled: bool = False) -> Layout | PooledOctreeLayout:
        b = z_ref.shape[0]
        s4, s2 = detail_scores(z_ref[:, self.model.perm_to_octree].reshape(b, 16, 16, 16, 2, -1))
        if pooled:
            return build_pooled_layout(s4, s2, int(n_tokens))
        return build_layout(s4, s2, snap_realizable_tokens(n_tokens))

    def layout_metadata(self, layout: Layout | PooledOctreeLayout) -> dict[str, torch.Tensor]:
        return layout_to_metadata(layout)

    @torch.no_grad()
    def predict_idol_cfg(
        self,
        z: torch.Tensor,
        cam: torch.Tensor,
        t: torch.Tensor,
        cond_state: dict[str, torch.Tensor],
        layout: Layout | PooledOctreeLayout,
        cfg: float = 3.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_pos, h_neg = cond_state["h_pos"], cond_state["h_neg"]
        if isinstance(layout, PooledOctreeLayout):
            # Exact no-pad variable-length baseline: run each object unpadded without recompiling
            # static Inductor graphs for arbitrary per-object lengths.
            b = z.shape[0]
            # Only when the packed stages are compiled: the uncompiled packed path measured slower
            # than the per-object loop (1018 vs 947 ms/step), so it is not used as a fallback.
            if (
                cfg != 0.0
                and h_neg is not None
                and self.packed_pooled
                and getattr(self.model, "_packed_stages", None) is not None
            ):
                # All 2B CFG streams in one packed no-pad variable-length pass.
                return self.model.forward_cfg_packed(
                    z, cam, t, h_pos, h_neg, layout, cfg=cfg,
                    neg_uniform=bool(cond_state.get("neg_uniform", False)),
                )
            vs, vcs = [], []
            for i in range(b):
                v_i, vc_i = self.model.forward_cfg(
                    z[i : i + 1],
                    cam[i : i + 1],
                    t[i : i + 1],
                    h_pos[i : i + 1],
                    h_neg[i : i + 1] if h_neg is not None else None,
                    layout.per_item_layouts[i],
                    cfg=cfg,
                    eager_uncompiled=True,
                )
                vs.append(v_i)
                vcs.append(vc_i)
            return torch.cat(vs, dim=0), torch.cat(vcs, dim=0)
        return self.model.forward_cfg(
            z, cam, t, h_pos, h_neg, layout, cfg=cfg, neg_uniform=bool(cond_state.get("neg_uniform", False))
        )

    @torch.no_grad()
    def predict_turbo_step(
        self,
        z: torch.Tensor,
        cam: torch.Tensor,
        t: torch.Tensor,
        cond_state: dict[str, torch.Tensor],
        layout: Layout,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # One host read of the per-example phase per step: it selects both the merged LoRA
        # weights and the matching precomputed condition stream.
        flags = (t.float() / 1000.0 >= PHASE_THRESHOLD).reshape(-1).tolist()
        state = self.model.phase_state
        state.set_from_flags(flags, z.device)
        if state.uniform is True:
            h_cond = cond_state["h_slow"]
        elif state.uniform is False:
            h_cond = cond_state["h_fast"]
        else:
            m = state.slow.reshape(-1, 1, 1)
            h_cond = torch.where(m, cond_state["h_slow"], cond_state["h_fast"])
        return self.model.forward_turbo(z, cam, t, h_cond, layout, phase_set=True)
