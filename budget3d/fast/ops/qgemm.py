"""Hopper persistent ping-pong GEMMs from quack-kernels (CuTe DSL) for the K=1024 projections.

On this machine (GH200, 655 W cap) cuBLAS's nvjet kernels reach ~530-600 TF/s on the K=1024
shapes of the joint blocks (qkv 1024->3072, MLP up 1024->4096 + GELU), against ~680-700 TF/s for
quack's sm90 warp-specialized ping-pong kernel at the same power. Plain GEMMs are bitwise equal
to cuBLAS (both accumulate in FP32 over the same K order per output tile); the GELU epilogue
differs from cuBLASLt's only at BF16 rounding level.

`ENABLED` = False, or any failure, falls back to the cuBLAS expression.
"""
import torch

ENABLED = True
_OK = None


def available() -> bool:
    global _OK
    if _OK is None:
        try:
            import quack.gemm_interface  # noqa: F401

            _OK = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
        except Exception:
            _OK = False
    return ENABLED and _OK


def up_gelu(n2, w0, b0):
    """GELU-tanh(n2 @ w0.T + b0) in BF16 (n2 [M, K] BF16, w0 [N, K] BF16, b0 [N] BF16)."""
    from quack.gemm_interface import gemm_act

    return gemm_act(n2, w0.t(), bias=b0, activation="gelu_tanh_approx", store_preact=False, tuned=False)[1]


def linear(x, w, b):
    """x @ w.T + b in BF16 (x [M, K], w [N, K], b [N] or None)."""
    from quack.gemm_interface import gemm

    return gemm(x, w.t(), bias=b, tuned=False)
