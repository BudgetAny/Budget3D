"""Hopper parity and optional timing with released weights and synthetic encoder features."""
import argparse
import sys
from pathlib import Path

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budget3d.benchmark_hopper import measure
from budget3d.fast import Budget3DRunner
from budget3d.fast import model as hopper
from budget3d.models.load import idol_weights_dir, load_budget3d
from budget3d.sampling.sampler import sample
from budget3d.sampling.turbo import sample_turbo


def check_checkpoint_keys():
    # Small stand-in for a Turbo release. Only the frozen Sobol positions come from Idol.
    model = torch.nn.Module()
    model.register_buffer("pos_pe", torch.ones(1))
    model.base = torch.nn.Linear(1, 1)
    model.fast_A = torch.nn.Parameter(torch.ones(1))
    weights = dict(model.named_parameters())
    hopper._load_release_weights(model, weights)
    for bad in ({}, {"fast_A": weights["fast_A"]}, {**weights, "unknown": torch.ones(1)},
                {k: v for k, v in weights.items() if k != "base.bias"}):
        try:
            hopper._load_release_weights(model, bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted an incompatible checkpoint with keys {list(bad)}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", help="also compare a real Hopper forward with the reference")
    parser.add_argument("--turbo", action="store_true")
    parser.add_argument("--lora")
    parser.add_argument("--benchmark-runs", type=int)
    args = parser.parse_args()
    check_checkpoint_keys()
    if not args.ckpt:
        if args.turbo or args.lora or args.benchmark_runs is not None:
            parser.error("GPU checks require --ckpt")
        print("Hopper checkpoint checks passed")
        return
    torch.manual_seed(42)
    cond = TensorDict({f"feature{i}": torch.randn(1, 4101, width, device="cuda")
                       for i, width in enumerate((1280, 128), 1)}, batch_size=1)
    weights = idol_weights_dir()
    model, _ = load_budget3d(args.ckpt, turbo=args.turbo, lora=args.lora, device="cuda", weights_dir=weights)
    reference = sample_turbo if args.turbo else sample
    z, cam, layout = reference(model, cond, budget=0.5, steps=1, seed=42)
    del model
    runner = Budget3DRunner(args.ckpt, weights, turbo=args.turbo, lora=args.lora)
    actual, camera, packed = runner.sample(cond, budget=0.5, steps=1, seed=42)
    assert layout.n_tokens == packed.n_tokens == 4096
    for ref, got in ((z, actual), (cam, camera)):
        error = (got - ref).norm() / ref.norm().clamp_min(1e-6)
        print("relative L2", float(error))
        assert error < 0.1
    if args.benchmark_runs:
        result, camera, _ = measure(lambda: runner.sample(cond, budget=0.5), 1, args.benchmark_runs)
        assert torch.isfinite(result).all() and torch.isfinite(camera).all()


if __name__ == "__main__":
    main()
