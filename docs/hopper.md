# Idol and Idol-Turbo on Hopper

Follow the [installation and weight instructions](../README.md#installation),
including Idol SDK `956439f` and the DINOv3 encoder conversion. Add the optional
packages in `requirements-hopper.txt` to a CUDA-enabled PyTorch environment.
Keep the Triton build that matches your PyTorch installation. The low-level
FA4 and Quack APIs are version-sensitive. Tested on GH200 (sm_90), Python 3.12,
PyTorch 2.15.0a0 (NVIDIA 26.10), CUDA 13.4 and Triton 3.8. Avocado was used
for optimization; the inference backend runs independently.

```bash
python scripts/sample.py --ckpt weights/budget3d_idol.safetensors --image photo.jpg \
    --hopper --budget 0.5 --out photo.ply --benchmark-runs 3
python scripts/sample.py --ckpt weights/budget3d_idol_turbo.safetensors --turbo \
    --image photo.jpg --hopper --budget 0.5 --out photo_turbo.ply
```

The runner loads one released checkpoint. Idol uses 50 steps and CFG 3 by
default, refreshing its adaptive octree at steps 0 and 5. Turbo uses five
guidance-free steps with per-step refresh and premerged phase-specific LoRA
weights. Pass the full Budget3D release to `--ckpt`. Turbo also needs the
matching Idol-Turbo adapter (`--lora` or automatic download). A LoRA file
alone is rejected as an incomplete checkpoint. The fixed Sobol positions
are loaded from Idol when omitted by the release.
Budgets are fractions in [1/16, 1]. Use `--fast` separately for the standard
compiled path. Use the standard sampler for training checkpoints.

`from budget3d.fast import Budget3DRunner` exposes
`Budget3DRunner(ckpt, weights_dir, turbo=False)`. Call
`runner.sample(cond, budget=0.5, pooled=True)` with an Idol conditioning
TensorDict to share tokens across a batch of Idol inputs. Turbo supports fixed
budgets. The result is `(latent, camera, layout)` for the original decoder.
Use a dedicated process per GPU: compilation, TF32 and Idol attention settings
are process-wide, and graph buffers are reused. The backend uses stock FA4
softmax. It does not patch the installed attention library.

## Verification

Run `python tests/test_pooled_octree.py` on CPU to verify coverage and allocation.
`python tests/test_hopper.py --ckpt weights/budget3d_idol.safetensors --benchmark-runs 3`
compares one step with the original sampler using synthetic features, then times
the full denoising loop. Pass the Turbo checkpoint and `--turbo` for Turbo.
BF16 and kernel reduction order can change predictions. This check does not
exercise the image encoder, Gaussian decoder or rendering quality.

`--benchmark-runs N` discards one sampler call, synchronizes CUDA at each
boundary and prints median wall time per object plus peak PyTorch allocation.
It excludes encoder, decoder, file I/O and initial compilation. Use an idle GPU.

With `tests/test_hopper.py`, batch 1, 50% budget and three timed calls on GH200:

| Model | Steps | s/object | Peak GiB | One-step latent relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Idol | 50 | 1.7650 | 2.41 | 0.01093 |
| Idol-Turbo | 5 | 0.1327 | 4.54 | 0.00376 |

These timings use synthetic features and the released weights. Real-image
throughput depends on the input and batch composition.
