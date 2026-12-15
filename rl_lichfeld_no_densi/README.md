# Training without densification in LichtFeld Studio

This directory reproduces the *Train* ablation in the paper's
*Integration with LichtFeld Studio* section. Both runs disable densification
and pruning from initialization and optimize the same 182,686 Gaussians
for 30,000 iterations. We compare native learning rates with RLLR on
38 held-out views. The [four-scene comparison](../rl_lichtfeld/README.md)
uses native refinement and a separate build.

| Train, 30,000 steps | Gaussians | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native learning rates | 182,686 | 19.659559 | 0.790796 | 0.261485 |
| RLLR | 182,686 | 20.655577 | 0.795143 | 0.257152 |

RLLR improves final PSNR by **0.996018 dB** in this comparison. The values
come from the [archived paired run](reference/result.json) and its
[control](reference/no_rllr.csv) and [RLLR](reference/rllr.csv) evaluations.
GPU execution can cause variation between runs.

## What is held fixed

Both [configurations](configs/) use the same patched executable. Setting
`start_refine = stop_refine = 0` disables native MRNF refinement from the
start. The `mrnf` strategy still updates the Gaussian parameters. The
`max_cap` of 1,000,000 is never reached. The separate flag
`rlgs.densification = false` disables RLDS in both runs.

1. RLLR uses the native step schedule, shared candidate noise, the identity
   candidate and a 20-step horizon. It sets aside two training cameras for
   rewards and rotates the pair every 1,000 iterations.
2. The control disables RLLR and uses native noise. It replays the schedule
   **from that invocation** to exclude the same cameras. The runner compares
   the accepted training views at every iteration. The archived reference
   matched on all 30,000 steps.
3. Every eighth camera belongs to the fixed test split. The 38 test views
   are excluded from both training and reward selection.

The [source patch](patches/final_v6_norefine.patch) applies to
[LichtFeld Studio `02822861`](https://github.com/MrNeRF/LichtFeld-Studio/commit/02822861a74f4c2dc18b56bb8d894305c8e73cce).
It implements ordered camera loading, RLLR candidate selection and
replay of the held-out camera schedule in the control. Setup verifies
the patched source tree and builds both runs' shared executable in an
isolated directory.

## Reproduction

From the repository root, verify the archived metrics without CUDA or data.

```bash
python3 rl_lichfeld_no_densi/reproduce.py --verify-reference
```

For training, use Linux x86-64, Python 3.10+, Git, CMake 3.30+, Ninja, GCC
and G++ 14, an NVIDIA GPU and the
[upstream system dependencies](https://github.com/MrNeRF/LichtFeld-Studio/blob/02822861a74f4c2dc18b56bb8d894305c8e73cce/docs/building_and_distribution.md).
We tested with CUDA 13.2 and a bootstrapped
[vcpkg checkout](https://github.com/microsoft/vcpkg/tree/9eec002df1cd109f8f104cd966a763daf9751489).
Set `VCPKG_ROOT` to its absolute path. If you need vcpkg, run the following commands in a fresh directory.

```bash
git clone https://github.com/microsoft/vcpkg.git vcpkg
git -C vcpkg checkout --detach 9eec002df1cd109f8f104cd966a763daf9751489
bash vcpkg/bootstrap-vcpkg.sh -disableMetrics
export VCPKG_ROOT="$(pwd)/vcpkg"
```

Return to the RLGS repository root. Setup fetches the pinned upstream
commit and its libvterm submodule. Set `LFS_UPSTREAM_SOURCE` to a local
upstream clone to reuse its Git objects.

```bash
bash rl_lichfeld_no_densi/setup.sh
```

Extract the Train scene from the official
[Tanks and Temples archive](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip).
Pass the directory containing `images/` and `sparse/0/`. The runner checks
the image names and sparse file hashes. If the initialization PLY is absent,
it creates a verified copy in the run directory. Supply the
[official LPIPS weights](https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-lpips-v1/lpips-vgg16-v0.1.lfw)
via `--lpips-weights` or place them at
`~/.lichtfeld/onnx/lpips-vgg16-v0.1.lfw`.

```bash
# Check the full pairing procedure across a reward refresh in 1,200 steps.
python3 rl_lichfeld_no_densi/reproduce.py --data /path/to/train --smoke

# Reproduce the 30,000-step comparison.
python3 rl_lichfeld_no_densi/reproduce.py --data /path/to/train
```

Each invocation creates a new run under `rl_lichfeld_no_densi/output/`.
Use `--output DIR` to change this location. The runner writes separate
configuration files, commands, logs and native evaluations for each arm.
It writes `comparison.json` only after checking the view sequence, test
split, fixed point count, policy events and absence of refinement.
Use `LFS_NOREFINE_WORK` for a different build location in both commands,
or pass `--binary` to select a matching build. Keep the shared libraries
and resources in that executable's build directory. The runner sets
`LD_LIBRARY_PATH` to the executable's directory.

The patch is distributed under the upstream [GPL-3.0-or-later license](LICENSE)
with the [LichtFeld exception](LICENSE-EXCEPTION.txt) and
[third-party notices](THIRD_PARTY_LICENSES.md).
