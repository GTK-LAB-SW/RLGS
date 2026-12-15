# RLGS on LichtFeld Studio

This recipe reproduces the 20-iteration configuration in *Integration with
LichtFeld Studio*. It builds the original LichtFeld Studio at
[`02822861`](https://github.com/MrNeRF/LichtFeld-Studio/commit/02822861a74f4c2dc18b56bb8d894305c8e73cce)
and a second executable with the [RLGS source patch](patches/finalv8_fast.patch).
The patch includes the C++ policy and CUDA split-geometry and rotation
updates. Each run trains for 30,000 iterations with a cap of one million
Gaussians and evaluates every eighth camera as a held-out view.

For the separate Train experiment with densification and pruning disabled,
see [Training without densification](../rl_lichfeld_no_densi/README.md).

## Setup

Use x86-64 Linux with an NVIDIA GPU, the NVIDIA driver, CUDA Toolkit 12.8 or
later, GCC and G++ 14 or later, CMake 3.30 or later, Ninja, Git, and Python
3.10 or later. The paper's runs used CUDA 13.2 and an RTX 4080 SUPER. Install
the system development packages from
[LichtFeld Studio's pinned build instructions](https://github.com/MrNeRF/LichtFeld-Studio/blob/02822861a74f4c2dc18b56bb8d894305c8e73cce/docs/building_and_distribution.md).
The native build uses GTK and SDL development libraries even for headless
training. The script bootstraps the pinned vcpkg checkout into the working
directory when `VCPKG_ROOT` is unset.

From the repository root, build and run Train and Truck:

```bash
bash rl_lichtfeld/reproduce_tnt.sh \
    --data-root ./data \
    --output-root ./output/rl_lichtfeld
```

Use `--scene all` to run all four paper scenes, or `--scene train`,
`truck`, `playroom` or `drjohnson` for one scene. The launcher runs the
original and RLGS configurations sequentially on the selected GPU. Set
`CUDA_VISIBLE_DEVICES` to select a GPU on a multi-GPU host.

To build separately or inspect the training commands:

```bash
bash rl_lichtfeld/setup.sh --work-dir ./lichtfeld-builds --jobs 4
bash rl_lichtfeld/reproduce_tnt.sh --work-dir ./lichtfeld-builds \
    --skip-build --scene all --dry-run
```

The data helper can reuse the original COLMAP scenes under `--data-root`
or download the official `tandt_db.zip`. Use `--archive` for a local copy.
It verifies the archive checksum and the sparse models against the paper
inputs. If a scene lacks the cached initialization PLY, the helper generates
the verified PLY while leaving existing source scenes intact. The launcher
also verifies the [official VGG16 LPIPS weights](https://github.com/MrNeRF/LichtFeld-Studio/releases/tag/model-lpips-v1).
Use `--lpips-weights` to supply a copy when running offline with prepared data
and executables.

## Outputs and reference results

Each invocation creates a new run directory. The two methods' settings,
logs, saved scenes, and native held-out metrics are saved under
`<run>/<scene>/<method>/`. The paired `comparison.json` records PSNR, SSIM,
LPIPS, model size, and the evaluated cameras. The runner checks the
20-iteration RLLR schedule, 10-step half-resolution rollouts, and split
geometry in the RLGS event log before reporting results.

| Scene | Original PSNR (dB) | RLGS PSNR (dB) | Original SSIM | RLGS SSIM | Original LPIPS | RLGS LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 24.129 | 24.324 | 0.8571 | 0.8593 | 0.1549 | 0.1539 |
| Truck | 26.822 | 26.842 | 0.9010 | 0.9011 | 0.1061 | 0.1069 |
| Playroom | 31.110 | 31.226 | 0.9127 | 0.9137 | 0.2290 | 0.2285 |
| DrJohnson | 30.051 | 30.151 | 0.9113 | 0.9137 | 0.2317 | 0.2298 |

These values are from the archived paper runs. Native MRNF randomness and
differences in GPU and CUDA versions can affect reconstruction metrics.

We tested this recipe with CUDA 13.2. Both native
executables built from fresh checkouts and completed a 1,400-iteration
Truck smoke test with all three metrics. The four 30,000-iteration
records were checked against the archived paper runs.

The LichtFeld derivative is distributed under the upstream
[GPL-3.0-or-later terms](LICENSE) and retains the upstream
[license exception](LICENSE-EXCEPTION.txt) and
[third-party notices](THIRD_PARTY_LICENSES.md).
