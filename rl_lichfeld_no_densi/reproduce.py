"""Compare native learning rates and RLLR on Train without densification or pruning."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
ARMS = ("rllr", "no_rllr")  # The control replays the splits recorded by the first run.
STEPS = 30_000
POINTS = 182_686
IMAGES = [f"{i:05d}.jpg" for i in range(1, 302)]
TEST = set(IMAGES[::8])
TRAIN = set(IMAGES) - TEST
CAMERA = re.compile(r"Train native accepted view (\d+) (.*)$")
REFINE = re.compile(r"MRNF::refine took|MRNF: split \d+ splats at iter|MRNF: added \d+ blob seeds")
HASHES = {
    "cameras.bin": "25d6f6bc51d126c680a5f5598bae17722d9b29030eb0b9b0b242406f508b9cc0",
    "images.bin": "14e48a5bd9afc87ce7f46fbf093852a4ff2185b4b24d79bdcd3ad58db7a101e0",
    "points3D.bin": "e54fc1d534ed7cc248442dbb567de1094ecca5c28c61a8c96986cc95766d706f",
    "points3D.ply": "e470d2486b52265b5f77d90a226c4daa3f87e3ee5312173773597ad72b6b6b37",
}
WEIGHTS_SHA = "ea2f01796fbcf9950f9454f19b42e45568f166d879ec141ec100b9897a8cc769"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_file(path, digest):
    check(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
          f"Missing or unexpected file: {path}")


def prepare_data(scene, run):
    """Recreate the reference initialization PLY if the COLMAP export lacks it."""
    image_dir = scene / "images"
    names = sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    check(names == IMAGES, "Expected the official 301 Train photographs")
    sparse = scene / "sparse/0"
    for name, digest in HASHES.items():
        if name != "points3D.ply":
            verify_file(sparse / name, digest)
    if (sparse / "points3D.ply").exists():
        verify_file(sparse / "points3D.ply", HASHES["points3D.ply"])
        return scene

    # Keep the input read-only. Match the 3DGS binary PLY layout including zero normals.
    cache = run / "train"
    target = cache / "sparse/0"
    target.mkdir(parents=True)
    (cache / "images").symlink_to(image_dir, target_is_directory=True)
    for path in sparse.glob("*.bin"):
        (target / path.name).symlink_to(path)
    point = struct.Struct("<QdddBBBdQ")
    with (sparse / "points3D.bin").open("rb") as src, (target / "points3D.ply").open("xb") as dst:
        count, = struct.unpack("<Q", src.read(8))
        check(count == POINTS, "Unexpected COLMAP point count")
        header = f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
        header += "".join(f"property float {k}\n" for k in ("x", "y", "z", "nx", "ny", "nz"))
        header += "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        dst.write(header.encode("ascii"))
        for _ in range(count):
            _, x, y, z, r, g, b, _, tracks = point.unpack(src.read(point.size))
            dst.write(struct.pack("<ffffffBBB", x, y, z, 0, 0, 0, r, g, b))
            src.seek(8 * tracks, 1)
    verify_file(target / "points3D.ply", HASHES["points3D.ply"])
    return cache


def validate_config(cfg, active, steps):
    rl = cfg["rlgs"]
    check(cfg["iterations"] == steps and cfg["strategy"] == "mrnf"
          and cfg["start_refine"] == cfg["stop_refine"] == 0
          and cfg["refine_every"] == 200 and not rl["densification"], "Topology must be fixed")
    check(rl["enable"] is active and rl["lr"] is active
          and rl["noise_mode"] == ("shared_standard_noise" if active else "native_common_rng")
          and rl["base_lr_schedule"] == "native_step" and rl["reward_views"] == 2
          and rl["reward_refresh_interval"] == 1000 and rl["cutover_iteration"] == 0,
          "Unexpected RLLR settings")


def configs(smoke):
    pair = {arm: load(ROOT / "configs" / f"{arm}.json") for arm in ARMS}
    for arm, cfg in pair.items():
        validate_config(cfg, arm == "rllr", STEPS)
        if smoke:
            cfg.update(iterations=1200, eval_steps=[399, 400, 420, 999, 1001, 1200], save_steps=[1200])
            for key in ("means_lr", "scaling_lr"):
                end = key + "_end"
                cfg[end] = cfg[key] * (cfg[end] / cfg[key]) ** (1200 / STEPS)
    rl = pair["rllr"]
    control = {**rl["rlgs"], "enable": False, "lr": False, "noise_mode": "native_common_rng"}
    check(pair["no_rllr"] == {**rl, "rlgs": control}, "The two arms differ outside the RLLR switch")
    return pair


def metrics(path, cfg):
    scores = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            i = int(row["iteration"])
            check(int(row["num_gaussians"]) == POINTS, f"Point count changed at step {i}")
            values = {key: float(row[key]) for key in ("psnr", "ssim", "lpips")}
            check(all(map(math.isfinite, values.values())) and values["lpips"] >= 0,
                  f"Invalid metrics at step {i}")
            # A committed window can also trigger a final evaluation at the same step.
            check(i not in scores or scores[i] == values, f"Conflicting metrics at step {i}")
            scores[i] = values
    check(set(scores) == set(cfg["eval_steps"]), f"Incomplete evaluation in {path}")
    return scores


def verify_splits(splits, steps):
    check(set(splits) == {str(i) for i in range(1, steps + 1, 1000)}, "Missing reward splits")
    for views in splits.values():
        check(len(views) == len(set(views)) == 2 and set(views) <= TRAIN, "Invalid reward views")


def verify_reference():
    ref = ROOT / "reference"
    result = load(ref / "result.json")
    verify_splits(load(ref / "reward_splits.json"), STEPS)
    check(result["identical_training_views"] == STEPS, "Training views differ")
    for arm, cfg in configs(False).items():
        audit = result[arm]
        check(audit["gaussians"] == POINTS and audit["steps"] == STEPS
              and audit["refine_steps"] == 0 and audit["holdout_splits"] == 30, arm)
        scores = metrics(ref / f"{arm}.csv", cfg)
        for step, values in scores.items():
            check(result["psnr"][str(step)][arm] == values["psnr"], f"Mismatch at step {step}")
        print(arm, scores[STEPS])
    last = result["psnr"][str(STEPS)]
    check(math.isclose(last["rllr"] - last["no_rllr"], last["delta_db"])
          and math.isclose(last["delta_db"], 0.996018), "Unexpected reference delta")
    print(f"Archived Train pair verified: {last['delta_db']:+.6f} dB")


def audit_policy(events, steps):
    views, splits = [], {}
    last = windows = sampled = 0
    held = []
    with events.open() as stream:
        setup = json.loads(next(stream))
        check(setup["reward_view_source"] == "rotating_train_split" and setup["reward_view_count"] == 2
              and setup["commit_lr_windows"] and setup["identity_gate"] and not setup["force_identity_lr"]
              and setup["base_lr_schedule"] == "native_step" and not setup["rl_densification"]
              and setup["cutover_iteration"] == 0, "Wrong policy mode")
        for line in stream:
            event = json.loads(line)
            kind = event["event"]
            if kind == "reward_split":
                step = event["iteration"]
                check(step == len(views) + 1 == 1000 * len(splits) + 1, "Mistimed split")
                held = splits[str(step)] = event["views"]
            elif kind == "real_view":
                check(event["iteration"] == len(views) + 1 and event["view"] in TRAIN
                      and event["view"] not in held and event["model_rows"] == POINTS
                      and not event["prepared_refinement"], "Invalid view or topology change")
                views.append(event["view"])
            elif kind == "lr_window_committed":
                check(event["iteration"] == last + 1 and event["last_iteration"] == len(views)
                      and not event["refine_steps"] and event["real_steps_replayed"] == 0,
                      "Incomplete LR window or refinement detected")
                last = event["last_iteration"]
                windows += 1
                sampled += event["candidate"] >= 0
            elif kind in {"selected_ds", "ds_candidate"}:
                raise ValueError("Unexpected densification search")
    check(last == len(views) == steps and sampled > 0, "Incomplete RLLR run")
    verify_splits(splits, steps)
    return views, splits, {"windows": windows, "sampled_winners": sampled}


def audit_log(path):
    views = []
    with path.open() as stream:
        for line in stream:
            check(not REFINE.search(line), f"Unexpected refinement: {line.rstrip()}")
            if match := CAMERA.search(line):
                check(int(match[1]) == len(views) + 1, "Out-of-order native camera")
                views.append(match[2])
    return views


def run_pair(args, pair):
    work = Path(os.getenv("LFS_NOREFINE_WORK", ROOT / ".work")).resolve()
    binary = (args.binary or work / "lf/build-linux-release/LichtFeld-Studio").resolve()
    check(binary.is_file() and os.access(binary, os.X_OK), f"Run setup.sh first. Missing {binary}")
    weights = args.lpips_weights.resolve()
    verify_file(weights, WEIGHTS_SHA)
    args.output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="train-", dir=args.output.resolve()))
    print(f"Outputs: {run}", flush=True)
    scene = prepare_data(args.data.resolve(), run)
    schedule = run / "rllr/reward_splits.json"
    steps = pair["rllr"]["iterations"]
    results = {}
    for arm, cfg in pair.items():
        active = arm == "rllr"
        directory = run / arm
        directory.mkdir()
        output = directory / "output"
        save(directory / "config.json", cfg)
        command = [str(binary), "--headless", "--train", "--no-download", "-d", str(scene),
                   "-o", str(output), "--config", str(directory / "config.json"),
                   "--test-every", "8", "--log-level", "debug"]
        overrides = {
            "LFS_EXPOSURE_GRID_FADE": "0", "LFS_MRNF_EXCHANGE_CAP_10K": "0",
            "LFS_RLGS_CUTOVER_ALL_LR_RAMP": "0", "LFS_RLGS_COMMIT_LR_WINNER": str(int(active)),
            "LFS_RLGS_FIXED_TEST_REWARDS": "0", "LFS_RLGS_ORDERED_TRAIN_VIEWS": "1",
            "LFS_RLGS_FORCE_IDENTITY": "0", "LFS_LPIPS_WEIGHTS": str(weights),
            "LD_LIBRARY_PATH": str(binary.parent),
        }
        if not active:
            overrides["LFS_RLGS_NATIVE_HOLDOUT_SCHEDULE"] = str(schedule)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LFS_") and k != "LD_PRELOAD"}
        env.update(overrides)
        save(directory / "command.json", {"command": command, "env": overrides})
        log_path = directory / "train.log"
        print(f"Running {arm} for {steps} steps. Log: {log_path}", flush=True)
        with log_path.open("x") as log:
            subprocess.run(command, cwd=binary.parent, env=env, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = load(output / "training_config.json")
        validate_config(actual["optimization"], active, steps)
        check(actual["dataset"]["test_every"] == 8 and set(load(output / "per_image_metrics.json")) == TEST,
              "Expected the same 38 held-out Train cameras")
        native_views = audit_log(log_path)
        events = output / "rlgs_events.jsonl"
        if active:
            policy_views, splits, audit = audit_policy(events, steps)
            save(schedule, splits)
        else:
            check(not events.exists(), "The control unexpectedly emitted RLGS events")
            check(native_views == policy_views, "Accepted training views differ between arms")
        results[arm] = metrics(output / "metrics.csv", cfg)[steps]
        print(arm, results[arm], flush=True)
    delta = results["rllr"]["psnr"] - results["no_rllr"]["psnr"]
    save(run / "comparison.json", {**results, "delta_db": delta, "gaussians": POINTS,
                                    "refine_steps": 0, "identical_training_views": steps,
                                    "holdout_splits": len(splits), **audit})
    print(f"Train ({steps} steps, {POINTS} Gaussians), RLLR gain: {delta:+.6f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-reference", action="store_true", help="check archived results without a GPU")
    mode.add_argument("--data", type=Path, help="Train scene with images/ and sparse/0/")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--binary", type=Path, help="override the setup.sh executable")
    parser.add_argument("--lpips-weights", type=Path,
                        default=Path.home() / ".lichtfeld/onnx/lpips-vgg16-v0.1.lfw")
    parser.add_argument("--smoke", action="store_true", help="shorten both runs to 1,200 steps")
    args = parser.parse_args()
    if args.verify_reference:
        verify_reference()
    else:
        run_pair(args, configs(args.smoke))


if __name__ == "__main__":
    main()
