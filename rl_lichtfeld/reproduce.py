"""Train and evaluate the LichtFeld Studio experiment from the RLGS paper."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from prepare_data import prepare_scenes, sha256


ROOT = Path(__file__).resolve().parent
UPSTREAM_COMMIT = "02822861a74f4c2dc18b56bb8d894305c8e73cce"
TEST_VIEWS = {"train": 38, "truck": 32, "playroom": 29, "drjohnson": 33}
METHODS = ("original", "rlgs")
METRICS = ("psnr", "ssim", "lpips")
STEPS = 30_000
CAP = 1_000_000
WEIGHTS_NAME = "lpips-vgg16-v0.1.lfw"
WEIGHTS_URL = (
    "https://github.com/MrNeRF/LichtFeld-Studio/releases/download/model-lpips-v1/"
    + WEIGHTS_NAME
)
WEIGHTS_SHA256 = "ea2f01796fbcf9950f9454f19b42e45568f166d879ec141ec100b9897a8cc769"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def lpips_weights(work, supplied):
    path = supplied.resolve() if supplied else work / "assets" / WEIGHTS_NAME
    if not supplied and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            print(f"Downloading {WEIGHTS_NAME}", flush=True)
            with urlopen(WEIGHTS_URL, timeout=120) as response, temporary.open("wb") as file:
                shutil.copyfileobj(response, file)
            if sha256(temporary) != WEIGHTS_SHA256:
                raise ValueError("The downloaded LPIPS weights failed SHA-256 verification")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256(path) != WEIGHTS_SHA256:
        raise ValueError(f"LPIPS weights do not match the frozen SHA-256: {path}")
    return path


def setup_command(args):
    command = ["bash", str(ROOT / "setup.sh"), "--work-dir", str(args.work_dir)]
    command.extend(("--cuda-arch", args.cuda_arch))
    if args.jobs is not None:
        command.extend(("--jobs", str(args.jobs)))
    return command


def executable(work, method):
    return work / method / "build-linux-release" / "LichtFeld-Studio"


def train_command(binary, dataset, output, config):
    return [
        str(binary), "--headless", "--train", "--no-download",
        "-d", str(dataset), "-o", str(output), "--config", str(config),
        "--test-every", "8", "--log-level", "info",
    ]


def read_metrics(output, scene):
    if (output / "project.licht").stat().st_size == 0:
        raise ValueError(f"Missing trained scene contents: {output / 'project.licht'}")
    with (output / "metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 1 or int(rows[0]["iteration"]) != STEPS:
        raise ValueError(f"Expected a single held-out evaluation at iteration {STEPS}: {output}")
    row = rows[0]
    count = int(row["num_gaussians"])
    if count != CAP:
        raise ValueError(f"{scene} finished with {count:,} Gaussians; expected {CAP:,}")
    metrics = {key: float(row[key]) for key in METRICS}
    if not all(math.isfinite(value) for value in metrics.values()) or metrics["lpips"] < 0:
        raise ValueError(f"Incomplete PSNR, SSIM, or LPIPS evaluation: {output}")
    views = sorted(read_json(output / "per_image_metrics.json"))
    if len(views) != TEST_VIEWS[scene]:
        raise ValueError(f"{scene} evaluated {len(views)} held-out views; expected {TEST_VIEWS[scene]}")
    return {"iterations": STEPS, "gaussians": count, **metrics, "held_out_views": views}


def validate_rlgs_events(path):
    lr_steps = []
    half_resolution = False
    geometry_changed = False
    with path.open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            if event["event"] == "selected_lr":
                contract = (event.get("forecast_steps"), event.get("application_steps"),
                            event.get("identity_evaluated"), event.get("rllr_action"))
                if contract != (10, 20, False, "aniso_rot"):
                    raise ValueError(f"Unexpected 20-step RLLR settings: {event}")
                lr_steps.append(event["iteration"])
            elif event["event"] == "rollout_resolution":
                half_resolution = (
                    event["trial_width"] == event["full_width"] // 2
                    and event["trial_height"] == event["full_height"] // 2
                )
            elif event["event"] == "selected_ds":
                geometry_changed |= abs(event.get("split_geometry_k", 1) - 1) > 1e-5
    if lr_steps != list(range(1, STEPS + 1, 20)) or not half_resolution or not geometry_changed:
        raise ValueError(f"RLLR or split geometry did not follow the paper protocol: {path}")


def run_method(run_dir, work, scene, dataset, method, weights, method_env):
    folder = run_dir / scene / method
    folder.mkdir(parents=True)
    config = folder / "config.json"
    shutil.copyfile(ROOT / "configs" / f"{method}.json", config)
    binary = executable(work, method)
    command = train_command(binary, dataset, folder / "output", config)
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("LFS_") and key not in {"LD_PRELOAD", "LD_LIBRARY_PATH", "OMP_NUM_THREADS"}
    }
    applied_env = {**method_env, "LFS_LPIPS_WEIGHTS": str(weights)}
    environment.update(applied_env)
    write_json(folder / "command.json", {
        "args": command,
        "binary_sha256": sha256(binary),
        "environment": applied_env,
        "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
    })
    log = folder / "train.log"
    print(f"Training {scene} with {method}. Log: {log}", flush=True)
    with log.open("wb") as stream:
        process = subprocess.run(
            command, cwd=folder, env=environment, stdout=stream, stderr=subprocess.STDOUT,
        )
    if process.returncode:
        raise RuntimeError(f"{scene}/{method} exited {process.returncode}. See {log}")
    result = read_metrics(folder / "output", scene)
    events = folder / "output" / "rlgs_events.jsonl"
    if method == "rlgs":
        validate_rlgs_events(events)
    elif events.exists():
        raise ValueError(f"Original LichtFeld baseline unexpectedly ran RLGS: {events}")
    write_json(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("tnt", "all", *TEST_VIEWS), default="tnt",
                        help="tnt runs Train and Truck. all runs the four paper scenes.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("output/rl_lichtfeld"))
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".work")
    parser.add_argument("--archive", type=Path, help="Use an existing official tandt_db.zip")
    parser.add_argument("--lpips-weights", type=Path, help="Use existing official LPIPS weights")
    parser.add_argument("--cuda-arch", default="native", help="Build for the local GPU or specify an SM number")
    parser.add_argument("--jobs", type=int, help="Maximum parallel build jobs")
    parser.add_argument("--skip-build", action="store_true", help="Use both builds already in --work-dir")
    parser.add_argument("--dry-run", action="store_true", help="Print the build and train commands without writing files")
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be a positive integer")
    if args.cuda_arch != "native" and (
        not args.cuda_arch.isascii() or not args.cuda_arch.isdecimal()
        or len(args.cuda_arch) < 2 or args.cuda_arch.startswith("0")
    ):
        parser.error("--cuda-arch must be native or a numeric SM")
    args.work_dir = args.work_dir.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.scene == "all":
        scenes = tuple(TEST_VIEWS)
    elif args.scene == "tnt":
        scenes = ("train", "truck")
    else:
        scenes = (args.scene,)
    if args.dry_run:
        print(json.dumps({
            "upstream_commit": UPSTREAM_COMMIT,
            "build": None if args.skip_build else setup_command(args),
            "training": [
                train_command(
                    executable(args.work_dir, method), args.data_root / scene,
                    args.output_root / "<run>" / scene / method / "output",
                    ROOT / "configs" / f"{method}.json",
                )
                for scene in scenes for method in METHODS
            ],
        }, indent=2))
        return
    if sys.platform != "linux":
        raise RuntimeError("The reproduction entry point requires Linux and an NVIDIA GPU")
    if not args.skip_build:
        subprocess.run(setup_command(args), check=True)
    for method in METHODS:
        binary = executable(args.work_dir, method)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f"Missing {method} executable: {binary}. Run setup.sh first.")
    datasets = prepare_scenes(args.data_root, scenes, args.archive)
    weights = lpips_weights(args.work_dir, args.lpips_weights)
    rlgs_env = read_json(ROOT / "configs" / "rlgs_env.json")
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.output_root))
    print(f"Run outputs: {run_dir}", flush=True)

    comparison = {"upstream_commit": UPSTREAM_COMMIT, "scenes": {}}
    for scene in scenes:
        original = run_method(run_dir, args.work_dir, scene, datasets[scene], "original", weights, {})
        rlgs = run_method(run_dir, args.work_dir, scene, datasets[scene], "rlgs", weights, rlgs_env)
        if original["held_out_views"] != rlgs["held_out_views"]:
            raise ValueError(f"Evaluation view names differ between methods for {scene}")
        gains = {key: round(rlgs[key] - original[key], 6) for key in METRICS}
        comparison["scenes"][scene] = {"original": original, "rlgs": rlgs, "rlgs_minus_original": gains}
        write_json(run_dir / "comparison.json", comparison)
        print(f"{scene}: PSNR {original['psnr']:.3f} → {rlgs['psnr']:.3f} ({gains['psnr']:+.3f} dB)", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"RL-LichtFeld: {error}") from error
