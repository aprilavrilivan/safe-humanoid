#!/usr/bin/env python3
"""Run one checkpoint on selected scenarios in separate Isaac Sim processes."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.experiments import validate_evaluation_artifacts  # noqa: E402
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--scenarios", nargs="+",
    choices=("nominal", "aggressive", "abrupt", "push_recovery"),
    default=("nominal", "aggressive", "abrupt", "push_recovery"),
    help="evaluation scenarios; defaults to all four",
)
parser.add_argument(
    "--no-physics-trace", action="store_true",
    help="collect policy-rate time cost only; permits larger calibration cohorts",
)
parser.add_argument(
    "--action-projection",
    choices=(
        "training", "off", "position", "position_target_rate",
        "position_target_rate_torque",
    ),
    default="training",
)
parser.add_argument("--output-root", type=Path, default=None)
parser.add_argument(
    "--resume", action="store_true",
    help="skip complete scenarios and preserve/restart incomplete scenario directories",
)
parser.add_argument(
    "--video-scenarios", nargs="*",
    choices=("nominal", "aggressive", "abrupt", "push_recovery"),
    default=(),
    help="record one short video only for the selected scenarios",
)
parser.add_argument("--video-length", type=int, default=500)
parser.add_argument(
    "--wandb", action="store_true",
    help="append four summaries to the training W&B run",
)
args = parser.parse_args()
if (
    args.num_envs <= 0 or args.episodes <= 0 or args.video_length <= 0
    or (not args.no_physics_trace and args.num_envs > 8)
    or (args.video_scenarios and args.num_envs > 8)
):
    parser.error(
        "positive values are required; physics trace/video cohorts are capped at 8 environments"
    )
checkpoint = args.checkpoint.expanduser().resolve()
if not checkpoint.is_file():
    parser.error(f"checkpoint does not exist: {checkpoint}")

output_root = args.output_root or ROOT / "outputs" / "evaluation" / datetime.now().strftime(
    "%Y-%m-%d_%H-%M-%S-%f"
)
if output_root.exists() and not args.resume:
    parser.error(f"output root already exists: {output_root}")
output_root.mkdir(parents=True, exist_ok=args.resume)
run_dirs = []
for scenario in args.scenarios:
    run_dir = output_root / scenario
    complete, reason = validate_evaluation_artifacts(
        run_dir,
        checkpoint=checkpoint,
        num_envs=args.num_envs,
        episodes_per_env=args.episodes,
        require_safety=not args.no_physics_trace,
        require_video=scenario in args.video_scenarios,
    )
    if args.resume and complete:
        print(f"[SKIP] completed scenario: {run_dir}")
        run_dirs.append(run_dir)
        continue
    if args.resume and run_dir.exists():
        suffix = 1
        preserved = output_root / f"{scenario}.incomplete-{suffix}"
        while preserved.exists():
            suffix += 1
            preserved = output_root / f"{scenario}.incomplete-{suffix}"
        shutil.move(str(run_dir), str(preserved))
        print(f"[KEEP] moved incomplete evaluation ({reason}) to {preserved}")
    command = [
        sys.executable, str(ROOT / "scripts" / "evaluate.py"),
        "--checkpoint", str(checkpoint), "--scenario", scenario,
        "--num-envs", str(args.num_envs), "--episodes", str(args.episodes),
        "--seed", str(args.seed), "--output-dir", str(run_dir),
        "--action-projection", args.action_projection,
    ]
    if args.no_physics_trace:
        command.append("--no-physics-trace")
    if scenario in args.video_scenarios:
        command.extend(("--video", "--video-length", str(args.video_length)))
    if args.wandb:
        command.append("--wandb")
    subprocess.run(command, cwd=ROOT, check=True)
    complete, reason = validate_evaluation_artifacts(
        run_dir,
        checkpoint=checkpoint,
        num_envs=args.num_envs,
        episodes_per_env=args.episodes,
        require_safety=not args.no_physics_trace,
        require_video=scenario in args.video_scenarios,
    )
    if not complete:
        raise RuntimeError(f"evaluation artifacts failed validation ({reason}): {run_dir}")
    run_dirs.append(run_dir)

comparison = output_root / "comparison.csv"
subprocess.run([
    sys.executable, str(ROOT / "scripts" / "report.py"),
    *(str(run_dir) for run_dir in run_dirs),
    "--output", str(comparison),
], cwd=ROOT, check=True)
print(f"[PASS] Scenario comparison ({len(run_dirs)}): {output_root}")
