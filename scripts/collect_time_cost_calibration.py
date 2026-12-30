#!/usr/bin/env python3
"""Plan or collect clean-PPO transition costs for budget calibration."""

from __future__ import annotations

import argparse
import json
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("name") != (
        "clean_ppo_time_cost_calibration_v1"
    ):
        raise ValueError("unsupported time-cost calibration config")
    collection = payload.get("collection")
    if not isinstance(collection, dict):
        raise ValueError("calibration config has no collection block")
    return payload


def validate_checkpoint(path: Path) -> dict:
    checkpoint = path.expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint}")
    metadata_path = checkpoint.parent / "metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"checkpoint has no training metadata: {checkpoint}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    projection = metadata.get("action_projection") or {}
    if (
        metadata.get("reward_profile") != "clean"
        or metadata.get("safe_rl") is not None
        or projection.get("mode", "off") != "off"
    ):
        raise ValueError(
            f"calibration requires clean PPO trained without action projection: {checkpoint}"
        )
    return metadata


def label(metadata: dict, checkpoint: Path) -> str:
    scenario = metadata.get("scenario", "unknown")
    seed = metadata.get("seed", "unknown")
    return f"{scenario}_clean_ppo_seed{seed}_{checkpoint.stem}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "status"))
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "configs" / "experiments" / "time_cost_calibration.yaml",
    )
    parser.add_argument("--eval-seed", type=int, default=20000)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        checked = [
            (path.expanduser().resolve(), validate_checkpoint(path))
            for path in args.checkpoints
        ]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if len({str(path) for path, _ in checked}) != len(checked) or args.eval_seed < 0:
        parser.error("checkpoints must be unique and evaluation seed must be nonnegative")

    collection = config["collection"]
    num_envs = int(collection["num_envs"])
    episodes = int(collection["episodes_per_env"])
    output_root = args.output_root.expanduser().resolve()
    jobs = []
    for checkpoint, metadata in checked:
        output = output_root / label(metadata, checkpoint)
        command = [
            str(ROOT / ".venv" / "bin" / "python"),
            str(ROOT / "scripts" / "evaluate_all.py"),
            "--checkpoint", str(checkpoint),
            "--output-root", str(output),
            "--num-envs", str(num_envs),
            "--episodes", str(episodes),
            "--seed", str(args.eval_seed),
            "--action-projection", "off",
            "--no-physics-trace",
            "--resume",
        ]
        jobs.append((output, command))

    if args.action == "plan":
        for _, command in jobs:
            print(shlex.join(command))
        print(
            f"[PLAN] {len(jobs)} clean checkpoints × 4 scenarios; "
            f"{num_envs} envs × {episodes} episodes; no files changed"
        )
        return 0
    if args.action == "status":
        complete = 0
        for output, _ in jobs:
            ready = all(
                (output / scenario / "time_cost_trace.csv").is_file()
                and (output / scenario / "frequency_cost_trace.csv").is_file()
                and (output / scenario / "summary.json").is_file()
                for scenario in collection["scenarios"]
            )
            complete += ready
            print(f"[{'DONE' if ready else 'PENDING'}] {output}")
        print(f"[STATUS] {complete}/{len(jobs)} checkpoint cohorts complete")
        return 0 if complete == len(jobs) else 1

    if platform.system() != "Linux" or shutil.which("nvidia-smi") is None:
        parser.error("run requires a Linux NVIDIA GPU host")
    if not (ROOT / ".venv" / "bin" / "python").is_file():
        parser.error("run requires the bootstrapped .venv")
    for output, command in jobs:
        output_root.mkdir(parents=True, exist_ok=True)
        log = output_root / f"{output.name}.console.log"
        with log.open("a", encoding="utf-8") as handle:
            status = subprocess.run(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        print(f"[{status}] {log}")
        if status:
            return status
    report = output_root / "calibration.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "calibrate_time_cost.py"),
            str(output_root),
            "--config", str(args.config),
            "--output", str(report),
        ],
        cwd=ROOT,
        check=True,
    )
    frequency_report = output_root / "frequency_calibration.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "calibrate_frequency_cost.py"),
            str(output_root),
            "--output", str(frequency_report),
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"[PASS] load and HF calibration reports: {report}, {frequency_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
