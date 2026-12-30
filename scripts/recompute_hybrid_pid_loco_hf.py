#!/usr/bin/env python3
"""Re-evaluate saved locomotion checkpoints with the original 25–100 Hz trace protocol.

This script runs evaluation only. It does not train policies or alter the 256-episode
heldout results from the hybrid PID study. The output is a separate 4 x 5 trace
cohort matching the historical locomotion HF table protocol.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "artifacts/remote_exports/hybrid_pid_nine_tasks_20261214"
DEFAULT_OUTPUT = ROOT / "outputs/hybrid_pid_loco_hf_recheck"
ROOT_NAMES = ("hybrid_pid_nine_tasks_v3", "hybrid_pid_nine_tasks_v3_loco_more")
TASKS = ("nominal", "aggressive", "abrupt", "push_recovery")
HF_KEYS = (
    "mean_estimated_torque_high_25_100_power_nm2",
    "mean_joint_speed_high_25_100_power_rad2_s2",
)


def discover(task_filter: str | None, seed_filter: int | None, clean: str) -> list[tuple[str, int, str, Path]]:
    jobs: list[tuple[str, int, str, Path]] = []
    seen: set[tuple[str, int]] = set()
    for root_name in ROOT_NAMES:
        for folder in sorted((EXPORT / root_name).glob("*_seed*")):
            task, seed_text = folder.name.rsplit("_seed", 1)
            if task not in TASKS or not seed_text.isdigit():
                continue
            seed = int(seed_text)
            if (task_filter and task != task_filter) or (seed_filter is not None and seed != seed_filter):
                continue
            if (task, seed) in seen:
                raise ValueError(f"duplicate task/seed: {task}/{seed}")
            seen.add((task, seed))
            hybrid = list((folder / "train").glob("model_*.pt"))
            clean_checkpoint = folder / "clean_reference/model_1499.pt"
            if len(hybrid) != 1 or not clean_checkpoint.is_file():
                raise ValueError(f"expected one selected hybrid and one Clean checkpoint in {folder}")
            jobs.append((task, seed, "hybrid", hybrid[0]))
            if clean == "all" or clean == "seed0" and seed == 0:
                jobs.append((task, seed, "clean", clean_checkpoint))
    expected = 12 if task_filter is None and seed_filter is None else None
    if expected is not None and len(seen) != expected:
        raise ValueError(f"expected 12 locomotion task/seed pairs, found {len(seen)}")
    if not jobs:
        raise ValueError("no checkpoints matched the requested task and seed")
    return jobs


def completed(output: Path) -> bool:
    metadata_path = output / "metadata.json"
    summary_path = output / "summary.json"
    safety_path = output / "safety_summary.json"
    if not all(path.is_file() for path in (metadata_path, summary_path, safety_path)):
        return False
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    safety = json.loads(safety_path.read_text(encoding="utf-8"))
    frequency = safety.get("frequency_aggregate", {})
    return (
        metadata.get("physics_trace_enabled") is True
        and metadata.get("num_envs") == 4
        and metadata.get("episodes_per_env") == 5
        and metadata.get("seed") == 10000
        and all(isinstance(frequency.get(key), (int, float)) for key in HF_KEYS)
    )


def run_one(job: tuple[str, int, str, Path], output_root: Path) -> dict:
    task, seed, method, checkpoint = job
    name = f"{task}_{method}_seed{seed}"
    output = output_root / name
    if completed(output):
        return {"job": name, "status": "cached", "directory": str(output)}
    if output.exists():
        raise FileExistsError(f"incomplete evaluation directory: {output}")
    command = [
        sys.executable, str(ROOT / "scripts/evaluate.py"),
        "--checkpoint", str(checkpoint), "--scenario", task,
        "--num-envs", "4", "--episodes", "5", "--seed", "10000",
        "--output-dir", str(output), "--device", "cuda:0", "--headless",
    ]
    log = output_root / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                 stdout=handle, stderr=subprocess.STDOUT, check=False)
    if process.returncode or not completed(output):
        raise RuntimeError(f"{name} failed with exit {process.returncode}; inspect {log}")
    return {"job": name, "status": "completed", "directory": str(output)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--clean", choices=("none", "seed0", "all"), default="seed0")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 1 <= args.parallel <= 4:
        parser.error("--parallel must be from 1 through 4")
    jobs = discover(args.task, args.seed, args.clean)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {len(jobs)} checkpoints with 4 environments x 5 episodes", flush=True)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {pool.submit(run_one, job, output): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                print(json.dumps(result, sort_keys=True), flush=True)
            except Exception as exc:
                failures.append((job, exc))
                print(f"FAILED {job[0]} seed{job[1]} {job[2]}: {exc}", flush=True)
    print(f"Completed {len(jobs) - len(failures)}/{len(jobs)} jobs", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
