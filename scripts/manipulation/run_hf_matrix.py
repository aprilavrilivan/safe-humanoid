#!/usr/bin/env python3
"""Unattended Clean PPO -> calibration -> PPO-Lagrangian HF matrix."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "configs" / "experiments" / "manipulation_hf_matrix.yaml"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    num_envs: int
    num_steps_per_env: int
    max_iterations: int


@dataclass(frozen=True)
class Job:
    task: TaskSpec
    method: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.task.name}_{self.method}_seed{self.seed}"


def load_manifest(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    common = {
        "schema_version", "name", "seeds", "methods", "tasks",
        "hf_budget_calibration", "evaluation", "execution", "logger", "notes",
    }
    version = payload.get("schema_version")
    required = common | ({"checkpoint_selection"} if version == 2 else set())
    if set(payload) != required or version not in (1, 2):
        raise ValueError("invalid manipulation matrix manifest")
    if payload["methods"] != ["clean", "ppo_lagrangian_hf"]:
        raise ValueError("matrix must compare exactly Clean PPO and PPO-Lagrangian HF")
    if len(payload["seeds"]) != 3 or len(set(payload["seeds"])) != 3:
        raise ValueError("formal matrix requires exactly three unique seeds")
    expected_tasks = {
        "peg_insertion", "gear_meshing", "nut_threading", "open_drawer", "stack_cube"
    }
    if set(payload["tasks"]) != expected_tasks:
        raise ValueError("formal matrix task set is not the approved five-task set")
    specs = {}
    for name, raw in payload["tasks"].items():
        if set(raw) != {"num_envs", "num_steps_per_env", "max_iterations"}:
            raise ValueError(f"invalid task spec for {name}")
        if any(isinstance(raw[key], bool) or int(raw[key]) <= 0 for key in raw):
            raise ValueError(f"non-positive task budget for {name}")
        specs[name] = TaskSpec(name=name, **raw)
    return payload, specs


def checkpoint(run_dir: Path) -> Path | None:
    found = []
    for path in run_dir.glob("model_*.pt") if run_dir.is_dir() else ():
        try:
            found.append((int(path.stem.rsplit("_", 1)[1]), path))
        except ValueError:
            continue
    return max(found)[1] if found else None


def checkpoints(run_dir: Path) -> list[Path]:
    """Return every periodic checkpoint in learning-iteration order."""

    found = []
    for path in run_dir.glob("model_*.pt") if run_dir.is_dir() else ():
        try:
            found.append((int(path.stem.rsplit("_", 1)[1]), path))
        except ValueError:
            continue
    return [path for _, path in sorted(found)]


def training_complete(run_dir: Path, job: Job) -> bool:
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.is_file() or checkpoint(run_dir) is None:
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        metadata.get("status") == "completed"
        and metadata.get("task") == job.task.name
        and metadata.get("method") == job.method
        and metadata.get("seed") == job.seed
        and metadata.get("max_iterations") == job.task.max_iterations
    )


def preserve_failed(path: Path, attempt: int) -> None:
    if not path.exists():
        return
    target = path.with_name(f"{path.name}.failed-attempt{attempt}-{int(time.time())}")
    shutil.move(str(path), str(target))


def train_command(job: Job, run_dir: Path, budget: float | None, args) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "manipulation" / "train_ppo.py"),
        "--task", job.task.name,
        "--method", job.method,
        "--seed", str(job.seed),
        "--num-envs", str(job.task.num_envs),
        "--num-steps-per-env", str(job.task.num_steps_per_env),
        "--max-iterations", str(job.task.max_iterations),
        "--run-dir", str(run_dir),
        "--logger", args.logger,
        "--headless",
    ]
    if args.factory_asset_dir and job.task.name == "nut_threading":
        command.extend(("--factory-asset-dir", str(args.factory_asset_dir)))
    if budget is not None:
        command.extend(("--hf-budget", f"{budget:.12g}"))
    return command


def evaluation_command(
    job: Job,
    run_dir: Path,
    output_dir: Path,
    cfg: dict,
    checkpoint_path: Path,
    args,
) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "manipulation" / "evaluate_ppo.py"),
        "--run-dir", str(run_dir),
        "--checkpoint", str(checkpoint_path),
        "--output-dir", str(output_dir),
        "--num-envs", str(cfg["num_envs"]),
        "--episodes-per-env", str(cfg["episodes_per_env"]),
        "--eval-seed", str(cfg["eval_seed"]),
        "--headless",
    ]
    if args.factory_asset_dir and job.task.name == "nut_threading":
        command.extend(("--factory-asset-dir", str(args.factory_asset_dir)))
    return command


def run_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n[COMMAND] " + " ".join(command) + "\n")
        handle.flush()
        return subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def run_training_job(job: Job, output_root: Path, budget: float | None, manifest, args) -> dict:
    run_dir = output_root / "train" / job.name
    if training_complete(run_dir, job):
        return {"job": job.name, "status": "skipped-complete", "run_dir": str(run_dir)}
    max_attempts = int(manifest["execution"]["max_attempts"])
    for attempt in range(1, max_attempts + 1):
        preserve_failed(run_dir, attempt)
        status = run_command(
            train_command(job, run_dir, budget, args),
            output_root / "console" / f"{job.name}.attempt{attempt}.log",
        )
        if status == 0 and training_complete(run_dir, job):
            return {"job": job.name, "status": "completed", "attempt": attempt, "run_dir": str(run_dir)}
    return {"job": job.name, "status": "failed", "run_dir": str(run_dir)}


def evaluation_complete(output_dir: Path, job: Job) -> bool:
    path = output_dir / "summary.json"
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("task") == job.task.name and value.get("method") == job.method


def run_evaluation_job(job: Job, output_root: Path, manifest, args) -> dict:
    run_dir = output_root / "train" / job.name
    output_dir = output_root / "evaluation" / job.name
    if evaluation_complete(output_dir, job):
        return {"job": job.name, "status": "skipped-complete", "output_dir": str(output_dir)}
    max_attempts = int(manifest["execution"]["max_attempts"])
    for attempt in range(1, max_attempts + 1):
        preserve_failed(output_dir, attempt)
        status = run_command(
            evaluation_command(
                job,
                run_dir,
                output_dir,
                manifest["evaluation"],
                checkpoint(run_dir),
                args,
            ),
            output_root / "console" / f"evaluate_{job.name}.attempt{attempt}.log",
        )
        if status == 0 and evaluation_complete(output_dir, job):
            return {"job": job.name, "status": "completed", "attempt": attempt, "output_dir": str(output_dir)}
    return {"job": job.name, "status": "failed", "output_dir": str(output_dir)}


def _evaluate_checkpoint(
    job: Job,
    run_dir: Path,
    checkpoint_path: Path,
    output_dir: Path,
    cfg: dict,
    output_root: Path,
    log_label: str,
    manifest: dict,
    args,
) -> bool:
    """Evaluate one immutable checkpoint with automatic retry."""

    if evaluation_complete(output_dir, job):
        return True
    for attempt in range(1, int(manifest["execution"]["max_attempts"]) + 1):
        preserve_failed(output_dir, attempt)
        status = run_command(
            evaluation_command(job, run_dir, output_dir, cfg, checkpoint_path, args),
            output_root / "console" / f"{log_label}.attempt{attempt}.log",
        )
        if status == 0 and evaluation_complete(output_dir, job):
            return True
    return False


def selected_checkpoint(job: Job, output_root: Path) -> Path:
    path = output_root / "selection" / f"{job.name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = Path(payload["checkpoint"])
    if not result.is_file():
        raise FileNotFoundError(f"selected checkpoint disappeared: {result}")
    return result


def run_checkpoint_selection_job(job: Job, output_root: Path, manifest, args) -> dict:
    """Select by task performance on validation data, never heldout data."""

    selection_path = output_root / "selection" / f"{job.name}.json"
    if selection_path.is_file():
        try:
            chosen = selected_checkpoint(job, output_root)
            return {"job": job.name, "status": "skipped-complete", "checkpoint": str(chosen)}
        except (OSError, KeyError, json.JSONDecodeError):
            selection_path.unlink(missing_ok=True)

    run_dir = output_root / "train" / job.name
    candidates = checkpoints(run_dir)
    if not candidates:
        return {"job": job.name, "status": "failed", "error": "no checkpoints"}
    cfg = manifest["checkpoint_selection"]
    rows = []
    for candidate in candidates:
        output_dir = output_root / "validation" / job.name / candidate.stem
        ok = _evaluate_checkpoint(
            job,
            run_dir,
            candidate,
            output_dir,
            cfg,
            output_root,
            f"validate_{job.name}_{candidate.stem}",
            manifest,
            args,
        )
        if not ok:
            return {"job": job.name, "status": "failed", "checkpoint": str(candidate)}
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        rows.append({
            "checkpoint": str(candidate),
            "iteration": int(candidate.stem.rsplit("_", 1)[1]),
            "success_rate": float(summary["success_rate"]),
            "mean_episode_return": float(summary["mean_episode_return"]),
            "mean_hf_cost": float(summary["mean_hf_cost"]),
        })
    chosen = max(rows, key=lambda row: (row["success_rate"], row["mean_episode_return"]))
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(
        json.dumps({
            "schema_version": 1,
            "task": job.task.name,
            "method": job.method,
            "seed": job.seed,
            "criterion": cfg["criterion"],
            "checkpoint": chosen["checkpoint"],
            "candidates": rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"job": job.name, "status": "completed", "checkpoint": chosen["checkpoint"]}


def run_selected_evaluation_job(
    job: Job,
    output_root: Path,
    phase: str,
    cfg: dict,
    manifest: dict,
    args,
) -> dict:
    run_dir = output_root / "train" / job.name
    output_dir = output_root / phase / job.name
    candidate = selected_checkpoint(job, output_root)
    ok = _evaluate_checkpoint(
        job,
        run_dir,
        candidate,
        output_dir,
        cfg,
        output_root,
        f"{phase}_{job.name}",
        manifest,
        args,
    )
    return {
        "job": job.name,
        "status": "completed" if ok else "failed",
        "output_dir": str(output_dir),
        "checkpoint": str(candidate),
    }


def run_parallel(function, jobs: list[Job], parallelism: int, stagger: float, *args):
    results = []
    with ThreadPoolExecutor(max_workers=parallelism) as pool:
        futures = []
        for index, job in enumerate(jobs):
            futures.append(pool.submit(function, job, *args))
            if stagger > 0 and index + 1 < len(jobs):
                time.sleep(stagger)
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps(result), flush=True)
            results.append(result)
    failed = [result["job"] for result in results if result["status"] == "failed"]
    if failed:
        raise RuntimeError("failed jobs after automatic retry: " + ", ".join(sorted(failed)))
    return results


def calibrate_budgets(
    clean_jobs: list[Job], output_root: Path, manifest, *, phase: str = "evaluation"
) -> dict[str, float]:
    rule = manifest["hf_budget_calibration"]
    multiplier = float(rule["multiplier"])
    minimum = float(rule["minimum"])
    budgets = {}
    groups = {}
    for task in sorted({job.task.name for job in clean_jobs}):
        task_jobs = [job for job in clean_jobs if job.task.name == task]
        rows = [
            json.loads(
                (output_root / phase / job.name / "summary.json").read_text(encoding="utf-8")
            )
            for job in task_jobs
        ]
        means = [float(row["mean_hf_cost"]) for row in rows]
        baseline = statistics.mean(means)
        budgets[task] = max(minimum, multiplier * baseline)
        groups[task] = {
            "clean_seed_mean_hf_costs": means,
            "balanced_clean_mean_hf_cost": baseline,
            "selected_budget": budgets[task],
        }
    report = {
        "schema_version": 1,
        "method": rule["source"],
        "multiplier": multiplier,
        "minimum": minimum,
        "groups": groups,
    }
    (output_root / "hf_budget_calibration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return budgets


def aggregate(jobs: list[Job], output_root: Path, budgets: dict[str, float]) -> None:
    rows = []
    for job in jobs:
        summary = json.loads(
            (output_root / "evaluation" / job.name / "summary.json").read_text(encoding="utf-8")
        )
        rows.append({
            "task": job.task.name,
            "method": job.method,
            "seed": job.seed,
            "hf_budget": budgets.get(job.task.name) if job.method == "ppo_lagrangian_hf" else "",
            **{
                key: summary[key]
                for key in (
                    "success_rate", "termination_rate", "timeout_rate",
                    "mean_episode_return", "mean_reward_per_transition",
                    "mean_hf_cost", "torque_rms", "mean_absolute_power", "transitions",
                )
            },
        })
    fields = list(rows[0])
    with (output_root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metrics = (
        "success_rate", "termination_rate", "timeout_rate", "mean_episode_return",
        "mean_reward_per_transition", "mean_hf_cost", "torque_rms", "mean_absolute_power",
    )
    groups = {}
    for task in sorted({row["task"] for row in rows}):
        groups[task] = {}
        for method in ("clean", "ppo_lagrangian_hf"):
            selected = [row for row in rows if row["task"] == task and row["method"] == method]
            groups[task][method] = {
                metric: {
                    "mean": statistics.mean(float(row[metric]) for row in selected),
                    "sample_std": statistics.stdev(float(row[metric]) for row in selected),
                }
                for metric in metrics
            }
    report = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": len(rows),
        "hf_budgets": budgets,
        "groups": groups,
    }
    (output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def update_state(output_root: Path, stage: str, status: str) -> None:
    path = output_root / "pipeline_state.json"
    history = []
    if path.is_file():
        history = json.loads(path.read_text(encoding="utf-8")).get("history", [])
    history.append({"stage": stage, "status": status, "utc": datetime.now(timezone.utc).isoformat()})
    path.write_text(json.dumps({"current_stage": stage, "status": status, "history": history}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--factory-asset-dir", type=Path)
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest, specs = load_manifest(args.manifest.resolve())
    args.logger = manifest["logger"] if args.logger == "tensorboard" else args.logger
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.manifest.resolve(), output_root / "manifest.json")

    clean_jobs = [Job(specs[task], "clean", seed) for task in specs for seed in manifest["seeds"]]
    lag_jobs = [Job(specs[task], "ppo_lagrangian_hf", seed) for task in specs for seed in manifest["seeds"]]
    if args.dry_run:
        print(json.dumps({
            "output_root": str(output_root),
            "train_runs": len(clean_jobs) + len(lag_jobs),
            "evaluation_runs": len(clean_jobs) + len(lag_jobs),
            "jobs": [job.name for job in clean_jobs + lag_jobs],
        }, indent=2))
        return

    execution = manifest["execution"]
    stagger = float(execution["launch_stagger_seconds"])
    try:
        update_state(output_root, "clean_training", "running")
        run_parallel(
            run_training_job, clean_jobs, int(execution["max_parallel_train"]), stagger,
            output_root, None, manifest, args,
        )
        if manifest["schema_version"] == 2:
            update_state(output_root, "clean_checkpoint_selection", "running")
            run_parallel(
                run_checkpoint_selection_job,
                clean_jobs,
                int(execution["max_parallel_eval"]),
                stagger,
                output_root,
                manifest,
                args,
            )
            update_state(output_root, "clean_budget_calibration", "running")
            run_parallel(
                run_selected_evaluation_job,
                clean_jobs,
                int(execution["max_parallel_eval"]),
                stagger,
                output_root,
                "calibration",
                manifest["hf_budget_calibration"],
                manifest,
                args,
            )
            budgets = calibrate_budgets(
                clean_jobs, output_root, manifest, phase="calibration"
            )
        else:
            update_state(output_root, "clean_evaluation", "running")
            run_parallel(
                run_evaluation_job, clean_jobs, int(execution["max_parallel_eval"]), stagger,
                output_root, manifest, args,
            )
            budgets = calibrate_budgets(clean_jobs, output_root, manifest)
        update_state(output_root, "lagrangian_training", "running")
        # Each task gets one independently calibrated Clean-derived target,
        # shared by all three seeds.
        for task in specs:
            selected = [job for job in lag_jobs if job.task.name == task]
            run_parallel(
                run_training_job, selected, int(execution["max_parallel_train"]), stagger,
                output_root, budgets[task], manifest, args,
            )
        if manifest["schema_version"] == 2:
            update_state(output_root, "lagrangian_checkpoint_selection", "running")
            run_parallel(
                run_checkpoint_selection_job,
                lag_jobs,
                int(execution["max_parallel_eval"]),
                stagger,
                output_root,
                manifest,
                args,
            )
            update_state(output_root, "heldout_evaluation", "running")
            run_parallel(
                run_selected_evaluation_job,
                clean_jobs + lag_jobs,
                int(execution["max_parallel_eval"]),
                stagger,
                output_root,
                "evaluation",
                manifest["evaluation"],
                manifest,
                args,
            )
        else:
            update_state(output_root, "lagrangian_evaluation", "running")
            run_parallel(
                run_evaluation_job, lag_jobs, int(execution["max_parallel_eval"]), stagger,
                output_root, manifest, args,
            )
        aggregate(clean_jobs + lag_jobs, output_root, budgets)
        update_state(output_root, "complete", "completed")
    except BaseException:
        update_state(output_root, "failed", "failed")
        raise


if __name__ == "__main__":
    main()
