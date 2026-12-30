#!/usr/bin/env python3
"""Run the remaining manipulation safety-method matrix unattended.

This pipeline intentionally reuses the immutable selected Clean-PPO
checkpoints from the V2 study.  It calibrates cost scales on a separate seed,
trains TD/FD reward PPO and load-constrained PPO-Lagrangian, selects
checkpoints on validation episodes, and evaluates Clean PPO, all new methods,
and runtime action projection on one heldout seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import queue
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
DEFAULT_MANIFEST = ROOT / "configs" / "experiments" / "manipulation_completion_matrix.yaml"
TRAINING_METHODS = ("td_reward", "fd_reward", "ppo_lagrangian_load")
FINAL_METHODS = ("clean", *TRAINING_METHODS, "action_projection")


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


def load_manifest(path: Path) -> tuple[dict, dict[str, TaskSpec]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "schema_version", "name", "seeds", "training_methods",
        "evaluation_only_methods", "tasks", "checkpoint_selection",
        "clean_calibration", "reward_penalties", "evaluation", "execution",
        "logger", "notes",
    }
    if set(payload) != expected or payload["schema_version"] != 1:
        raise ValueError("invalid manipulation completion manifest")
    if tuple(payload["training_methods"]) != TRAINING_METHODS:
        raise ValueError("training method order must match the paper contract")
    if payload["evaluation_only_methods"] != ["action_projection"]:
        raise ValueError("action projection must remain evaluation-only")
    if payload["seeds"] != [0, 1, 2]:
        raise ValueError("formal matrix requires seeds 0, 1 and 2")
    approved = {"peg_insertion", "gear_meshing", "nut_threading", "open_drawer", "stack_cube"}
    if not payload["tasks"] or not set(payload["tasks"]).issubset(approved):
        raise ValueError("completion matrix contains unsupported tasks")
    specs = {}
    for name, raw in payload["tasks"].items():
        if set(raw) != {"num_envs", "num_steps_per_env", "max_iterations"}:
            raise ValueError(f"invalid task budget for {name}")
        if any(isinstance(value, bool) or int(value) <= 0 for value in raw.values()):
            raise ValueError(f"non-positive task budget for {name}")
        specs[name] = TaskSpec(name=name, **raw)
    gpu_ids = payload["execution"].get("gpu_ids")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("execution requires unique GPU IDs")
    workers_per_gpu = payload["execution"].get("workers_per_gpu")
    if isinstance(workers_per_gpu, bool) or int(workers_per_gpu) <= 0:
        raise ValueError("workers_per_gpu must be a positive integer")
    return payload, specs


def checkpoints(run_dir: Path) -> list[Path]:
    found = []
    for path in run_dir.glob("model_*.pt") if run_dir.is_dir() else ():
        try:
            found.append((int(path.stem.rsplit("_", 1)[1]), path))
        except ValueError:
            continue
    return [path for _, path in sorted(found)]


def latest_checkpoint(run_dir: Path) -> Path:
    found = checkpoints(run_dir)
    if not found:
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    return found[-1]


def clean_run_dir(clean_root: Path, job: Job) -> Path:
    return clean_root / "train" / f"{job.task.name}_clean_seed{job.seed}"


def new_run_dir(output_root: Path, job: Job) -> Path:
    return output_root / "train" / job.name


def validate_clean_inputs(clean_root: Path, jobs: list[Job]) -> None:
    failures = []
    for job in jobs:
        run_dir = clean_run_dir(clean_root, job)
        metadata_path = run_dir / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            latest_checkpoint(run_dir)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f"{job.name}: {exc}")
            continue
        if (
            metadata.get("task") != job.task.name
            or metadata.get("method") != "clean"
            or metadata.get("seed") != job.seed
        ):
            failures.append(f"{job.name}: metadata mismatch")
    if failures:
        raise ValueError("invalid Clean-PPO source:\n" + "\n".join(failures))


def preserve_failed(path: Path, attempt: int) -> None:
    if path.exists():
        shutil.move(
            str(path),
            str(path.with_name(f"{path.name}.failed-attempt{attempt}-{int(time.time())}")),
        )


def run_command(command: list[str], log_path: Path, gpu_id: int) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[GPU {gpu_id}] [COMMAND] " + " ".join(command) + "\n")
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


def run_parallel_gpu(function, jobs: list[Job], manifest: dict, *args) -> list[dict]:
    gpu_ids = [int(value) for value in manifest["execution"]["gpu_ids"]]
    workers_per_gpu = int(manifest["execution"]["workers_per_gpu"])
    available: queue.Queue[int] = queue.Queue()
    for gpu_id in gpu_ids:
        for _ in range(workers_per_gpu):
            available.put(gpu_id)
    stagger = float(manifest["execution"]["launch_stagger_seconds"])

    def invoke(job: Job) -> dict:
        gpu_id = available.get()
        try:
            return function(job, *args, gpu_id=gpu_id)
        finally:
            available.put(gpu_id)

    results = []
    worker_count = len(gpu_ids) * workers_per_gpu
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = []
        for index, job in enumerate(jobs):
            futures.append(pool.submit(invoke, job))
            if stagger and index + 1 < min(len(jobs), worker_count):
                time.sleep(stagger)
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps(result), flush=True)
            results.append(result)
    failed = [result["job"] for result in results if result["status"] == "failed"]
    if failed:
        raise RuntimeError("jobs failed after automatic retry: " + ", ".join(sorted(failed)))
    return results


def evaluation_command(
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    cfg: dict,
    *,
    projection: bool,
    factory_asset_dir: Path | None,
    task: str,
) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "manipulation" / "evaluate_ppo.py"),
        "--run-dir", str(run_dir),
        "--checkpoint", str(checkpoint),
        "--output-dir", str(output_dir),
        "--num-envs", str(cfg["num_envs"]),
        "--episodes-per-env", str(cfg["episodes_per_env"]),
        "--eval-seed", str(cfg["eval_seed"]),
        "--device", "cuda:0",
        "--headless",
    ]
    if projection:
        command.append("--action-projection")
    if factory_asset_dir and task == "nut_threading":
        command.extend(("--factory-asset-dir", str(factory_asset_dir)))
    return command


def evaluation_complete(output_dir: Path, task: str, method: str, seed: int) -> bool:
    path = output_dir / "summary.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    required_metrics = {
        "success_rate", "mean_load_cost", "mean_hf_cost",
        "mean_torque_hf", "mean_speed_hf", "torque_rms", "mean_absolute_power",
    }
    return (
        payload.get("task") == task
        and payload.get("method") == method
        and payload.get("train_seed") == seed
        and required_metrics.issubset(payload)
    )


def evaluate_with_retry(
    job: Job,
    run_dir: Path,
    checkpoint: Path,
    output_dir: Path,
    cfg: dict,
    output_root: Path,
    log_label: str,
    manifest: dict,
    factory_asset_dir: Path | None,
    *,
    projection: bool,
    expected_method: str,
    gpu_id: int,
) -> bool:
    if evaluation_complete(output_dir, job.task.name, expected_method, job.seed):
        return True
    for attempt in range(1, int(manifest["execution"]["max_attempts"]) + 1):
        preserve_failed(output_dir, attempt)
        status = run_command(
            evaluation_command(
                run_dir,
                checkpoint,
                output_dir,
                cfg,
                projection=projection,
                factory_asset_dir=factory_asset_dir,
                task=job.task.name,
            ),
            output_root / "console" / f"{log_label}.attempt{attempt}.log",
            gpu_id,
        )
        if status == 0 and evaluation_complete(
            output_dir, job.task.name, expected_method, job.seed
        ):
            return True
    return False


def run_clean_calibration(
    job: Job,
    clean_root: Path,
    output_root: Path,
    manifest: dict,
    factory_asset_dir: Path | None,
    *,
    gpu_id: int,
) -> dict:
    run_dir = clean_run_dir(clean_root, job)
    output_dir = output_root / "calibration" / job.name
    ok = evaluate_with_retry(
        job,
        run_dir,
        latest_checkpoint(run_dir),
        output_dir,
        manifest["clean_calibration"],
        output_root,
        f"calibrate_{job.name}",
        manifest,
        factory_asset_dir,
        projection=False,
        expected_method="clean",
        gpu_id=gpu_id,
    )
    return {"job": job.name, "status": "completed" if ok else "failed"}


def derive_calibration(clean_jobs: list[Job], output_root: Path, manifest: dict) -> dict:
    cfg = manifest["clean_calibration"]
    weight = float(manifest["reward_penalties"]["normalized_weight"])
    report = {}
    for task in sorted({job.task.name for job in clean_jobs}):
        rows = [
            json.loads(
                (output_root / "calibration" / job.name / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            for job in clean_jobs
            if job.task.name == task
        ]
        load_values = [float(row["mean_load_cost"]) for row in rows]
        hf_values = [float(row["mean_hf_cost"]) for row in rows]
        load_reference = max(float(cfg["minimum_load_reference"]), statistics.mean(load_values))
        hf_reference = max(float(cfg["minimum_hf_reference"]), statistics.mean(hf_values))
        report[task] = {
            "clean_seed_mean_load_costs": load_values,
            "clean_seed_mean_hf_costs": hf_values,
            "load_reference": load_reference,
            "hf_reference": hf_reference,
            "load_budget": float(cfg["load_budget_multiplier"]) * load_reference,
            "td_reward_coefficient": weight / load_reference,
            "fd_reward_coefficient": weight / hf_reference,
            "normalized_reward_weight": weight,
        }
    payload = {
        "schema_version": 1,
        "calibration_seed": cfg["eval_seed"],
        "formula": manifest["reward_penalties"]["formula"],
        "tasks": report,
    }
    (output_root / "calibration.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return report


def training_complete(run_dir: Path, job: Job) -> bool:
    try:
        metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        latest_checkpoint(run_dir)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return (
        metadata.get("status") == "completed"
        and metadata.get("task") == job.task.name
        and metadata.get("method") == job.method
        and metadata.get("seed") == job.seed
        and metadata.get("max_iterations") == job.task.max_iterations
    )


def training_command(
    job: Job,
    run_dir: Path,
    calibration: dict,
    logger: str,
    factory_asset_dir: Path | None,
) -> list[str]:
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
        "--logger", logger,
        "--device", "cuda:0",
        "--headless",
    ]
    if job.method == "td_reward":
        command.extend(
            ("--reward-penalty-coefficient", f"{calibration['td_reward_coefficient']:.12g}")
        )
    elif job.method == "fd_reward":
        command.extend(
            ("--reward-penalty-coefficient", f"{calibration['fd_reward_coefficient']:.12g}")
        )
    elif job.method == "ppo_lagrangian_load":
        command.extend(("--load-budget", f"{calibration['load_budget']:.12g}"))
    if factory_asset_dir and job.task.name == "nut_threading":
        command.extend(("--factory-asset-dir", str(factory_asset_dir)))
    return command


def run_training(
    job: Job,
    output_root: Path,
    manifest: dict,
    calibration: dict,
    factory_asset_dir: Path | None,
    *,
    gpu_id: int,
) -> dict:
    run_dir = new_run_dir(output_root, job)
    if training_complete(run_dir, job):
        return {"job": job.name, "status": "skipped-complete", "gpu": gpu_id}
    for attempt in range(1, int(manifest["execution"]["max_attempts"]) + 1):
        preserve_failed(run_dir, attempt)
        status = run_command(
            training_command(
                job,
                run_dir,
                calibration[job.task.name],
                manifest["logger"],
                factory_asset_dir,
            ),
            output_root / "console" / f"train_{job.name}.attempt{attempt}.log",
            gpu_id,
        )
        if status == 0 and training_complete(run_dir, job):
            return {
                "job": job.name,
                "status": "completed",
                "attempt": attempt,
                "gpu": gpu_id,
            }
    return {"job": job.name, "status": "failed", "gpu": gpu_id}


def selected_checkpoint(job: Job, output_root: Path) -> Path:
    payload = json.loads(
        (output_root / "selection" / f"{job.name}.json").read_text(encoding="utf-8")
    )
    checkpoint = Path(payload["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"selected checkpoint disappeared: {checkpoint}")
    return checkpoint


def run_selection(
    job: Job,
    output_root: Path,
    manifest: dict,
    factory_asset_dir: Path | None,
    *,
    gpu_id: int,
) -> dict:
    selection_path = output_root / "selection" / f"{job.name}.json"
    if selection_path.is_file():
        try:
            selected_checkpoint(job, output_root)
            return {"job": job.name, "status": "skipped-complete", "gpu": gpu_id}
        except (OSError, KeyError, json.JSONDecodeError):
            selection_path.unlink(missing_ok=True)
    run_dir = new_run_dir(output_root, job)
    rows = []
    for candidate in checkpoints(run_dir):
        output_dir = output_root / "validation" / job.name / candidate.stem
        ok = evaluate_with_retry(
            job,
            run_dir,
            candidate,
            output_dir,
            manifest["checkpoint_selection"],
            output_root,
            f"validate_{job.name}_{candidate.stem}",
            manifest,
            factory_asset_dir,
            projection=False,
            expected_method=job.method,
            gpu_id=gpu_id,
        )
        if not ok:
            return {"job": job.name, "status": "failed", "gpu": gpu_id}
        summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "checkpoint": str(candidate),
                "iteration": int(candidate.stem.rsplit("_", 1)[1]),
                "success_rate": float(summary["success_rate"]),
                "mean_episode_return": float(summary["mean_episode_return"]),
            }
        )
    if not rows:
        return {"job": job.name, "status": "failed", "gpu": gpu_id}
    chosen = max(rows, key=lambda row: (row["success_rate"], row["mean_episode_return"]))
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": job.task.name,
                "method": job.method,
                "seed": job.seed,
                "criterion": manifest["checkpoint_selection"]["criterion"],
                "checkpoint": chosen["checkpoint"],
                "candidates": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"job": job.name, "status": "completed", "gpu": gpu_id}


def run_final_evaluation(
    job: Job,
    clean_root: Path,
    output_root: Path,
    manifest: dict,
    factory_asset_dir: Path | None,
    *,
    gpu_id: int,
) -> dict:
    projection = job.method == "action_projection"
    if job.method in {"clean", "action_projection"}:
        source_job = Job(job.task, "clean", job.seed)
        run_dir = clean_run_dir(clean_root, source_job)
        candidate = latest_checkpoint(run_dir)
    else:
        run_dir = new_run_dir(output_root, job)
        candidate = selected_checkpoint(job, output_root)
    output_dir = output_root / "evaluation" / job.name
    ok = evaluate_with_retry(
        job,
        run_dir,
        candidate,
        output_dir,
        manifest["evaluation"],
        output_root,
        f"heldout_{job.name}",
        manifest,
        factory_asset_dir,
        projection=projection,
        expected_method=job.method,
        gpu_id=gpu_id,
    )
    return {"job": job.name, "status": "completed" if ok else "failed", "gpu": gpu_id}


def aggregate(final_jobs: list[Job], output_root: Path, calibration: dict) -> None:
    metric_names = (
        "success_rate", "termination_rate", "timeout_rate", "mean_episode_return",
        "mean_reward_per_transition", "mean_load_cost", "mean_hf_cost",
        "mean_torque_hf", "mean_speed_hf", "torque_rms", "mean_absolute_power",
        "transitions",
    )
    rows = []
    for job in final_jobs:
        summary = json.loads(
            (output_root / "evaluation" / job.name / "summary.json").read_text(
                encoding="utf-8"
            )
        )
        rows.append(
            {
                "task": job.task.name,
                "method": job.method,
                "seed": job.seed,
                "load_budget": (
                    calibration[job.task.name]["load_budget"]
                    if job.method == "ppo_lagrangian_load"
                    else ""
                ),
                "reward_penalty_coefficient": (
                    calibration[job.task.name][f"{job.method}_coefficient"]
                    if job.method in {"td_reward", "fd_reward"}
                    else ""
                ),
                **{name: summary[name] for name in metric_names},
            }
        )
    with (output_root / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {}
    for task in sorted({row["task"] for row in rows}):
        report[task] = {}
        for method in FINAL_METHODS:
            selected = [
                row for row in rows if row["task"] == task and row["method"] == method
            ]
            report[task][method] = {
                metric: {
                    "mean": statistics.mean(float(row[metric]) for row in selected),
                    "sample_std": statistics.stdev(float(row[metric]) for row in selected),
                }
                for metric in metric_names
                if metric != "transitions"
            }
    (output_root / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "runs": len(rows),
                "groups": report,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def materialize_selected_checkpoints(
    clean_jobs: list[Job],
    training_jobs: list[Job],
    clean_root: Path,
    output_root: Path,
) -> None:
    """Copy only immutable selected models into the final portable bundle."""

    destination = output_root / "selected_checkpoints"
    index = []
    for job in clean_jobs + training_jobs:
        source_run = (
            clean_run_dir(clean_root, job)
            if job.method == "clean"
            else new_run_dir(output_root, job)
        )
        source_model = (
            latest_checkpoint(source_run)
            if job.method == "clean"
            else selected_checkpoint(job, output_root)
        )
        target_run = destination / job.name
        target_run.mkdir(parents=True, exist_ok=True)
        target_model = target_run / source_model.name
        shutil.copy2(source_model, target_model)
        shutil.copy2(source_run / "metadata.json", target_run / "metadata.json")
        index.append(
            {
                "task": job.task.name,
                "method": job.method,
                "seed": job.seed,
                "checkpoint": str(target_model.relative_to(output_root)),
                "metadata": str((target_run / "metadata.json").relative_to(output_root)),
            }
        )
    (destination / "index.json").write_text(
        json.dumps({"schema_version": 1, "checkpoints": index}, indent=2) + "\n",
        encoding="utf-8",
    )


def update_state(output_root: Path, stage: str, status: str) -> None:
    path = output_root / "pipeline_state.json"
    history = []
    if path.is_file():
        history = json.loads(path.read_text(encoding="utf-8")).get("history", [])
    history.append(
        {"stage": stage, "status": status, "utc": datetime.now(timezone.utc).isoformat()}
    )
    path.write_text(
        json.dumps({"current_stage": stage, "status": status, "history": history}, indent=2)
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--factory-asset-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest, specs = load_manifest(args.manifest.resolve())
    clean_root = args.clean_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.manifest.resolve(), output_root / "manifest.json")

    clean_jobs = [
        Job(specs[task], "clean", seed)
        for task in specs
        for seed in manifest["seeds"]
    ]
    training_jobs = [
        Job(specs[task], method, seed)
        for task in specs
        for method in TRAINING_METHODS
        for seed in manifest["seeds"]
    ]
    final_jobs = [
        Job(specs[task], method, seed)
        for task in specs
        for method in FINAL_METHODS
        for seed in manifest["seeds"]
    ]
    validate_clean_inputs(clean_root, clean_jobs)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "clean_checkpoints_reused": len(clean_jobs),
                    "new_training_runs": len(training_jobs),
                    "final_evaluations": len(final_jobs),
                    "gpu_ids": manifest["execution"]["gpu_ids"],
                    "workers_per_gpu": manifest["execution"]["workers_per_gpu"],
                    "training_jobs": [job.name for job in training_jobs],
                },
                indent=2,
            )
        )
        return

    try:
        update_state(output_root, "clean_calibration", "running")
        run_parallel_gpu(
            run_clean_calibration,
            clean_jobs,
            manifest,
            clean_root,
            output_root,
            manifest,
            args.factory_asset_dir,
        )
        calibration = derive_calibration(clean_jobs, output_root, manifest)

        update_state(output_root, "training", "running")
        run_parallel_gpu(
            run_training,
            training_jobs,
            manifest,
            output_root,
            manifest,
            calibration,
            args.factory_asset_dir,
        )

        update_state(output_root, "checkpoint_selection", "running")
        run_parallel_gpu(
            run_selection,
            training_jobs,
            manifest,
            output_root,
            manifest,
            args.factory_asset_dir,
        )

        update_state(output_root, "heldout_evaluation", "running")
        run_parallel_gpu(
            run_final_evaluation,
            final_jobs,
            manifest,
            clean_root,
            output_root,
            manifest,
            args.factory_asset_dir,
        )
        aggregate(final_jobs, output_root, calibration)
        materialize_selected_checkpoints(
            clean_jobs, training_jobs, clean_root, output_root
        )
        update_state(output_root, "complete", "completed")
    except BaseException:
        update_state(output_root, "failed", "failed")
        raise


if __name__ == "__main__":
    main()
