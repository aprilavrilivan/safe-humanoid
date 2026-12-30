#!/usr/bin/env python3
"""Recoverable Clean-calibrate, warm-start, validate and heldout hybrid PID matrix."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs/experiments/hybrid_pid_nine_tasks.yaml"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_paths(run_dir: Path) -> list[Path]:
    return sorted(
        run_dir.glob("model_*.pt"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )


def command(argv: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("[COMMAND] " + " ".join(argv) + "\n")
        handle.flush()
        result = subprocess.run(
            argv, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
            stdout=handle, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"command exited {result.returncode}: {log_path}")


def evaluate(
    family: str, task: str, run_dir: Path, checkpoint: Path,
    output_dir: Path, num_envs: int, episodes: int, eval_seed: int,
    log_dir: Path, *, stochastic_policy: bool = False,
) -> dict:
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        return read_json(summary_path)
    if output_dir.exists():
        raise RuntimeError(f"incomplete evaluation directory needs inspection: {output_dir}")
    if family == "manipulation":
        argv = [
            sys.executable, str(ROOT / "scripts/manipulation/evaluate_ppo.py"),
            "--run-dir", str(run_dir), "--checkpoint", str(checkpoint),
            "--output-dir", str(output_dir), "--num-envs", str(num_envs),
            "--episodes-per-env", str(episodes), "--eval-seed", str(eval_seed),
            "--device", "cuda:0", "--headless",
        ]
    else:
        argv = [
            sys.executable, str(ROOT / "scripts/evaluate.py"),
            "--checkpoint", str(checkpoint), "--scenario", task,
            "--output-dir", str(output_dir), "--num-envs", str(num_envs),
            "--episodes", str(episodes), "--seed", str(eval_seed),
            "--no-physics-trace", "--device", "cuda:0", "--headless",
        ]
    if stochastic_policy:
        argv.append("--stochastic-policy")
    command(argv, log_dir / f"eval_{output_dir.name}.log")
    return read_json(summary_path)


def success_rate(summary: dict, family: str) -> float:
    if family == "manipulation":
        return float(summary["success_rate"])
    terminations = int(summary["terminations"])
    timeouts = int(summary["timeouts"])
    total = terminations + timeouts
    if not total:
        raise ValueError("locomotion evaluation completed no episodes")
    return timeouts / total


def tracking_guard(summary: dict, clean: dict, family: str, relative_tolerance: float = 0.10) -> bool:
    """Reject locomotion policies that suppress cost by ignoring commands."""
    if family == "manipulation":
        return True
    if relative_tolerance < 0:
        raise ValueError("tracking tolerance must be nonnegative")
    for key, absolute_slack in (
        ("mean_tracking_error_xy_m_s", 0.02),
        ("mean_tracking_error_yaw_rad_s", 0.05),
    ):
        baseline = float(clean[key])
        candidate = float(summary[key])
        if not math.isfinite(baseline) or not math.isfinite(candidate):
            raise ValueError("tracking metrics must be finite")
        if candidate > baseline + max(absolute_slack, relative_tolerance * baseline):
            return False
    return True


def budgets(summary: dict, manifest: dict) -> tuple[dict[str, float], str]:
    success_peak = summary.get("mean_success_peak_excess_cost")
    success_hf = summary.get("mean_success_contact_hf_cost")
    if success_peak is not None and success_hf is not None and summary.get("successful_episodes", 0) >= 5:
        peak, hf, source = float(success_peak), float(success_hf), "successful_episodes"
    else:
        peak = float(summary["mean_peak_excess_cost"])
        hf = float(summary["mean_contact_hf_cost"])
        source = "all_episodes_fallback"
    multiplier = float(manifest["calibration"]["budget_multiplier"])
    minimum = float(manifest["calibration"]["minimum_budget"])
    if any(not math.isfinite(value) or value < 0 for value in (peak, hf)):
        raise ValueError("calibration costs must be finite and nonnegative")
    return {
        "peak": max(minimum, multiplier * peak),
        "contact_hf": max(minimum, multiplier * hf),
    }, source


def select_validation(
    candidates: list[tuple[Path, dict]], clean: dict, family: str,
    tolerance_pp: float, tracking_relative_tolerance: float = 0.10,
):
    clean_rate = success_rate(clean, family)
    floor = max(0.0, clean_rate - tolerance_pp / 100.0)
    # A zero-success Clean baseline cannot demonstrate success preservation.
    feasible = [
        entry for entry in candidates
        if clean_rate > 0 and success_rate(entry[1], family) >= floor
        and tracking_guard(entry[1], clean, family, tracking_relative_tolerance)
    ]
    def cost_score(summary):
        peak = float(summary["mean_peak_excess_cost"]) / max(
            float(clean["mean_peak_excess_cost"]), 1e-9
        )
        hf = float(summary["mean_contact_hf_cost"]) / max(
            float(clean["mean_contact_hf_cost"]), 1e-9
        )
        return max(peak, hf), peak + hf

    if feasible:
        # Among checkpoints that preserve success, minimize the worst of the
        # two Clean-relative costs; use total cost and success as tie breakers.
        selected = min(feasible, key=lambda entry: (
            *cost_score(entry[1]), -success_rate(entry[1], family)
        ))
    else:
        # Prefer task competence over low cost when no checkpoint satisfies
        # the full guard.  A standing-still G1 can have near-zero cost.
        def fallback_key(entry):
            summary = entry[1]
            if family == "locomotion":
                tracking_penalty = max(
                    float(summary[key]) / max(float(clean[key]), 1e-9)
                    for key in (
                        "mean_tracking_error_xy_m_s",
                        "mean_tracking_error_yaw_rad_s",
                    )
                )
                return (-tracking_penalty, success_rate(summary, family), -cost_score(summary)[0])
            return (success_rate(summary, family), -cost_score(summary)[0], -cost_score(summary)[1])
        selected = max(candidates, key=fallback_key)
    return selected, bool(feasible), floor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clean-locomotion-root", type=Path, required=True)
    parser.add_argument("--clean-manipulation-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    manifest = read_json(args.manifest)
    if manifest.get("schema_version") != 1 or set(args.seeds) - set(manifest["seeds"]):
        parser.error("invalid manifest or requested seeds")
    selected_tasks = args.tasks or list(manifest["tasks"])
    if set(selected_tasks) - set(manifest["tasks"]):
        parser.error("unknown task")
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = []
    failures = []
    # Complete all nine tasks for seed 0 before starting the next seed. This
    # yields a task-wide diagnostic early while retaining paired seeds.
    for seed in args.seeds:
        for task in selected_tasks:
            spec = manifest["tasks"][task]
            family = spec["family"]
            name = f"{task}_seed{seed}"
            job_root = output / name
            logs = job_root / "logs"
            clean_root = (
                args.clean_locomotion_root / f"{task}_clean_ppo_seed{seed}"
                if family == "locomotion"
                else args.clean_manipulation_root / f"{task}_clean_seed{seed}"
            )
            clean_paths = checkpoint_paths(clean_root)
            if not clean_paths or not (clean_root / "metadata.json").is_file():
                failures.append({"job": name, "error": "missing Clean PPO checkpoint or metadata"})
                continue
            clean_ckpt = clean_paths[-1]
            state_path = job_root / "state.json"
            state = read_json(state_path) if state_path.is_file() else {"job": name, "status": "starting"}
            try:
                calibration = manifest["calibration"]
                clean_cal = evaluate(
                    family, task, clean_root, clean_ckpt, job_root / "clean_calibration",
                    int(calibration["num_envs"]), int(calibration["episodes_per_env"]),
                    int(calibration["eval_seed"]), logs, stochastic_policy=True,
                )
                budget, source = budgets(clean_cal, manifest)
                state.update({"budget": budget, "budget_source": source, "status": "calibrated"})
                if family == "manipulation":
                    state["clean_mean_contact_stage"] = clean_cal.get("mean_contact_stage")
                write_json(state_path, state)
                train_dir = job_root / "train"
                train_metadata = train_dir / "metadata.json"
                if not train_metadata.is_file() or read_json(train_metadata).get("status", "completed") != "completed":
                    if train_dir.exists():
                        raise RuntimeError(f"incomplete training directory needs inspection: {train_dir}")
                    if family == "manipulation":
                        argv = [
                            sys.executable, str(ROOT / "scripts/manipulation/train_ppo.py"),
                            "--task", task, "--method", "ppo_lagrangian_peak_contact_hf_pid",
                            "--seed", str(seed), "--num-envs", str(spec["num_envs"]),
                            "--num-steps-per-env", str(spec["num_steps_per_env"]),
                            "--max-iterations", str(spec["max_iterations"]),
                            "--peak-budget", str(budget["peak"]),
                            "--contact-hf-budget", str(budget["contact_hf"]),
                            "--contact-weight", str(manifest["contact_weight"]),
                            "--warm-start-checkpoint", str(clean_ckpt),
                            "--run-dir", str(train_dir), "--device", "cuda:0", "--headless",
                        ]
                    else:
                        argv = [
                            sys.executable, str(ROOT / "scripts/train_time_safe_rl.py"),
                            "--scenario", task, "--seed", str(seed),
                            "--num-envs", str(spec["num_envs"]),
                            "--max-iterations", str(spec["max_iterations"]),
                            "--safe-rl-config", str(ROOT / "configs/experiments/velocity_peak_contact_hf_pid.yaml"),
                            "--constraint-budget", f"peak={budget['peak']}",
                            "--constraint-budget", f"contact_hf={budget['contact_hf']}",
                            "--warm-start-checkpoint", str(clean_ckpt),
                            "--run-dir", str(train_dir), "--device", "cuda:0", "--headless",
                        ]
                    command(argv, logs / "train.log")
                state["status"] = "trained"
                write_json(state_path, state)
                validation = manifest["validation"]
                clean_valid = evaluate(
                    family, task, clean_root, clean_ckpt, job_root / "clean_validation",
                    int(validation["num_envs"]), int(validation["episodes_per_env"]),
                    int(validation["eval_seed"]), logs,
                )
                checkpoints = checkpoint_paths(train_dir)
                if not checkpoints:
                    raise RuntimeError("training completed without a checkpoint")
                candidates = []
                for checkpoint in checkpoints:
                    result = evaluate(
                        family, task, train_dir, checkpoint,
                        job_root / "validation" / checkpoint.stem,
                        int(validation["num_envs"]), int(validation["episodes_per_env"]),
                        int(validation["eval_seed"]), logs,
                    )
                    candidates.append((checkpoint, result))
                (selected, guard_passed, floor) = select_validation(
                    candidates, clean_valid, family,
                    float(validation["success_tolerance_pp"]),
                    float(validation.get("tracking_relative_tolerance", 0.10)),
                )
                state.update({
                    "status": "selected", "selected_checkpoint": str(selected[0]),
                    "success_guard_passed": guard_passed, "validation_success_floor": floor,
                    "validation_tracking_guard_passed": tracking_guard(
                        selected[1], clean_valid, family,
                        float(validation.get("tracking_relative_tolerance", 0.10)),
                    ),
                })
                write_json(state_path, state)
                heldout = manifest["heldout"]
                clean_test = evaluate(
                    family, task, clean_root, clean_ckpt, job_root / "clean_heldout",
                    int(heldout["num_envs"]), int(heldout["episodes_per_env"]),
                    int(heldout["eval_seed"]), logs,
                )
                hybrid_test = evaluate(
                    family, task, train_dir, selected[0],
                    job_root / "hybrid_heldout_selected" / selected[0].stem,
                    int(heldout["num_envs"]), int(heldout["episodes_per_env"]),
                    int(heldout["eval_seed"]), logs,
                )
                comparison = {
                    "job": name, "task": task, "family": family, "seed": seed,
                    "clean_checkpoint": str(clean_ckpt),
                    "hybrid_checkpoint": str(selected[0]),
                    "budget": budget, "budget_source": source,
                    "validation_success_floor": floor,
                    "success_guard_passed": guard_passed,
                    "validation_tracking_guard_passed": state["validation_tracking_guard_passed"],
                    "clean_success_rate": success_rate(clean_test, family),
                    "hybrid_success_rate": success_rate(hybrid_test, family),
                    "clean_peak_cost": clean_test["mean_peak_excess_cost"],
                    "hybrid_peak_cost": hybrid_test["mean_peak_excess_cost"],
                    "clean_contact_hf_cost": clean_test["mean_contact_hf_cost"],
                    "hybrid_contact_hf_cost": hybrid_test["mean_contact_hf_cost"],
                    "clean_mean_contact_stage": clean_test.get("mean_contact_stage"),
                    "hybrid_mean_contact_stage": hybrid_test.get("mean_contact_stage"),
                    "status": "completed",
                }
                write_json(job_root / "comparison.json", comparison)
                state["status"] = "completed"
                write_json(state_path, state)
                records.append(comparison)
            except Exception as exc:
                state.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                write_json(state_path, state)
                failures.append({"job": name, "error": state["error"]})
                traceback.print_exc()
            write_json(output / "matrix_status.json", {
                "schema_version": 1, "completed": records, "failures": failures,
            })
    print(json.dumps({"completed": len(records), "failed": len(failures)}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
