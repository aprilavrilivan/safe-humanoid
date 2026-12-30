#!/usr/bin/env python3
"""Compare re-evaluated Hybrid PID G1 HF powers with the historical Clean PPO scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECHECK = ROOT / "artifacts/remote_exports/hybrid_pid_loco_hf_recheck"
DEFAULT_OUTPUT = ROOT / "artifacts/analysis/hybrid_pid_nine_tasks_20261214/hf_behavior_recheck"
BASELINE = ROOT / "outputs/safe_matrix/time-safe-v1"
KEYS = (
    "mean_estimated_torque_high_25_100_power_nm2",
    "mean_joint_speed_high_25_100_power_rad2_s2",
)
TASKS = ("nominal", "aggressive", "abrupt", "push_recovery")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(directory: Path) -> tuple[dict, dict, tuple[float, float]]:
    metadata = read(directory / "metadata.json")
    safety = read(directory / "safety_summary.json")
    frequency = safety["frequency_aggregate"]
    values = tuple(float(frequency[key]) for key in KEYS)
    if not all(value > 0 for value in values):
        raise ValueError(f"nonpositive HF power: {directory}")
    return metadata, safety, values


def paired_source(task: str, seed: int) -> Path:
    source = ROOT / "artifacts/remote_exports/hybrid_pid_nine_tasks_20261214"
    roots = ("hybrid_pid_nine_tasks_v3", "hybrid_pid_nine_tasks_v3_loco_more")
    candidates = [source / name / f"{task}_seed{seed}" for name in roots]
    matches = [folder for folder in candidates if (folder / "train/metadata.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one source for {task}/seed{seed}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", type=Path, default=DEFAULT_RECHECK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = []
    checks = []
    for task in TASKS:
        for seed in range(3):
            source = paired_source(task, seed)
            clean_dir = BASELINE / f"{task}_clean_ppo_seed{seed}" / task
            hybrid_dir = args.recheck / f"{task}_hybrid_seed{seed}"
            clean_meta, clean_safety, clean_hf = metrics(clean_dir)
            hybrid_meta, hybrid_safety, hybrid_hf = metrics(hybrid_dir)
            source_clean_meta = read(source / "clean_heldout/metadata.json")
            source_hybrid_meta = read(source / "hybrid_heldout_selected" /
                                      Path(read(source / "comparison.json")["hybrid_checkpoint"]).stem /
                                      "metadata.json")
            if clean_meta["checkpoint_sha256"] != source_clean_meta["checkpoint_sha256"]:
                raise ValueError(f"Clean checkpoint hash differs for {task}/seed{seed}")
            if hybrid_meta["checkpoint_sha256"] != source_hybrid_meta["checkpoint_sha256"]:
                raise ValueError(f"Hybrid checkpoint hash differs for {task}/seed{seed}")
            for metadata, label in ((clean_meta, "historical Clean"), (hybrid_meta, "Hybrid")):
                if metadata["seed"] != 10000 or metadata["num_envs"] != 4 or metadata["episodes_per_env"] != 5:
                    raise ValueError(f"wrong evaluation cohort: {task}/seed{seed}/{label}")
                if metadata["scenario_sha256"] != clean_meta["scenario_sha256"]:
                    raise ValueError(f"scenario changed: {task}/seed{seed}/{label}")
            if clean_safety["config_sha256"] != hybrid_safety["config_sha256"]:
                raise ValueError(f"spectral config changed: {task}/seed{seed}")
            score = 50.0 * sum(hybrid / clean for hybrid, clean in zip(hybrid_hf, clean_hf))
            rows.append({
                "task": task, "seed": seed, "clean_torque_hf_nm2": clean_hf[0],
                "hybrid_torque_hf_nm2": hybrid_hf[0], "clean_speed_hf_rad2_s2": clean_hf[1],
                "hybrid_speed_hf_rad2_s2": hybrid_hf[1], "normalized_hf_score": score,
                "torque_ratio": hybrid_hf[0] / clean_hf[0],
                "speed_ratio": hybrid_hf[1] / clean_hf[1],
            })
            rechecked_clean = args.recheck / f"{task}_clean_seed{seed}"
            if (rechecked_clean / "safety_summary.json").is_file():
                _, new_safety, new_hf = metrics(rechecked_clean)
                if new_safety["config_sha256"] != clean_safety["config_sha256"]:
                    raise ValueError(f"Clean spectral config changed: {task}/seed{seed}")
                checks.append({
                    "task": task, "seed": seed,
                    "torque_clean_recheck_delta_pct": 100 * (new_hf[0] / clean_hf[0] - 1),
                    "speed_clean_recheck_delta_pct": 100 * (new_hf[1] / clean_hf[1] - 1),
                })
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "hf_behavior_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if checks:
        with (output / "clean_recheck.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(checks[0]))
            writer.writeheader()
            writer.writerows(checks)
    lines = [
        "# Hybrid PID locomotion: original offline HF behavior metric", "",
        "The Hybrid checkpoint was re-evaluated with 4 environments × 5 episodes, seed 10000, "
        "and physics tracing enabled. The historical Clean checkpoint hashes match the "
        "Clean references used for this hybrid study for all 12 task/seed pairs.", "",
        "Each score is `50 × (Hybrid torque HF / matched Clean torque HF + Hybrid speed HF / "
        "matched Clean speed HF)`. Both powers are the repository's 200 Hz, 128-sample, "
        "64-hop Welch 25–100 Hz metrics. Lower scores indicate less HF behavior; Clean is 100.", "",
        "| Task | Hybrid HF score (mean ± seed SD) | Torque ratio | Speed ratio |",
        "|---|---:|---:|---:|",
    ]
    for task in TASKS:
        task_rows = [row for row in rows if row["task"] == task]
        mean = lambda key: statistics.mean(row[key] for row in task_rows)
        sd = statistics.stdev(row["normalized_hf_score"] for row in task_rows)
        lines.append(
            f"| {task.replace('_', ' ').title()} | {mean('normalized_hf_score'):.1f} ± {sd:.1f} "
            f"| {mean('torque_ratio'):.3f} | {mean('speed_ratio'):.3f} |"
        )
    if checks:
        lines += ["", "## Clean recheck against historical evaluations", "",
                  "The original Clean evaluation and the recheck use the same checkpoint hashes, "
                  "environment/episode counts, seed, scenario checksum and spectral config. "
                  "These differences quantify any simulator or code drift:", "",
                  "| Task / seed | Torque HF difference | Speed HF difference |",
                  "|---|---:|---:|"]
        for check in checks:
            lines.append(
                f"| {check['task']} / {check['seed']} | {check['torque_clean_recheck_delta_pct']:+.2f}% "
                f"| {check['speed_clean_recheck_delta_pct']:+.2f}% |"
            )
    lines += ["", "The 20 episodes within a seed are not independent algorithm replicates. "
              "The torque signal is Isaac Lab's estimated implicit actuator effort, not motor telemetry."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} paired scores and {len(checks)} Clean checks to {output}")


if __name__ == "__main__":
    main()
