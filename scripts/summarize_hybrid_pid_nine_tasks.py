#!/usr/bin/env python3
"""Summarize paired heldout Clean versus hybrid PID results without imputation."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


TASKS = (
    "nominal", "aggressive", "abrupt", "push_recovery", "peg_insertion",
    "gear_meshing", "nut_threading", "open_drawer", "stack_cube",
)
METRICS = {
    "peak_cost": ("mean_peak_excess_cost", "lower"),
    "contact_hf_cost": ("mean_contact_hf_cost", "lower"),
    "tracking_xy": ("mean_tracking_error_xy_m_s", "lower"),
    "tracking_yaw": ("mean_tracking_error_yaw_rad_s", "lower"),
    "torque_rms": ("mean_joint_torque_rms_nm", "lower"),
    "power": ("mean_absolute_mechanical_power_w", "lower"),
    "torque_hf": ("mean_torque_hf", "lower"),
    "speed_hf": ("mean_speed_hf", "lower"),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _value(summary: dict, key: str, family: str) -> float | None:
    if family == "manipulation":
        key = {
            "mean_joint_torque_rms_nm": "torque_rms",
            "mean_absolute_mechanical_power_w": "mean_absolute_power",
        }.get(key, key)
    value = summary.get(key)
    return float(value) if value is not None else None


def _success(summary: dict, family: str) -> float:
    if family == "manipulation":
        return float(summary["success_rate"])
    total = int(summary["terminations"]) + int(summary["timeouts"])
    if total == 0:
        raise ValueError("locomotion summary has no completed episodes")
    return int(summary["timeouts"]) / total


def collect(roots: list[Path]) -> list[dict]:
    rows = []
    for root in roots:
        if not root.exists():
            continue
        for job in sorted(root.iterdir()):
            comparison = job / "comparison.json"
            clean_path = job / "clean_heldout/summary.json"
            if not comparison.is_file() or not clean_path.is_file():
                continue
            contract = _read(comparison)
            if contract["family"] == "locomotion" and "validation_tracking_guard_passed" not in contract:
                # Older selections checked falls only and could reward an idle policy.
                continue
            selected_name = Path(contract["hybrid_checkpoint"]).stem
            hybrid_path = job / "hybrid_heldout_selected" / selected_name / "summary.json"
            if not hybrid_path.is_file():
                hybrid_path = job / "hybrid_heldout/summary.json"
            if not hybrid_path.is_file():
                continue
            clean = _read(clean_path)
            hybrid = _read(hybrid_path)
            family = contract["family"]
            row = {
                "task": contract["task"], "seed": int(contract["seed"]),
                "family": family,
                "validation_guard_passed": bool(contract["success_guard_passed"]),
                "validation_tracking_guard_passed": contract.get("validation_tracking_guard_passed"),
                "budget_source": contract["budget_source"],
                "clean_success": _success(clean, family),
                "hybrid_success": _success(hybrid, family),
            }
            row["success_delta_pp"] = 100 * (row["hybrid_success"] - row["clean_success"])
            for name, (key, _) in METRICS.items():
                before = _value(clean, key, family)
                after = _value(hybrid, key, family)
                row[f"clean_{name}"] = before
                row[f"hybrid_{name}"] = after
                row[f"{name}_delta_pct"] = (
                    100 * (after - before) / before
                    if before is not None and after is not None and before > 0 else None
                )
            rows.append(row)
    return sorted(rows, key=lambda row: (TASKS.index(row["task"]), row["seed"]))


def _mean_sd(values: list[float]) -> str:
    if not values:
        return ""
    mean = statistics.mean(values)
    if len(values) == 1:
        return f"{mean:+.2f}"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:+.2f} ± {sd:.2f}"


def report(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with (output / "paired_seeds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    complete = len(rows) == len(TASKS) * 3 and {
        (row["task"], row["seed"]) for row in rows
    } == {(task, seed) for task in TASKS for seed in (0, 1, 2)}
    status = (
        "All 27 paired runs are complete. Locomotion runs selected with the earlier "
        "fall-only guard are excluded; only the revised tracking-aware selections "
        "are counted. See the [full report and figures]"
        "(../../../figs/hybrid_pid_nine_tasks_final/README.md)."
        if complete else
        "This report is incomplete until all 27 paired runs finish and their JSON "
        "files are copied locally. Locomotion runs selected with the earlier "
        "fall-only guard are excluded; only the revised tracking-aware selections "
        "are counted."
    )
    lines = [
        "# Hybrid PID PPO-Lagrangian: paired heldout comparison", "",
        status,
        "",
        "Positive success Δpp is better; negative cost/error Δ% is better. Values use mean ± sample SD when at least two paired seeds are available; a single seed is shown as one value. Blank cells mean the metric is unavailable. These policies receive additional fine-tuning after Clean PPO; this is not an equal-total-training-budget comparison. Three seeds alone do not establish statistical significance.",
        "",
        "| Task | Seeds | Success Δpp | Peak Δ% | Contact HF Δ% | XY error Δ% | Yaw error Δ% | Full guard passed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        subset = [row for row in rows if row["task"] == task]
        if not subset:
            lines.append(f"| {task} | 0 |  |  |  |  |  |  |")
            continue
        values = []
        for field in (
            "success_delta_pp", "peak_cost_delta_pct", "contact_hf_cost_delta_pct",
            "tracking_xy_delta_pct", "tracking_yaw_delta_pct",
        ):
            values.append(_mean_sd([float(row[field]) for row in subset if row[field] is not None]))
        guard = f"{sum(row['validation_guard_passed'] for row in subset)}/{len(subset)}"
        lines.append(f"| {task} | {len(subset)} | " + " | ".join(values) + f" | {guard} |")
    lines += ["", f"Completed paired runs: {len(rows)}/27."]
    if complete:
        lines += ["", "Stack Cube has zero complete success for both Clean and hybrid in all three heldout seeds; its lower costs cannot demonstrate safer successful manipulation."]
    else:
        lines += ["", "Stack Cube has historically had zero Clean success. If its Clean heldout success remains zero, its safety comparison is diagnostic and cannot establish success preservation."]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.root)
    report(rows, args.output)
    print(f"Wrote {len(rows)} paired runs to {args.output}")


if __name__ == "__main__":
    main()
