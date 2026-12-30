#!/usr/bin/env python3
"""Create four compact within-task dashboards for the safe-control matrix."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.safety.matrix_results import (  # noqa: E402
    load_safe_matrix_results,
    write_safe_matrix_csv,
)

SCENARIO_LABELS = {
    "nominal": "Nominal",
    "aggressive": "Aggressive",
    "abrupt": "Abrupt",
    "push_recovery": "Push recovery",
}
METHOD_LABELS = {
    "clean_ppo": "Clean",
    "transition_time_reward_ppo": "Time reward",
    "ppo_lagrangian": "PPO-Lag",
    "ppo_lagrangian_hf": "PPO-Lag HF",
    "ppo_lagrangian_load_hf": "PPO-Lag Load+HF",
    "clean_ppo_projection": "Projection",
}
METHOD_COLORS = {
    "clean_ppo": "#4C78A8",
    "transition_time_reward_ppo": "#F58518",
    "ppo_lagrangian": "#54A24B",
    "ppo_lagrangian_hf": "#B279A2",
    "ppo_lagrangian_load_hf": "#ECA82C",
    "clean_ppo_projection": "#E45756",
}
METRICS = (
    ("termination_rate", "Termination\n(%)", 100.0),
    ("mean_tracking_error_xy_m_s", "XY error\n(m/s)", 1.0),
    ("mean_tracking_error_yaw_rad_s", "Yaw error\n(rad/s)", 1.0),
    ("mean_joint_torque_rms_nm", "Torque RMS\n(N·m)", 1.0),
    ("mean_estimated_absolute_mechanical_power_w", "Mean power\n(W)", 1.0),
    ("mean_estimated_torque_high_25_100_power_nm2", "Torque HF\n(N²·m²)", 1.0),
    ("mean_joint_speed_high_25_100_power_rad2_s2", "Speed HF\n(rad²/s²)", 1.0),
)


def load_design(path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenarios = tuple(payload["scenarios"])
    methods = tuple(item["name"] for item in payload["methods"])
    return scenarios, methods


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-root", type=Path, nargs="+", required=True,
        help="one or more roots; use old load baselines plus a new HF batch",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "locomotion_baselines" / "time_safe_v1_final",
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "configs" / "experiments" / "velocity_safe_matrix.yaml",
    )
    parser.add_argument("--expected-seeds", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Patch
    except ImportError as exc:
        parser.error(f"plotting requires matplotlib and numpy: {exc}")
    scenarios, methods = load_design(args.manifest)
    rows = []
    for root in args.evaluation_root:
        try:
            rows.extend(load_safe_matrix_results(
                root,
                scenarios=scenarios,
                methods=methods,
                expected_seeds=None,
            ))
        except ValueError as exc:
            if "no safe-matrix evaluations found" not in str(exc):
                raise
    identities = [(row["scenario"], row["method"], row["seed"]) for row in rows]
    if len(identities) != len(set(identities)):
        parser.error("evaluation roots contain duplicate scenario/method/seed cells")
    missing = []
    for scenario in scenarios:
        for method in methods:
            count = sum(
                row["scenario"] == scenario and row["method"] == method
                for row in rows
            )
            if count != args.expected_seeds:
                missing.append(f"{scenario}/{method}={count}")
    if missing:
        parser.error(
            f"expected {args.expected_seeds} seeds for every pair; found "
            + ", ".join(missing)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    write_safe_matrix_csv(rows, args.output / "safe_matrix_summary.csv")

    baseline_method = methods[0]
    aggregates = []
    for scenario in scenarios:
        for metric, _title, _scale in METRICS:
            baseline_values = np.array([
                float(row[metric])
                for row in rows
                if row["scenario"] == scenario and row["method"] == baseline_method
            ])
            baseline_mean = float(baseline_values.mean())
            for method in methods:
                values = np.array([
                    float(row[metric])
                    for row in rows
                    if row["scenario"] == scenario and row["method"] == method
                ])
                mean = float(values.mean())
                aggregates.append({
                    "scenario": scenario,
                    "method": method,
                    "metric": metric,
                    "seed_count": len(values),
                    "mean": mean,
                    "seed_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "clean_mean": baseline_mean,
                    "absolute_change_from_clean": mean - baseline_mean,
                    "relative_change_from_clean_percent": (
                        100.0 * (mean / baseline_mean - 1.0)
                        if baseline_mean != 0.0 else ""
                    ),
                })
    aggregate_path = args.output / "safe_matrix_aggregate.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)

    plt.rcParams.update({
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.20,
        "grid.linewidth": 0.6,
    })
    for scenario in scenarios:
        task_rows = [row for row in rows if row["scenario"] == scenario]
        fig = plt.figure(figsize=(15.2, 7.4))
        grid = fig.add_gridspec(2, 4)
        legend_ax = fig.add_subplot(grid[0, 0])
        legend_ax.axis("off")
        legend_ax.legend(
            handles=[
                Patch(facecolor=METHOD_COLORS[method], label=METHOD_LABELS[method])
                for method in methods
            ],
            loc="upper left",
            frameon=False,
            fontsize=9,
        )
        legend_ax.text(
            0.02, 0.27,
            "Bar: seed mean\nDot: one seed\nError: ±1 SD\nLower is better",
            transform=legend_ax.transAxes,
            va="top",
            color="#555555",
            linespacing=1.4,
        )
        for (metric, title, scale), position in zip(
            METRICS,
            ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)),
            strict=True,
        ):
            ax = fig.add_subplot(grid[position])
            means = []
            deviations = []
            values_by_method = []
            for method in methods:
                values = np.array([
                    float(row[metric]) * scale
                    for row in task_rows
                    if row["method"] == method
                ])
                values_by_method.append(values)
                means.append(float(values.mean()))
                deviations.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
            x = np.arange(len(methods))
            ax.bar(
                x, means, width=0.68,
                color=[METHOD_COLORS[method] for method in methods],
                alpha=0.80,
                yerr=deviations,
                capsize=3,
                error_kw={"ecolor": "#222222", "elinewidth": 0.9},
            )
            for index, values in enumerate(values_by_method):
                jitter = np.linspace(-0.13, 0.13, len(values))
                ax.scatter(
                    np.full(len(values), index) + jitter,
                    values,
                    s=19,
                    color=METHOD_COLORS[methods[index]],
                    edgecolor="#222222",
                    linewidth=0.4,
                    zorder=3,
                )
            ax.set_title(title, pad=6)
            ax.set_xticks(x, [METHOD_LABELS[item] for item in methods], rotation=24, ha="right")
            ax.grid(axis="x", visible=False)
            upper = max(
                max(values.max() for values in values_by_method),
                max(mean + deviation for mean, deviation in zip(means, deviations, strict=True)),
            )
            ax.set_ylim(0, upper * 1.18 if upper > 0 else 1.0)
            if metric == "termination_rate":
                ax.set_ylim(0, 100)
        fig.suptitle(f"{SCENARIO_LABELS[scenario]} task", fontsize=15, fontweight="bold", y=0.98)
        fig.text(
            0.5, 0.94,
            f"Within-task held-out evaluation · {args.expected_seeds} seeds",
            ha="center",
            color="#666666",
        )
        fig.subplots_adjust(
            left=0.05, right=0.985, bottom=0.12, top=0.86,
            wspace=0.34, hspace=0.58,
        )
        fig.savefig(args.output / f"{scenario}_safe_metrics.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    (args.output / "README.md").write_text(
        "# Safe-control matrix figures\n\n"
        "Each PNG is a within-task comparison of four methods on seven fixed metrics. "
        "Bars are seed means, dots are seeds, and error bars are ±1 seed SD. Lower is "
        "better for every panel. `safe_matrix_summary.csv` contains the seed-level data, "
        "while `safe_matrix_aggregate.csv` contains means, seed SD, and changes from the "
        "clean baseline. Torque, power, and high-frequency quantities are simulator "
        "proxies rather than calibrated hardware-limit measurements.\n",
        encoding="utf-8",
    )
    print(f"[PASS] Wrote 4 PNG dashboards and 2 CSV tables to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
