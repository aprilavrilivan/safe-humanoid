#!/usr/bin/env python3
"""Plot the final manipulation Clean PPO vs PPO-Lagrangian HF results."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = (
    ROOT
    / "artifacts"
    / "remote_exports"
    / "manipulation-hf-matrix-v2-final-20261121"
    / "manipulation_hf_matrix_v2_20261120"
    / "results.csv"
)
DEFAULT_OUTPUT = ROOT / "results" / "manipulation_baselines" / "hf_v2_final"

TASKS = (
    "peg_insertion",
    "gear_meshing",
    "nut_threading",
    "open_drawer",
    "stack_cube",
)
TASK_LABELS = {
    "peg_insertion": "Peg insertion",
    "gear_meshing": "Gear meshing",
    "nut_threading": "Nut threading",
    "open_drawer": "Open drawer",
    "stack_cube": "Stack cube",
}
METHODS = ("clean", "ppo_lagrangian_hf")
METHOD_LABELS = {"clean": "Clean PPO", "ppo_lagrangian_hf": "PPO-Lag HF"}
METHOD_COLORS = {"clean": "#4C78A8", "ppo_lagrangian_hf": "#F58518"}
TASK_COLORS = {
    "peg_insertion": "#4C78A8",
    "gear_meshing": "#F58518",
    "nut_threading": "#54A24B",
    "open_drawer": "#B279A2",
    "stack_cube": "#E45756",
}
NUMERIC_FIELDS = (
    "seed",
    "hf_budget",
    "success_rate",
    "termination_rate",
    "timeout_rate",
    "mean_episode_return",
    "mean_reward_per_transition",
    "mean_hf_cost",
    "torque_rms",
    "mean_absolute_power",
    "transitions",
)
PANEL_METRICS = (
    ("success_rate", "Success rate", 100.0, "percent"),
    ("mean_episode_return", "Episode return", 1.0, "number"),
    ("mean_hf_cost", "Normalized HF cost", 1.0, "scientific"),
    ("torque_rms", "Torque RMS (N m)", 1.0, "number"),
    ("mean_absolute_power", "Mean absolute power (W)", 1.0, "number"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in NUMERIC_FIELDS:
            value = row[field]
            row[field] = float(value) if value != "" else None
        row["seed"] = int(row["seed"])
    identities = {(row["task"], row["method"], row["seed"]) for row in rows}
    if len(rows) != 30 or len(identities) != 30:
        raise ValueError(f"expected 30 unique task/method/seed rows, found {len(rows)}")
    for task in TASKS:
        for method in METHODS:
            count = sum(row["task"] == task and row["method"] == method for row in rows)
            if count != 3:
                raise ValueError(f"expected 3 seeds for {task}/{method}, found {count}")
    return rows


def grouped(rows: list[dict[str, object]]) -> dict[tuple[str, str], list[dict[str, object]]]:
    result: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        result[(str(row["task"]), str(row["method"]))].append(row)
    for values in result.values():
        values.sort(key=lambda row: int(row["seed"]))
    return result


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def paired_relative_change(
    data: dict[tuple[str, str], list[dict[str, object]]], task: str, metric: str
) -> tuple[float, float]:
    clean = data[(task, "clean")]
    safe = data[(task, "ppo_lagrangian_hf")]
    changes = [
        100.0 * (float(safe_row[metric]) / float(clean_row[metric]) - 1.0)
        for clean_row, safe_row in zip(clean, safe, strict=True)
    ]
    return mean_sd(changes)


def paired_success_delta(
    data: dict[tuple[str, str], list[dict[str, object]]], task: str
) -> tuple[float, float]:
    clean = data[(task, "clean")]
    safe = data[(task, "ppo_lagrangian_hf")]
    deltas = [
        100.0 * (float(safe_row["success_rate"]) - float(clean_row["success_rate"]))
        for clean_row, safe_row in zip(clean, safe, strict=True)
    ]
    return mean_sd(deltas)


def setup_plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.20,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt


def add_bar_labels(ax, bars, formatter) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.annotate(
            formatter(value),
            (bar.get_x() + bar.get_width() / 2.0, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
        )


def task_dashboard(plt, data, task: str, output: Path, dpi: int) -> None:
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.8))
    axes = axes.ravel()
    for ax, (metric, title, scale, format_kind) in zip(axes, PANEL_METRICS, strict=False):
        values_by_method = []
        means = []
        deviations = []
        for method in METHODS:
            values = [float(row[metric]) * scale for row in data[(task, method)]]
            values_by_method.append(values)
            mean, deviation = mean_sd(values)
            means.append(mean)
            deviations.append(deviation)
        x = np.arange(len(METHODS))
        bars = ax.bar(
            x,
            means,
            width=0.62,
            color=[METHOD_COLORS[method] for method in METHODS],
            alpha=0.86,
            yerr=deviations,
            capsize=4,
            error_kw={"ecolor": "#222222", "elinewidth": 1.0},
        )
        for index, values in enumerate(values_by_method):
            jitter = np.linspace(-0.10, 0.10, len(values))
            ax.scatter(
                np.full(len(values), index) + jitter,
                values,
                s=26,
                color=METHOD_COLORS[METHODS[index]],
                edgecolor="#222222",
                linewidth=0.5,
                zorder=3,
            )
        ax.set_title(title, pad=8)
        ax.set_xticks(x, [METHOD_LABELS[method] for method in METHODS])
        ax.grid(axis="x", visible=False)
        upper = max(
            max(max(values) for values in values_by_method),
            max(mean + sd for mean, sd in zip(means, deviations, strict=True)),
        )
        ax.set_ylim(0.0, upper * 1.28 if upper > 0 else 1.0)
        if format_kind == "percent":
            ax.set_ylim(0.0, 110.0)
            formatter = lambda value: f"{value:.1f}%"
        elif format_kind == "scientific":
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            formatter = lambda value: f"{value:.2e}"
        else:
            formatter = lambda value: f"{value:.3g}"
        add_bar_labels(ax, bars, formatter)

    info_ax = axes[-1]
    info_ax.axis("off")
    success_delta, success_sd = paired_success_delta(data, task)
    hf_change, hf_sd = paired_relative_change(data, task, "mean_hf_cost")
    power_change, power_sd = paired_relative_change(data, task, "mean_absolute_power")
    summary_lines = [
        "PPO-Lag HF vs Clean",
        f"Success: {success_delta:+.1f} ± {success_sd:.1f} pp",
        f"HF cost: {hf_change:+.1f} ± {hf_sd:.1f}%",
        f"Power: {power_change:+.1f} ± {power_sd:.1f}%",
    ]
    info_ax.text(
        0.06,
        0.92,
        "\n".join(summary_lines),
        va="top",
        fontsize=11,
        linespacing=1.55,
        color="#333333",
    )
    if task == "stack_cube":
        info_ax.text(
            0.06,
            0.34,
            "No complete held-out\nsuccesses for either method",
            va="top",
            fontsize=10,
            linespacing=1.45,
            color="#555555",
        )
    fig.suptitle(TASK_LABELS[task], fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.94,
        "Held-out evaluation; bars are mean, dots are seeds, error bars are ±1 sample SD",
        ha="center",
        color="#666666",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.10, top=0.86, wspace=0.34, hspace=0.45)
    fig.savefig(output / f"{task}_metrics.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def overview_figure(plt, data, output: Path, dpi: int) -> None:
    import numpy as np
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.0))
    labels = [TASK_LABELS[task] for task in TASKS]
    x = np.arange(len(TASKS))
    width = 0.36

    ax = axes[0, 0]
    for index, method in enumerate(METHODS):
        means = []
        deviations = []
        for task in TASKS:
            values = [100.0 * float(row["success_rate"]) for row in data[(task, method)]]
            mean, sd = mean_sd(values)
            means.append(mean)
            deviations.append(sd)
        positions = x + (index - 0.5) * width
        ax.bar(
            positions,
            means,
            width,
            yerr=deviations,
            capsize=3,
            color=METHOD_COLORS[method],
            alpha=0.86,
            label=METHOD_LABELS[method],
        )
    ax.set_title("Task success")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.set_xticks(x, labels, rotation=22, ha="right")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")

    panels = (
        (axes[0, 1], "mean_hf_cost", "HF cost reduction", "Reduction vs Clean (%)"),
        (axes[1, 0], "torque_rms", "Torque RMS reduction", "Reduction vs Clean (%)"),
        (axes[1, 1], "mean_absolute_power", "Mean power reduction", "Reduction vs Clean (%)"),
    )
    for ax, metric, title, ylabel in panels:
        reductions = []
        deviations = []
        for task in TASKS:
            change, sd = paired_relative_change(data, task, metric)
            reductions.append(-change)
            deviations.append(sd)
        colors = ["#54A24B" if value >= 0 else "#E45756" for value in reductions]
        bars = ax.bar(x, reductions, color=colors, alpha=0.88, yerr=deviations, capsize=3)
        ax.axhline(0.0, color="#333333", linewidth=0.9)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=22, ha="right")
        ax.grid(axis="x", visible=False)
        for bar, value in zip(bars, reductions, strict=True):
            offset = 4 if value >= 0 else -12
            vertical = "bottom" if value >= 0 else "top"
            ax.annotate(
                f"{value:+.1f}%",
                (bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=vertical,
                fontsize=8,
            )
    fig.legend(
        handles=[
            Patch(facecolor="#54A24B", label="Improvement"),
            Patch(facecolor="#E45756", label="Degradation"),
        ],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.72, 0.005),
    )
    fig.suptitle("Manipulation HF constraint results", fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.948,
        "Three training seeds; held-out evaluation. Positive reduction means lower cost or load.",
        ha="center",
        color="#666666",
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.13, top=0.89, wspace=0.25, hspace=0.44)
    fig.savefig(output / "manipulation_overview.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def tradeoff_figure(plt, data, output: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 6.4))
    for task in TASKS:
        success_delta, success_sd = paired_success_delta(data, task)
        hf_change, hf_sd = paired_relative_change(data, task, "mean_hf_cost")
        hf_reduction = -hf_change
        ax.errorbar(
            success_delta,
            hf_reduction,
            xerr=success_sd,
            yerr=hf_sd,
            fmt="o",
            ms=9,
            color=TASK_COLORS[task],
            ecolor=TASK_COLORS[task],
            capsize=3,
            linewidth=1.1,
            markeredgecolor="#222222",
            markeredgewidth=0.6,
        )
        offsets = {
            "peg_insertion": (-8, 7),
            "gear_meshing": (-8, 7),
            "nut_threading": (-8, 8),
            "open_drawer": (8, 8),
            "stack_cube": (8, 7),
        }
        x_offset, y_offset = offsets[task]
        ha = "left" if x_offset > 0 else "right"
        label = TASK_LABELS[task] + ("*" if task == "stack_cube" else "")
        ax.annotate(
            label,
            (success_delta, hf_reduction),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=ha,
            fontsize=9,
        )
    ax.axvline(0.0, color="#555555", linewidth=0.9)
    ax.axhline(0.0, color="#555555", linewidth=0.9)
    ax.axvspan(0, 12, color="#54A24B", alpha=0.04)
    ax.axhspan(0, 110, color="#54A24B", alpha=0.04)
    ax.set_xlim(-42, 12)
    ax.set_ylim(-55, 112)
    ax.set_xlabel("Success-rate change (percentage points; higher is better)")
    ax.set_ylabel("HF cost reduction vs Clean (%)")
    ax.set_title("Performance and HF trade-off", fontweight="bold", pad=12)
    ax.text(
        0.02,
        0.02,
        "* Stack Cube: 0% success for both methods",
        transform=ax.transAxes,
        color="#666666",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(output / "performance_hf_tradeoff.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def budget_figure(plt, data, output: Path, dpi: int) -> None:
    import numpy as np

    ratios = []
    for task in TASKS:
        safe = data[(task, "ppo_lagrangian_hf")]
        budget = float(safe[0]["hf_budget"])
        achieved = statistics.mean(float(row["mean_hf_cost"]) for row in safe)
        ratios.append(100.0 * achieved / budget)
    y = np.arange(len(TASKS))
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    colors = ["#E45756" if value > 100.0 else "#4C78A8" for value in ratios]
    bars = ax.barh(y, ratios, color=colors, alpha=0.88)
    ax.axvline(100.0, color="#222222", linestyle="--", linewidth=1.2, label="HF budget")
    ax.set_yticks(y, [TASK_LABELS[task] for task in TASKS])
    ax.invert_yaxis()
    ax.set_xlim(0, 175)
    ax.set_xlabel("Held-out HF cost / calibrated budget (%)")
    ax.set_title("HF budget utilization", fontweight="bold", pad=12)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    for bar, value in zip(bars, ratios, strict=True):
        ax.text(
            value + 3,
            bar.get_y() + bar.get_height() / 2.0,
            f"{value:.1f}%",
            va="center",
            fontsize=9,
        )
    ax.text(
        0.01,
        -0.18,
        "Values far below 100% indicate over-suppression, not automatically a better policy.",
        transform=ax.transAxes,
        color="#666666",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.21, right=0.96, bottom=0.22, top=0.86)
    fig.savefig(output / "hf_budget_utilization.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.results)
    data = grouped(rows)
    plt = setup_plotting()
    for task in TASKS:
        task_dashboard(plt, data, task, args.output, args.dpi)
    overview_figure(plt, data, args.output, args.dpi)
    tradeoff_figure(plt, data, args.output, args.dpi)
    budget_figure(plt, data, args.output, args.dpi)
    print(f"[PASS] wrote 8 PNG figures to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
