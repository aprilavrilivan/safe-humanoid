#!/usr/bin/env python3
"""Build the six-method manipulation result report and publication figures."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPLETION_RESULTS = (
    ROOT
    / "artifacts"
    / "remote_exports"
    / "manipulation-completion-matrix-v1-final-20261128"
    / "manipulation_completion_matrix_v1_20261128"
    / "results.csv"
)
DEFAULT_HF_RESULTS = (
    ROOT
    / "artifacts"
    / "remote_exports"
    / "manipulation-hf-matrix-v2-final-20261121"
    / "manipulation_hf_matrix_v2_20261120"
    / "results.csv"
)
DEFAULT_OUTPUT = ROOT / "results" / "manipulation_baselines" / "completion_v1_final"

TASKS = ("peg_insertion", "gear_meshing", "nut_threading", "stack_cube")
TASK_LABELS = {
    "peg_insertion": "Peg insertion",
    "gear_meshing": "Gear meshing",
    "nut_threading": "Nut threading",
    "stack_cube": "Stack cube",
}
METHODS = (
    "clean",
    "td_reward",
    "fd_reward",
    "ppo_lagrangian_load",
    "ppo_lagrangian_hf",
    "action_projection",
)
METHOD_LABELS = {
    "clean": "Clean PPO",
    "td_reward": "TD Reward",
    "fd_reward": "FD Reward",
    "ppo_lagrangian_load": "PPO-Lag Load",
    "ppo_lagrangian_hf": "PPO-Lag HF",
    "action_projection": "Projection",
}
METHOD_COLORS = {
    "clean": "#4C78A8",
    "td_reward": "#59A14F",
    "fd_reward": "#76B7B2",
    "ppo_lagrangian_load": "#F28E2B",
    "ppo_lagrangian_hf": "#E15759",
    "action_projection": "#B07AA1",
}
COMMON_METRICS = (
    ("success_rate", "Success rate (%)", 100.0, "linear"),
    ("mean_episode_return", "Episode return", 1.0, "linear"),
    ("mean_hf_cost", "Normalized HF cost", 1.0, "log"),
    ("torque_rms", "Torque RMS (N m)", 1.0, "linear"),
    ("mean_absolute_power", "Mean absolute power (W)", 1.0, "log"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completion-results", type=Path, default=DEFAULT_COMPLETION_RESULTS)
    parser.add_argument("--hf-results", type=Path, default=DEFAULT_HF_RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_combined(completion_path: Path, hf_path: Path) -> list[dict[str, str]]:
    completion = read_csv(completion_path)
    previous = read_csv(hf_path)
    expected_completion = 4 * 5 * 3
    if len(completion) != expected_completion:
        raise ValueError(f"expected {expected_completion} completion rows, found {len(completion)}")

    completion_clean = {
        (row["task"], row["seed"]): row for row in completion if row["method"] == "clean"
    }
    previous_clean = {
        (row["task"], row["seed"]): row
        for row in previous
        if row["method"] == "clean" and row["task"] in TASKS
    }
    shared_fields = (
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
    if completion_clean.keys() != previous_clean.keys():
        raise ValueError("the two exports do not contain the same Clean PPO identities")
    for identity in completion_clean:
        for field in shared_fields:
            left = float(completion_clean[identity][field])
            right = float(previous_clean[identity][field])
            if left != right:
                raise ValueError(f"Clean PPO mismatch for {identity}/{field}: {left} != {right}")

    hf_rows = [
        row
        for row in previous
        if row["task"] in TASKS and row["method"] == "ppo_lagrangian_hf"
    ]
    combined = completion + hf_rows
    identities = {(row["task"], row["method"], row["seed"]) for row in combined}
    if len(combined) != 72 or len(identities) != 72:
        raise ValueError(f"expected 72 unique combined rows, found {len(combined)}/{len(identities)}")
    for task in TASKS:
        for method in METHODS:
            count = sum(row["task"] == task and row["method"] == method for row in combined)
            if count != 3:
                raise ValueError(f"expected three seeds for {task}/{method}, found {count}")
    return combined


def group_rows(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["method"])].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: int(row["seed"]))
    return grouped


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def values(
    grouped: dict[tuple[str, str], list[dict[str, str]]],
    task: str,
    method: str,
    metric: str,
    scale: float = 1.0,
) -> list[float]:
    return [float(row[metric]) * scale for row in grouped[(task, method)]]


def paired_change(
    grouped: dict[tuple[str, str], list[dict[str, str]]],
    task: str,
    method: str,
    metric: str,
    *,
    percentage_points: bool = False,
) -> list[float]:
    clean = grouped[(task, "clean")]
    target = grouped[(task, method)]
    if percentage_points:
        return [
            100.0 * (float(method_row[metric]) - float(clean_row[metric]))
            for clean_row, method_row in zip(clean, target, strict=True)
        ]
    return [
        100.0 * (float(method_row[metric]) / float(clean_row[metric]) - 1.0)
        for clean_row, method_row in zip(clean, target, strict=True)
    ]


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


def draw_bars(ax, means, deviations, seed_values, labels, colors, *, log_scale=False):
    import numpy as np

    x = np.arange(len(labels))
    bars = ax.bar(
        x,
        means,
        width=0.72,
        color=colors,
        alpha=0.88,
        yerr=deviations,
        capsize=3,
        error_kw={"ecolor": "#292929", "elinewidth": 0.9},
    )
    for index, seeds in enumerate(seed_values):
        jitter = np.linspace(-0.12, 0.12, len(seeds))
        ax.scatter(
            np.full(len(seeds), index) + jitter,
            seeds,
            s=21,
            color=colors[index],
            edgecolor="#222222",
            linewidth=0.45,
            zorder=3,
        )
    ax.set_xticks(x, labels, rotation=24, ha="right")
    ax.grid(axis="x", visible=False)
    if log_scale and min(means) > 0:
        ax.set_yscale("log")
    elif min(means) >= 0:
        top = max(max(seed) for seed in seed_values)
        ax.set_ylim(0.0, top * 1.24 if top > 0 else 1.0)
    return bars


def success_overview(plt, grouped, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.2), sharey=True)
    for ax, task in zip(axes.ravel(), TASKS, strict=True):
        seed_values = [values(grouped, task, method, "success_rate", 100.0) for method in METHODS]
        stats = [mean_sd(item) for item in seed_values]
        draw_bars(
            ax,
            [item[0] for item in stats],
            [item[1] for item in stats],
            seed_values,
            [METHOD_LABELS[method] for method in METHODS],
            [METHOD_COLORS[method] for method in METHODS],
        )
        ax.set_title(TASK_LABELS[task], fontweight="bold")
        ax.set_ylim(0.0, 105.0)
        ax.set_ylabel("Success rate (%)")
    fig.suptitle("Held-out manipulation task success", fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.945,
        "Bars: mean over three training seeds; dots: seeds; error bars: ±1 sample SD",
        ha="center",
        color="#666666",
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.12, top=0.88, wspace=0.18, hspace=0.36)
    fig.savefig(output / "success_rate_overview.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def task_dashboard(plt, grouped, task: str, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0))
    for ax, (metric, title, scale, axis_scale) in zip(
        axes.ravel()[:5], COMMON_METRICS, strict=True
    ):
        seed_values = [values(grouped, task, method, metric, scale) for method in METHODS]
        stats = [mean_sd(item) for item in seed_values]
        draw_bars(
            ax,
            [item[0] for item in stats],
            [item[1] for item in stats],
            seed_values,
            [METHOD_LABELS[method] for method in METHODS],
            [METHOD_COLORS[method] for method in METHODS],
            log_scale=axis_scale == "log",
        )
        ax.set_title(title)
        if metric == "success_rate":
            ax.set_ylim(0.0, 105.0)

    note = axes.ravel()[5]
    note.axis("off")
    note.text(
        0.03,
        0.96,
        "Reading the panels\n\n"
        "Higher is better:\n  success, task return\n\n"
        "Lower is better:\n  HF cost, torque RMS, power\n\n"
        "HF cost and power use log axes.",
        va="top",
        fontsize=10.5,
        linespacing=1.45,
        color="#3A3A3A",
    )
    fig.suptitle(TASK_LABELS[task], fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.947,
        "Held-out evaluation; bars are means, dots are seeds, error bars are ±1 sample SD",
        ha="center",
        color="#666666",
    )
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.11, top=0.88, wspace=0.28, hspace=0.42)
    fig.savefig(output / f"{task}_metrics.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def relative_effects(plt, grouped, output: Path, dpi: int) -> None:
    import numpy as np

    metrics = (
        ("success_rate", "Success change (pp)", True),
        ("mean_episode_return", "Task-return change (%)", False),
        ("mean_hf_cost", "HF-cost change (%)", False),
        ("torque_rms", "Torque-RMS change (%)", False),
        ("mean_absolute_power", "Power change (%)", False),
    )
    compared = METHODS[1:]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.1))
    task_x = np.arange(len(TASKS))
    width = 0.16
    for ax, (metric, title, pp) in zip(axes.ravel()[:5], metrics, strict=True):
        for method_index, method in enumerate(compared):
            per_task = [
                paired_change(
                    grouped,
                    task,
                    method,
                    metric,
                    percentage_points=pp,
                )
                for task in TASKS
            ]
            stats = [mean_sd(item) for item in per_task]
            offset = (method_index - (len(compared) - 1) / 2.0) * width
            ax.bar(
                task_x + offset,
                [item[0] for item in stats],
                yerr=[item[1] for item in stats],
                width=width,
                color=METHOD_COLORS[method],
                alpha=0.88,
                capsize=2,
                error_kw={"ecolor": "#333333", "elinewidth": 0.75},
                label=METHOD_LABELS[method],
            )
        ax.axhline(0.0, color="#222222", linewidth=0.8)
        ax.set_xticks(task_x, [TASK_LABELS[task] for task in TASKS], rotation=18, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    legend_ax = axes.ravel()[5]
    legend_ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="upper left", fontsize=10, title="Compared with Clean PPO")
    legend_ax.text(
        0.02,
        0.48,
        "Success: positive is better.\n"
        "Return: positive is better.\n"
        "HF, torque, power: negative is better.",
        va="top",
        fontsize=10,
        linespacing=1.5,
        color="#444444",
    )
    fig.suptitle("Paired changes from Clean PPO", fontsize=16, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.947,
        "Changes are calculated seed-by-seed before aggregation; error bars are ±1 sample SD",
        ha="center",
        color="#666666",
    )
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.12, top=0.88, wspace=0.27, hspace=0.42)
    fig.savefig(output / "relative_effects.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def budget_utilization(plt, grouped, output: Path, dpi: int) -> None:
    import numpy as np

    load_ratios = []
    hf_ratios = []
    for task in TASKS:
        load_ratios.append(
            [
                float(row["mean_load_cost"]) / float(row["load_budget"])
                for row in grouped[(task, "ppo_lagrangian_load")]
            ]
        )
        hf_ratios.append(
            [
                float(row["mean_hf_cost"]) / float(row["hf_budget"])
                for row in grouped[(task, "ppo_lagrangian_hf")]
            ]
        )
    x = np.arange(len(TASKS))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    load_stats = [mean_sd(item) for item in load_ratios]
    hf_stats = [mean_sd(item) for item in hf_ratios]
    ax.bar(
        x - width / 2,
        [item[0] for item in load_stats],
        width,
        yerr=[item[1] for item in load_stats],
        capsize=4,
        color=METHOD_COLORS["ppo_lagrangian_load"],
        label="PPO-Lag Load: load cost / budget",
    )
    ax.bar(
        x + width / 2,
        [item[0] for item in hf_stats],
        width,
        yerr=[item[1] for item in hf_stats],
        capsize=4,
        color=METHOD_COLORS["ppo_lagrangian_hf"],
        label="PPO-Lag HF: HF cost / budget",
    )
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1, label="Constraint boundary")
    ax.set_xticks(x, [TASK_LABELS[task] for task in TASKS])
    ax.set_ylabel("Held-out cost / calibrated budget")
    ax.set_title("Constraint-budget utilization", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0.0, 1.75)
    fig.tight_layout()
    fig.savefig(output / "constraint_budget_utilization.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def fmt_mean_sd(mean: float, deviation: float, digits: int = 1) -> str:
    return f"{mean:.{digits}f} ± {deviation:.{digits}f}"


def result_table(grouped) -> str:
    lines = [
        "| Task | Method | Success (%) | Δ success (pp) | Δ HF cost (%) | Δ torque RMS (%) | Δ power (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        for method in METHODS:
            success = mean_sd(values(grouped, task, method, "success_rate", 100.0))
            if method == "clean":
                success_delta = (0.0, 0.0)
                hf_delta = (0.0, 0.0)
                torque_delta = (0.0, 0.0)
                power_delta = (0.0, 0.0)
            else:
                success_delta = mean_sd(
                    paired_change(
                        grouped, task, method, "success_rate", percentage_points=True
                    )
                )
                hf_delta = mean_sd(paired_change(grouped, task, method, "mean_hf_cost"))
                torque_delta = mean_sd(paired_change(grouped, task, method, "torque_rms"))
                power_delta = mean_sd(
                    paired_change(grouped, task, method, "mean_absolute_power")
                )
            lines.append(
                "| "
                + " | ".join(
                    (
                        TASK_LABELS[task] if method == "clean" else "",
                        METHOD_LABELS[method],
                        fmt_mean_sd(*success),
                        fmt_mean_sd(*success_delta),
                        fmt_mean_sd(*hf_delta),
                        fmt_mean_sd(*torque_delta, digits=2),
                        fmt_mean_sd(*power_delta),
                    )
                )
                + " |"
            )
    return "\n".join(lines)


def write_combined_csv(rows: list[dict[str, str]], output: Path) -> None:
    fieldnames = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with (output / "combined_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_report(grouped, output: Path) -> None:
    load_budget_rows = []
    for task in TASKS:
        ratios = [
            float(row["mean_load_cost"]) / float(row["load_budget"])
            for row in grouped[(task, "ppo_lagrangian_load")]
        ]
        mean, deviation = mean_sd(ratios)
        load_budget_rows.append(
            f"| {TASK_LABELS[task]} | {100.0 * mean:.1f} ± {100.0 * deviation:.1f}% |"
        )

    report = f"""# Manipulation Safety Methods: Completed Matrix

## 1. Experiment scope

This report compares six safety mechanisms on four contact-rich manipulation tasks:

1. **Clean PPO** — unconstrained baseline.
2. **TD Reward** — transition-local load cost added as a reward penalty.
3. **FD Reward** — causal high-frequency torque cost added as a reward penalty.
4. **PPO-Lag Load** — PPO-Lagrangian constrained by transition-local actuator load.
5. **PPO-Lag HF** — PPO-Lagrangian constrained by causal high-frequency torque cost.
6. **Projection** — runtime action projection applied to the selected Clean PPO policy.

The final comparison contains four tasks × six methods × three training seeds = 72 held-out records. The newly completed run trained 36 policies (TD Reward, FD Reward, and PPO-Lag Load), evaluated Projection without retraining, and reused the earlier PPO-Lag HF policies. All final evaluations use seed 10000 with 128 environments and two episodes per environment.

The Clean PPO rows shared by the two source exports match exactly for every task, seed, and common metric. This verifies that the PPO-Lag HF rows use the same Clean checkpoints and held-out evaluation protocol. The older PPO-Lag HF export predates the physical-unit Torque-HF and Speed-HF fields, so this report uses the normalized HF cost that is available for all six methods rather than fabricating missing values.

## 2. How to read the results

- **Success rate:** complete task success; higher is better.
- **Episode return:** task reward; higher is better but only comparable within the same task.
- **Normalized HF cost:** normalized energy of the causal high-pass torque signal; lower is better.
- **Torque RMS:** overall simulated actuator torque magnitude; lower generally means less actuator loading.
- **Mean absolute power:** mean absolute simulated mechanical power; lower generally means less energetic and thermal load.

Bars show the mean across three training seeds, dots show individual seeds, and error bars show one sample standard deviation. Changes from Clean PPO are computed per matching seed before aggregation. Success uses percentage-point changes; continuous metrics use relative percentage changes. These are effect sizes, not statistical-significance claims.

## 3. Quantitative results

{result_table(grouped)}

For success, positive deltas are improvements. For HF cost, torque RMS, and power, negative deltas are improvements.

## 4. Main findings

### 4.1 No single method dominates all tasks

The experiment does not support a universal winner. Time-domain reward shaping gives the highest mean success on all three Factory tasks, but its safety effects are inconsistent. Frequency-domain methods can strongly suppress HF behavior, yet on Peg Insertion and Gear Meshing they often do so by losing task competence rather than learning a smoother successful strategy.

### 4.2 TD Reward improves task performance, not consistently safety

- Peg success rises by 15.9 pp on average, but the seed-to-seed deviation is 30.9 pp.
- Gear success rises by 7.0 pp and Nut success rises by 17.4 pp.
- HF cost is nearly unchanged on Peg, slightly worse on Gear, and 51.1% worse on Nut.
- Factory-task torque RMS remains essentially unchanged.

TD Reward therefore behaves primarily as a useful optimization regularizer in this implementation. It should not be described as reliable actuator-safety improvement.

### 4.3 PPO-Lag Load improves success but does not enforce the intended load boundary

PPO-Lag Load raises mean success by 2.9 pp on Peg, 14.1 pp on Gear, and 2.3 pp on Nut. However, Factory-task torque RMS changes by less than 0.02%, and the held-out normalized load cost remains above its calibrated budget:

| Task | Held-out load cost / budget |
|---|---:|
{chr(10).join(load_budget_rows)}

The approximately 111% utilization on all three Factory tasks means the constraint is not being satisfied there. The success gains are real effect-size observations, but they cannot be credited to successful load suppression.

### 4.4 Frequency methods are strongly task-dependent

- **Nut Threading is the positive case.** FD Reward improves success by 6.0 pp while reducing HF cost by 69.7% and power by 12.9%. PPO-Lag HF reduces HF cost by 87.8% and power by 35.9% with a 4.2 pp success loss.
- **Gear Meshing is the task-avoidance case.** FD Reward and PPO-Lag HF both reach 0% success while reducing HF cost by 57.8% and 88.9%, respectively. Lower activity is not a useful safety gain when the task is no longer solved.
- **Peg Insertion remains unstable.** FD Reward reaches only 1.3% success and does not reduce HF cost. PPO-Lag HF reaches 6.9% success and increases HF cost. PPO-Lag Load is the most stable safety-oriented variant on Peg, roughly preserving success while modestly reducing HF cost and power.

### 4.5 Runtime projection is mostly inactive on the Factory policies

Projection changes Peg, Gear, and Nut success by only +2.1, −1.6, and −0.7 pp, respectively, while HF cost and power also remain close to Clean PPO. This suggests that the current projection bounds rarely alter Clean PPO actions on these tasks. On Stack Cube, projection cuts episode return sharply without producing any complete success, so its apparent HF reduction is not useful evidence of improved control.

### 4.6 Stack Cube is still not a valid algorithm-comparison benchmark

Every method has 0% complete held-out success. Large reductions in HF cost, torque, or power therefore mostly indicate low activity or failure to progress. Stack Cube should remain in the engineering report, but it should be excluded from claims about the relative safety-performance quality of the algorithms until Clean PPO has stable non-zero task completion.

## 5. Overall conclusion

For the currently solved tasks, the most promising result is **FD Reward on Nut Threading**, because it improves mean success while substantially reducing HF behavior. **TD Reward** is the strongest task-performance method overall, but not a reliable safety method. **PPO-Lag Load** provides a favorable success profile but currently fails to enforce its load constraint. **PPO-Lag HF** demonstrates that the HF signal is optimizable, but only Nut Threading achieves a meaningful success–HF trade-off. **Action Projection** is too weak on the Factory policies and too damaging on Stack Cube under the present bounds.

With only three training seeds, these conclusions should be described as consistent effect-size patterns rather than statistically significant results.

## 6. Recommended next steps

1. Keep Peg Insertion, Gear Meshing, and Nut Threading as the diagnostic set; repair the Stack Cube baseline separately.
2. Recalibrate or strengthen the PPO-Lag Load dual update until the held-out cost approaches or falls below its budget.
3. On Nut Threading, sweep FD Reward weight and PPO-Lag HF budget to obtain a success–HF Pareto curve.
4. On Peg and Gear, add progress-conditioned or contact-phase-aware HF costs so inactivity cannot satisfy the objective.
5. Log physical-unit Torque HF and Speed HF for future PPO-Lag HF evaluations so all six methods can be compared on the final paper metrics without relying only on normalized cost.
6. Tune projection bounds from observed action and action-rate distributions rather than using one fixed bound across tasks.

## 7. Figures

### Success overview

![Held-out success](success_rate_overview.png)

### Changes from Clean PPO

![Paired relative effects](relative_effects.png)

### Constraint utilization

![Constraint budget utilization](constraint_budget_utilization.png)

### Per-task dashboards

- [Peg Insertion](peg_insertion_metrics.png)
- [Gear Meshing](gear_meshing_metrics.png)
- [Nut Threading](nut_threading_metrics.png)
- [Stack Cube](stack_cube_metrics.png)

## 8. Reproduction

From the repository root:

```bash
.venv-analysis/bin/python scripts/plot_manipulation_completion_results.py
```

The script validates seed completeness and exact Clean-PPO agreement between the two exports before combining them. It then writes the figures, this report, and `combined_results.csv`.
"""
    (output / "README.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_combined(args.completion_results, args.hf_results)
    grouped = group_rows(rows)
    plt = setup_plotting()
    success_overview(plt, grouped, args.output, args.dpi)
    relative_effects(plt, grouped, args.output, args.dpi)
    budget_utilization(plt, grouped, args.output, args.dpi)
    for task in TASKS:
        task_dashboard(plt, grouped, task, args.output, args.dpi)
    write_combined_csv(rows, args.output)
    write_report(grouped, args.output)
    print(json.dumps({"output": str(args.output), "rows": len(rows), "figures": 7}, indent=2))


if __name__ == "__main__":
    main()
