#!/usr/bin/env python3
"""Create the final paired nine-task hybrid PID report and PNG figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as stats
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/remote_exports/hybrid_pid_nine_tasks_20261214"
OUTPUT = ROOT / "figs/hybrid_pid_nine_tasks_final"
ROOTS = (
    DATA / "hybrid_pid_nine_tasks_v3",
    DATA / "hybrid_pid_nine_tasks_v3_loco_more",
    DATA / "hybrid_pid_nine_tasks_v3_manip",
)
TASKS = (
    "nominal", "aggressive", "abrupt", "push_recovery",
    "peg_insertion", "gear_meshing", "nut_threading", "open_drawer", "stack_cube",
)
LOCO = TASKS[:4]
MANIP = TASKS[4:]
LABEL = {
    "nominal": "Nominal", "aggressive": "Aggressive", "abrupt": "Abrupt",
    "push_recovery": "Push recovery", "peg_insertion": "Peg insertion",
    "gear_meshing": "Gear meshing", "nut_threading": "Nut threading",
    "open_drawer": "Open drawer", "stack_cube": "Stack cube",
}
CLEAN_COLOR = "#4C78A8"
HYBRID_COLOR = "#F28E2B"
GOOD_COLOR = "#257B70"
BAD_COLOR = "#C6504D"
SEED_COLORS = ("#2F4858", "#6A5379", "#8C6D31")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_data() -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    identities: set[tuple[str, int]] = set()
    for folder in ROOTS:
        for comparison_file in sorted(folder.glob("*_seed*/comparison.json")):
            comparison = read_json(comparison_file)
            task, seed = comparison["task"], int(comparison["seed"])
            identity = (task, seed)
            if identity in identities or task not in TASKS or seed not in (0, 1, 2):
                raise ValueError(f"unexpected or duplicate experiment: {identity}")
            identities.add(identity)
            job = comparison_file.parent
            clean = read_json(job / "clean_heldout/summary.json")
            selected = Path(comparison["hybrid_checkpoint"]).stem
            hybrid_file = job / "hybrid_heldout_selected" / selected / "summary.json"
            if not hybrid_file.is_file():
                hybrid_file = job / "hybrid_heldout/summary.json"
            hybrid = read_json(hybrid_file)
            metadata = read_json(job / "train/metadata.json")
            if comparison["status"] != "completed" or not (
                job / "train" / (selected + ".pt")
            ).is_file():
                raise ValueError(f"incomplete selected run: {identity}")
            if task in LOCO:
                if "validation_tracking_guard_passed" not in comparison:
                    raise ValueError(f"fall-only checkpoint selection: {identity}")
                for result in (clean, hybrid):
                    if int(result["terminations"]) + int(result["timeouts"]) != 256:
                        raise ValueError(f"wrong locomotion heldout episode count: {identity}")
            else:
                for result in (clean, hybrid):
                    if result["episodes"] != 256 or result["eval_seed"] != 10000:
                        raise ValueError(f"wrong manipulation heldout protocol: {identity}")
            for result, prefix in ((clean, "clean"), (hybrid, "hybrid")):
                for field, key in (
                    ("peak_cost", "mean_peak_excess_cost"),
                    ("contact_hf_cost", "mean_contact_hf_cost"),
                ):
                    if not math.isclose(
                        float(comparison[f"{prefix}_{field}"]), float(result[key]),
                        rel_tol=1e-9, abs_tol=1e-12,
                    ):
                        raise ValueError(f"comparison and heldout summary disagree: {identity}/{field}")
            grouped[task].append({
                "task": task, "seed": seed, "family": comparison["family"],
                "comparison": comparison, "clean": clean, "hybrid": hybrid,
                "selected_iteration": int(selected.split("_")[-1]),
                "max_iterations": int(metadata["max_iterations"]),
                "validation_guard": bool(comparison["success_guard_passed"]),
            })
    if identities != {(task, seed) for task in TASKS for seed in (0, 1, 2)}:
        raise ValueError(f"expected all 27 task/seed pairs, found {len(identities)}")
    for task in TASKS:
        grouped[task].sort(key=lambda row: row["seed"])
    return grouped


def field(row: dict, method: str, name: str) -> float:
    result = row[method]
    if name == "outcome":
        if row["family"] == "manipulation":
            return 100.0 * float(result["success_rate"])
        total = int(result["terminations"]) + int(result["timeouts"])
        return 100.0 * int(result["timeouts"]) / total
    mapping = {
        "xy": "mean_tracking_error_xy_m_s",
        "yaw": "mean_tracking_error_yaw_rad_s",
        "peak": "mean_peak_excess_cost",
        "contact_hf": "mean_contact_hf_cost",
        "torque_rms": (
            "mean_joint_torque_rms_nm" if row["family"] == "locomotion" else "torque_rms"
        ),
        "power": (
            "mean_absolute_mechanical_power_w" if row["family"] == "locomotion"
            else "mean_absolute_power"
        ),
        "torque_hf": "mean_torque_hf",
        "speed_hf": "mean_speed_hf",
        "return": "mean_episode_return",
        "stage": "mean_contact_stage",
    }
    return float(result[mapping[name]])


def paired_delta(rows: list[dict], name: str, *, points: bool = False) -> list[float]:
    changes = []
    for row in rows:
        clean = field(row, "clean", name)
        hybrid = field(row, "hybrid", name)
        if points:
            changes.append(hybrid - clean)
        elif clean > 0:
            changes.append(100.0 * (hybrid / clean - 1.0))
        else:
            raise ValueError(f"cannot compute relative change from zero: {row['task']}/{name}")
    return changes


def mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("empty seed values")
    return stats.mean(values), stats.stdev(values) if len(values) > 1 else 0.0


def configure_plotting():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/safe_humanoid_mplconfig")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.alpha": 0.18, "grid.linewidth": 0.7,
        "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def save(fig, path: Path, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    import matplotlib.pyplot as plt
    plt.close(fig)


def absolute_bars(ax, tasks: tuple[str, ...], grouped: dict, metric: str,
                  title: str, *, scale: float = 1.0) -> None:
    import numpy as np

    x = np.arange(len(tasks))
    width = 0.34
    for offset, method, color, legend in (
        (-width / 2, "clean", CLEAN_COLOR, "Clean PPO"),
        (+width / 2, "hybrid", HYBRID_COLOR, "Hybrid PID"),
    ):
        samples = [[field(row, method, metric) * scale for row in grouped[task]] for task in tasks]
        means = [mean_sd(values)[0] for values in samples]
        sds = [mean_sd(values)[1] for values in samples]
        ax.bar(x + offset, means, width=width, color=color, alpha=0.9,
               yerr=sds, capsize=2.5, label=legend,
               error_kw={"ecolor": "#303030", "elinewidth": 0.8})
        for index, values in enumerate(samples):
            for seed, value in enumerate(values):
                ax.scatter(x[index] + offset + (seed - 1) * 0.035, value,
                           s=15, c="white", edgecolors="#303030", linewidths=0.5, zorder=4)
    ax.set_xticks(x, [LABEL[task].replace(" ", "\n") for task in tasks])
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))


def plot_outcomes(grouped: dict, output: Path, dpi: int, plt) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6), constrained_layout=True)
    for ax, metric, title in zip(
        axes, ("outcome", "xy", "yaw"),
        ("Survival (%)", "XY tracking error (m/s)", "Yaw tracking error (rad/s)"),
        strict=True,
    ):
        absolute_bars(ax, LOCO, grouped, metric, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Locomotion task performance | heldout", y=1.12, fontsize=15, weight="bold")
    save(fig, output / "locomotion_performance.png", dpi)

    fig, ax = plt.subplots(figsize=(10.8, 4.8), constrained_layout=True)
    absolute_bars(ax, MANIP, grouped, "outcome", "Complete task success (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper left", ncol=2)
    fig.suptitle("Contact-rich manipulation | heldout", fontsize=15, weight="bold")
    save(fig, output / "manipulation_success.png", dpi)


def paired_panel(ax, tasks: tuple[str, ...], grouped: dict, metric: str,
                 title: str, *, axes_labels: bool = True) -> None:
    import numpy as np

    y = np.arange(len(tasks))[::-1]
    means = [mean_sd(paired_delta(grouped[task], metric))[0] for task in tasks]
    sds = [mean_sd(paired_delta(grouped[task], metric))[1] for task in tasks]
    colors = [GOOD_COLOR if value <= 0 else BAD_COLOR for value in means]
    bars = ax.barh(y, means, height=0.62, color=colors, alpha=0.84)
    ax.errorbar(means, y, xerr=sds, fmt="none", ecolor="#262626",
                elinewidth=0.9, capsize=2.5, zorder=3)
    for index, task in enumerate(tasks):
        for seed, value in enumerate(paired_delta(grouped[task], metric)):
            ax.scatter(value, y[index] + (seed - 1) * 0.12, s=18,
                       facecolor="white", edgecolor="#252525", linewidth=0.65, zorder=4)
        if sum(row["validation_guard"] for row in grouped[task]) != 3:
            bars[index].set_hatch("///")
            bars[index].set_edgecolor("#292929")
    ax.axvline(0, color="#303030", linewidth=1.0)
    ax.set_yticks(y, [LABEL[task] for task in tasks] if axes_labels else [""] * len(tasks))
    ax.set_xlabel("Change from matched Clean PPO (%)")
    ax.set_title(title)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    if len(tasks) == 9:
        ax.axhline(4.5, color="#AAAAAA", linewidth=0.8)


def plot_paired(grouped: dict, output: Path, dpi: int, plt) -> None:
    specs = (
        ("paired_constraint_costs.png", TASKS, "peak", "contact_hf",
         "Peak excess cost", "Contact-weighted HF cost", "Constraint-cost changes"),
        ("paired_actuator_load.png", TASKS, "torque_rms", "power",
         "Torque RMS", "Mean absolute power", "Actuator-load changes"),
        ("manipulation_physical_hf.png", MANIP, "torque_hf", "speed_hf",
         "Physical-unit torque HF", "Joint-speed HF", "Manipulation high-frequency behavior"),
    )
    for filename, tasks, left, right, left_title, right_title, overall_title in specs:
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0 if len(tasks) == 9 else 4.6),
                                 constrained_layout=True)
        paired_panel(axes[0], tasks, grouped, left, left_title)
        paired_panel(axes[1], tasks, grouped, right, right_title, axes_labels=False)
        fig.suptitle(overall_title + " | paired seed effects", fontsize=15, weight="bold")
        save(fig, output / filename, dpi)


def plot_guard_and_selection(grouped: dict, output: Path, dpi: int, plt) -> None:
    import numpy as np
    from matplotlib.colors import ListedColormap

    matrix = np.array([[int(row["validation_guard"]) for row in grouped[task]] for task in TASKS])
    fig, ax = plt.subplots(figsize=(6.8, 6.1), constrained_layout=True)
    ax.imshow(matrix, cmap=ListedColormap(["#F3C7C4", "#BCDCD3"]), vmin=0, vmax=1,
              aspect="auto")
    ax.set_xticks(range(3), ["Seed 0", "Seed 1", "Seed 2"])
    ax.set_yticks(range(9), [LABEL[task] for task in TASKS])
    ax.axhline(3.5, color="white", linewidth=2)
    for i in range(9):
        for j in range(3):
            ax.text(j, i, "PASS" if matrix[i, j] else "FAIL", ha="center",
                    va="center", fontsize=9, color="#26342F", weight="bold")
    ax.tick_params(length=0)
    ax.grid(False)
    fig.suptitle("Validation task-performance guard", fontsize=15, weight="bold")
    save(fig, output / "validation_guard.png", dpi)

    fig, ax = plt.subplots(figsize=(8.0, 6.1), constrained_layout=True)
    for i, task in enumerate(TASKS):
        y = 8 - i
        values = [100.0 * (row["selected_iteration"] + 1) / row["max_iterations"]
                  for row in grouped[task]]
        ax.hlines(y, min(values), max(values), color="#BCC7CD", linewidth=3, zorder=1)
        for seed, value in enumerate(values):
            ax.scatter(value, y + (seed - 1) * 0.13, s=58,
                       color=SEED_COLORS[seed], edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_yticks(range(8, -1, -1), [LABEL[task] for task in TASKS])
    ax.set_xlim(0, 103)
    ax.set_xlabel("Selected checkpoint / available fine-tuning updates (%)")
    ax.axhline(4.5, color="#AAAAAA", linewidth=0.8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.legend(
        [plt.Line2D([], [], marker="o", linestyle="", color=color, markersize=7)
         for color in SEED_COLORS], ["Seed 0", "Seed 1", "Seed 2"],
        loc="lower right", ncol=3,
    )
    fig.suptitle("When validation selected the policy", fontsize=15, weight="bold")
    save(fig, output / "selected_checkpoint_stage.png", dpi)


def plot_dashboards(grouped: dict, output: Path, dpi: int, plt) -> None:
    for task in TASKS:
        if task in LOCO:
            metrics = (
                ("outcome", "Survival (%)"), ("xy", "XY error (m/s)"),
                ("yaw", "Yaw error (rad/s)"), ("peak", "Peak excess cost"),
                ("contact_hf", "Weighted HF cost"),
                ("torque_rms", "Torque RMS (N m)"), ("power", "Mean power (W)"),
            )
        else:
            metrics = (
                ("outcome", "Success (%)"), ("torque_hf", "Torque HF (N² m²)"),
                ("speed_hf", "Speed HF (rad²/s²)"), ("peak", "Peak excess cost"),
                ("contact_hf", "Weighted HF cost"),
                ("torque_rms", "Torque RMS (N m)"), ("power", "Mean power (W)"),
            )
        fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.4), constrained_layout=True)
        legend_ax = axes[0, 0]
        legend_ax.axis("off")
        legend_ax.legend(
            [plt.Rectangle((0, 0), 1, 1, color=CLEAN_COLOR),
             plt.Rectangle((0, 0), 1, 1, color=HYBRID_COLOR)],
            ["Clean PPO", "Hybrid PID"], loc="center", fontsize=13,
        )
        for ax, (metric, title) in zip(list(axes.flat)[1:], metrics, strict=True):
            absolute_bars(ax, (task,), grouped, metric, title)
            ax.set_xticklabels([""])
        guard = sum(row["validation_guard"] for row in grouped[task])
        fig.suptitle(f"{LABEL[task]} | validation guard {guard}/3", fontsize=16, weight="bold")
        save(fig, output / f"{task}_metrics.png", dpi)


def formatted(values: list[float], *, digits: int = 1, sign: bool = False) -> str:
    mean, sd = mean_sd(values)
    spec = f"{'+' if sign else ''}.{digits}f"
    return f"{format(mean, spec)} ± {sd:.{digits}f}"


def aggregate(grouped: dict, output: Path) -> None:
    rows = []
    for task in TASKS:
        seeds = grouped[task]
        row = {
            "task": task, "family": seeds[0]["family"],
            "validation_guard_passed": sum(seed["validation_guard"] for seed in seeds),
            "selected_checkpoints": ";".join(
                f"seed{seed['seed']}:model_{seed['selected_iteration']}" for seed in seeds
            ),
        }
        metrics = ("outcome", "peak", "contact_hf", "torque_rms", "power")
        metrics += ("xy", "yaw") if task in LOCO else ("torque_hf", "speed_hf", "stage")
        for metric in metrics:
            for method in ("clean", "hybrid"):
                mean, sd = mean_sd([field(seed, method, metric) for seed in seeds])
                row[f"{method}_{metric}_mean"] = mean
                row[f"{method}_{metric}_sd"] = sd
            if metric != "stage":
                values = paired_delta(seeds, metric, points=(metric == "outcome"))
                mean, sd = mean_sd(values)
                row[f"delta_{metric}_{'pp' if metric == 'outcome' else 'pct'}_mean"] = mean
                row[f"delta_{metric}_{'pp' if metric == 'outcome' else 'pct'}_sd"] = sd
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "task_aggregate.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(grouped: dict, output: Path) -> None:
    def vals(task: str, method: str, metric: str) -> list[float]:
        return [field(row, method, metric) for row in grouped[task]]

    def delta(task: str, metric: str, *, points: bool = False) -> str:
        return formatted(paired_delta(grouped[task], metric, points=points), sign=True)

    def pair(task: str, metric: str, digits: int = 1) -> str:
        return (
            f"{formatted(vals(task, 'clean', metric), digits=digits)} → "
            f"{formatted(vals(task, 'hybrid', metric), digits=digits)}"
        )

    guard = lambda task: f"{sum(row['validation_guard'] for row in grouped[task])}/3"
    model_zero = sum(
        row["selected_iteration"] == 0 for task in TASKS for row in grouped[task]
    )
    clean_peg_stage = stats.mean(vals("peg_insertion", "clean", "stage"))
    hybrid_peg_stage = stats.mean(vals("peg_insertion", "hybrid", "stage"))
    lines = [
        "# Hybrid PID PPO-Lagrangian: nine-task heldout study", "",
        "## 1. Scope and protocol", "",
        "This exploratory study fine-tunes matched pretrained Clean PPO policies with a success-preserving, contact-stage-weighted, two-constraint PID PPO-Lagrangian controller. Four Unitree G1 locomotion tasks and five contact-rich manipulation tasks each use three training seeds (0, 1, 2), giving **27 new hybrid training runs**. Each run has one paired Clean reference checkpoint. All 27 training, validation, and heldout jobs completed; the remote matrix reported zero failed jobs.",
        "",
        "The two transition costs are (i) mean squared excess above a research soft torque bound of 0.8 times the simulator effort limit, averaged over the highest 20% of joints, and (ii) mean squared causal high-pass torque after normalization by the same bound. The second cost is multiplied by `1 + 2q`, where `q ∈ [0,1]` is a causal geometric or state-based contact-stage **proxy** on manipulation tasks. G1 uses `q = 0`. This proxy is not measured contact force. The high-pass filter is second-order Butterworth with 25 Hz cutoff at 200 Hz physics on G1 and 15 Hz cutoff at 120 Hz physics on manipulation.",
        "",
        "The task reward is unchanged. Clean PPO supplies the actor, reward critic, compatible Adam moments, and a capped final learning rate; the two cost critics and two PID dual variables start fresh. The Clean constraint budgets are 95% of stochastic Clean calibration costs on successful episodes where at least five such episodes exist. Calibration uses 64 environments × 1 episode at seed 9500. Checkpoint selection uses deterministic validation at seed 9000 with 64 environments × 1 episode. Heldout comparison uses deterministic actions at seed 10000 with 128 environments × 2 episodes, or **256 paired episodes per task and training seed**.",
        "",
        "Validation accepts a checkpoint only if its task outcome falls by no more than 5 percentage points relative to matched Clean. G1 additionally requires both XY and yaw tracking errors to remain within the greater of 10% of Clean or 0.02 m/s and 0.05 rad/s, respectively. Among feasible checkpoints, the pipeline minimizes the worse of the two Clean-relative costs. A failed guard is recorded rather than hidden. For G1, the outcome column is **survival to time limit**, not a command-tracking success score; manipulation uses complete task success. Validation guard counts are not statistical tests.",
        "",
        "## 2. Heldout results", "",
        "Changes in continuous metrics are computed per matched training seed as `100 × (Hybrid − Clean) / Clean`, then shown as mean ± sample SD over three seeds. Outcome changes use percentage points. Lower tracking error and lower costs are favorable; higher survival or success is favorable. No cross-robot absolute metric is averaged.",
        "",
        "### Locomotion", "",
        "| Task | Survival: Clean → Hybrid (%) | XY error Δ% | Yaw error Δ% | Peak cost Δ% | Weighted HF Δ% | Guard |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in LOCO:
        lines.append(
            f"| {LABEL[task]} | {pair(task, 'outcome')} | {delta(task, 'xy')} | "
            f"{delta(task, 'yaw')} | {delta(task, 'peak')} | "
            f"{delta(task, 'contact_hf')} | {guard(task)} |"
        )
    lines += [
        "", "### Manipulation", "",
        "| Task | Success: Clean → Hybrid (%) | Peak cost Δ% | Weighted HF Δ% | Torque HF Δ% | Speed HF Δ% | Guard |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in MANIP:
        lines.append(
            f"| {LABEL[task]} | {pair(task, 'outcome')} | "
            f"{delta(task, 'peak')} | {delta(task, 'contact_hf')} | "
            f"{delta(task, 'torque_hf')} | {delta(task, 'speed_hf')} | {guard(task)} |"
        )
    lines += [
        "", "`Torque HF` and `Speed HF` in the manipulation table are physical-unit mean squared high-pass signals (N²·m² and rad²/s²), without the stage weight. The weighted HF cost is dimensionless. Physical-unit online HF signals were not retained for G1 in this experiment, so they are not imputed into its table.",
        "", "### Overall actuator load", "",
        "| Task | Torque RMS Δ% | Mean absolute power Δ% |",
        "|---|---:|---:|",
    ]
    for task in TASKS:
        lines.append(f"| {LABEL[task]} | {delta(task, 'torque_rms')} | {delta(task, 'power')} |")
    lines += [
        "", "## 3. Main findings", "",
        "### 3.1 Best positive case: Peg Insertion", "",
        f"Peg success rises by **{delta('peg_insertion', 'outcome', points=True)} pp** (all three seeds improve), while peak-excess cost falls by **{delta('peg_insertion', 'peak')}%**. Physical-unit torque HF falls by **{delta('peg_insertion', 'torque_hf')}%** and speed HF by **{delta('peg_insertion', 'speed_hf')}%**, with both decreasing in all three seeds. The stage-weighted HF cost falls by {delta('peg_insertion', 'contact_hf')}% on average, but one seed increases. The mean contact-stage proxy rises from {clean_peg_stage:.3f} to {hybrid_peg_stage:.3f}; stronger emphasis on later task stages can make weighted cost and raw physical HF move differently. Torque RMS changes little. This is the strongest safety–task-performance combination in this batch, subject to the extra-fine-tuning control limitation below.",
        "", "### 3.2 Locomotion is task-dependent", "",
        f"Nominal retains 100% survival in both methods, with peak cost {delta('nominal', 'peak')}% and weighted HF {delta('nominal', 'contact_hf')}%; mean power falls {delta('nominal', 'power')}%. XY tracking is roughly unchanged on average ({delta('nominal', 'xy')}%), while yaw error improves on average ({delta('nominal', 'yaw')}%). All three selected checkpoints pass the validation guard.",
        "",
        f"Push Recovery also retains 100% survival, with peak cost {delta('push_recovery', 'peak')}% and HF {delta('push_recovery', 'contact_hf')}%. However, torque RMS **increases** {delta('push_recovery', 'torque_rms')}%: suppressing a top-joint excess cost is not equivalent to reducing overall RMS torque. The guard prevented a low-activity checkpoint with much worse XY tracking from being selected.",
        "",
        f"Aggressive survival rises by {delta('aggressive', 'outcome', points=True)} pp, but the seed SD is large and the gain is dominated by one seed. Peak cost **rises** {delta('aggressive', 'peak')}%, so this is not a broad safety improvement. Abrupt has only {guard('abrupt')} validation passes: two Clean seeds and their hybrid policies have zero heldout survival. Its mean cost and tracking changes therefore do not establish a reliable success-preserving safety win.",
        "", "### 3.3 Manipulation failures and limits", "",
        f"Gear Meshing success changes by {delta('gear_meshing', 'outcome', points=True)} pp and weighted HF **increases** {delta('gear_meshing', 'contact_hf')}%; raw torque HF also rises {delta('gear_meshing', 'torque_hf')}%. Nut Threading gains {delta('nut_threading', 'outcome', points=True)} pp success, but weighted HF rises {delta('nut_threading', 'contact_hf')}% and raw torque HF rises {delta('nut_threading', 'torque_hf')}%. For both Factory tasks, peak-excess cost is essentially flat at approximately 0.0625 across the three seeds, above their 95%-of-Clean peak budgets; this peak metric needs sensitivity checks before claiming effective constraint satisfaction.",
        "",
        f"Open Drawer remains at 100% success. Weighted HF falls {delta('open_drawer', 'contact_hf')}%, while physical-unit torque HF changes {delta('open_drawer', 'torque_hf')}% with mixed seed directions. Its selected checkpoint is `model_0` in all three seeds, so it provides little evidence of sustained constrained optimization. Stack Cube remains at **0% complete success** for Clean and hybrid in all seeds; its lower costs do not demonstrate safer successful manipulation, and the success-preservation guard fails 0/3 times.",
        "", "### 3.4 What checkpoint selection actually used", "",
        f"Validation chose `model_0` in **{model_zero}/27** runs. This is the checkpoint after the first hybrid optimizer update, especially common for Gear Meshing, Nut Threading, and Open Drawer. Figures and tables report the selected policy rather than the final training checkpoint. An early selected checkpoint can be useful for avoiding collapse, but gains from these runs should not be attributed to many iterations of active dual-constraint training. The selected-checkpoint figure makes this visible.",
        "", "## 4. Interpretation limits", "",
        "1. **No equal-total-training-budget control:** Hybrid policies receive extra updates after pretrained Clean PPO. A matched Clean continuation is needed before improvements can be causally attributed to the dual-constraint algorithm rather than additional PPO training or checkpoint selection.",
        "2. **Three training seeds and one heldout seed:** Seed SD describes variation across trained policies. The 256 episodes per seed are correlated evaluations of one policy and do not create 256 independent algorithm replicates. No significance claim is made.",
        "3. **Validation versus heldout:** Selection uses a separate validation seed. The guard is a selection rule, not a guaranteed deployment constraint. Outcome and tracking must still be read from heldout results.",
        "4. **Metric scope:** The torque bound is a simulator research threshold. Torque estimates, mechanical power, and filtered signals are simulation proxies, not calibrated motor measurements or hardware safety guarantees. The contact stage is a geometry/state proxy, not measured force.",
        "5. **Low or zero baseline competence:** Abrupt and Stack Cube have weak or zero Clean survival/success for some seeds. Low activity, early failure, or shorter episodes can lower average actuator metrics without useful task execution.",
        "6. **Calibration distribution:** Budgets come from stochastic Clean actions, while the reported heldout metrics come from deterministic inference. A heldout cost/budget ratio is therefore diagnostic, not a formal proof of the on-policy CMDP constraint.",
        "", "## 5. Recommended next experiments", "",
        "1. Run **matched Clean continuation** from the same starting checkpoints with the same additional update counts and the same validation-selection rule. This isolates the effect of the dual constraints from extra training.",
        "2. Prioritize Peg Insertion for a controlled budget and contact-weight sweep; monitor complete success, unweighted physical-unit torque/speed HF, and the stage-proxy distribution together.",
        "3. Diagnose Gear Meshing and Nut Threading peak-excess signal sensitivity and inspect whether dual multipliers respond to nontrivial cost variation. Avoid claiming peak-limit enforcement while their cost remains flat.",
        "4. Repair a nonzero-success Stack Cube baseline before using it as evidence for safety–performance trade-offs. For Abrupt, strengthen baseline competence and report per-seed survival explicitly.",
        "", "## 6. Figures and data", "",
        "- [Locomotion task performance](locomotion_performance.png) and [manipulation success](manipulation_success.png): absolute heldout means, seed SD, and seed dots.",
        "- [Constraint-cost changes](paired_constraint_costs.png), [actuator-load changes](paired_actuator_load.png), and [manipulation physical HF changes](manipulation_physical_hf.png): paired percentage changes; negative is favorable, hatched bars indicate fewer than three validation-guard passes.",
        "- [Validation guard](validation_guard.png) and [selected checkpoint stage](selected_checkpoint_stage.png): robustness and early-selection diagnostics.",
        "- Per-task seven-metric dashboards: " + ", ".join(f"[{LABEL[task]}]({task}_metrics.png)" for task in TASKS) + ".",
        "- Machine-readable [task aggregates](task_aggregate.csv); source paired seeds in [`artifacts/analysis/hybrid_pid_nine_tasks_20261214/paired_seeds.csv`](../../artifacts/analysis/hybrid_pid_nine_tasks_20261214/paired_seeds.csv).",
        "", "All bars are three-seed means, whiskers are one sample SD, and white dots are individual seeds. Relative changes are computed per matched seed before aggregation. The nine dashboards show absolute metrics; compare absolute values only within the same task and robot.",
        "", "Regenerate from the repository root:", "",
        "```bash", ".venv-analysis/bin/python scripts/plot_hybrid_pid_results.py", "```", "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    grouped = read_data()
    plt = configure_plotting()
    plot_outcomes(grouped, output, args.dpi, plt)
    plot_paired(grouped, output, args.dpi, plt)
    plot_guard_and_selection(grouped, output, args.dpi, plt)
    plot_dashboards(grouped, output, args.dpi, plt)
    aggregate(grouped, output)
    report(grouped, output)
    print(f"Wrote 16 PNG figures, aggregate CSV, and report to {output}")


if __name__ == "__main__":
    main()
