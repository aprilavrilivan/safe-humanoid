#!/usr/bin/env python3
"""Rebuild the eight-task, three-panel heatmap with the hybrid PID column."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
HISTORICAL_G1 = SOURCE / "results/locomotion_baselines/experiment_results_composite_scores.csv"
HISTORICAL_MANIP = SOURCE / "results/manipulation_baselines/completion_v1_final/combined_results.csv"
HYBRID_PAIRS = SOURCE / "results/hybrid_pid_nine_tasks/analysis/paired_seeds.csv"
HYBRID_EVALS = SOURCE / "artifacts/remote_exports/hybrid_pid_nine_tasks_20261214/hybrid_pid_nine_tasks_v3_manip"

TASKS = (
    "nominal", "aggressive", "abrupt", "push_recovery",
    "peg_insertion", "gear_meshing", "nut_threading", "stack_cube",
)
TASK_LABELS = (
    "Nominal", "Aggressive", "Abrupt", "Push Recovery",
    "Peg Insertion", "Gear Meshing", "Nut Threading", "Stack Cube†",
)
METHODS = (
    "clean", "td_reward", "fd_reward", "td_constraint", "hf_constraint",
    "action_projection", "hybrid_pid",
)
METHOD_LABELS = (
    "Clean PPO", "TD Reward", "FD Reward", "TD Constraint",
    "HF Constraint", "Action Projection", "Hybrid PID\nPPO-Lag",
)
OLD_MANIP_METHODS = {
    "clean": "clean", "td_reward": "td_reward", "fd_reward": "fd_reward",
    "td_constraint": "ppo_lagrangian_load",
    "hf_constraint": "ppo_lagrangian_hf",
    "action_projection": "action_projection",
}
SECTIONS = ("tracking", "load", "hf")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(values: list[float]) -> tuple[float, float]:
    assert len(values) == 3
    return statistics.mean(values), statistics.stdev(values)


def score_data() -> list[dict]:
    old_g1 = {
        (r["task"], r["method"], r["section"]): r
        for r in read_csv(HISTORICAL_G1) if r["record_type"] == "summary"
    }
    old_manip = {
        (r["task"], r["method"], int(r["seed"])): r
        for r in read_csv(HISTORICAL_MANIP)
    }
    pairs = {
        (r["task"], int(r["seed"])): r for r in read_csv(HYBRID_PAIRS)
    }
    assert len(pairs) == 27
    cells: list[dict] = []

    for section in SECTIONS:
        for task in TASKS:
            for method in METHODS:
                values: list[float] = []
                source = ""
                status = "available"
                if task in TASKS[:4] and method != "hybrid_pid":
                    row = old_g1[(task, "clean_ppo" if method == "clean" else method, section)]
                    values = [
                        float(r["composite_score"])
                        for r in read_csv(HISTORICAL_G1)
                        if r["record_type"] == "seed" and r["task"] == task
                        and r["method"] == ("clean_ppo" if method == "clean" else method)
                        and r["section"] == section
                    ]
                    source = str(HISTORICAL_G1.relative_to(SOURCE))
                    assert abs(summarize(values)[0] - float(row["mean"])) < 1e-7
                    assert abs(summarize(values)[1] - float(row["sample_sd_ddof1"])) < 1e-7
                elif task in TASKS[4:] and method != "hybrid_pid":
                    for seed in (0, 1, 2):
                        old = old_manip[(task, OLD_MANIP_METHODS[method], seed)]
                        clean = old_manip[(task, "clean", seed)]
                        if section == "tracking":
                            denominator = 1 - float(clean["success_rate"])
                            numerator = 1 - float(old["success_rate"])
                            # The original heatmap used failure rate, so zero
                            # Stack Cube success produces a score of 100.
                            value = 100 * numerator / denominator
                        elif section == "load":
                            value = 50 * (
                                float(old["torque_rms"]) / float(clean["torque_rms"])
                                + float(old["mean_absolute_power"]) / float(clean["mean_absolute_power"])
                            )
                        else:
                            value = 100 * float(old["mean_hf_cost"]) / float(clean["mean_hf_cost"])
                        values.append(value)
                    source = str(HISTORICAL_MANIP.relative_to(SOURCE))
                elif method == "hybrid_pid" and task in TASKS[:4]:
                    if section == "hf":
                        status = "not_retained"
                    else:
                        for seed in (0, 1, 2):
                            p = pairs[(task, seed)]
                            if section == "tracking":
                                value = 50 * (
                                    float(p["hybrid_tracking_xy"]) / float(p["clean_tracking_xy"])
                                    + float(p["hybrid_tracking_yaw"]) / float(p["clean_tracking_yaw"])
                                )
                            else:
                                value = 50 * (
                                    float(p["hybrid_torque_rms"]) / float(p["clean_torque_rms"])
                                    + float(p["hybrid_power"]) / float(p["clean_power"])
                                )
                            values.append(value)
                        source = str(HYBRID_PAIRS.relative_to(SOURCE))
                else:
                    for seed in (0, 1, 2):
                        p = pairs[(task, seed)]
                        clean = old_manip[(task, "clean", seed)]
                        if section == "tracking":
                            assert float(p["clean_success"]) == float(clean["success_rate"])
                            value = 100 * (1 - float(p["hybrid_success"])) / (1 - float(p["clean_success"]))
                        elif section == "load":
                            assert float(p["clean_torque_rms"]) == float(clean["torque_rms"])
                            assert float(p["clean_power"]) == float(clean["mean_absolute_power"])
                            value = 50 * (
                                float(p["hybrid_torque_rms"]) / float(p["clean_torque_rms"])
                                + float(p["hybrid_power"]) / float(p["clean_power"])
                            )
                        else:
                            # The new contact-stage-weighted cost is not the
                            # historical manipulation HF metric. Its heldout
                            # summary also retains the unweighted cost.
                            path = HYBRID_EVALS / f"{task}_seed{seed}/hybrid_heldout/summary.json"
                            evaluation = json.loads(path.read_text(encoding="utf-8"))
                            clean_path = HYBRID_EVALS / f"{task}_seed{seed}/clean_heldout/summary.json"
                            clean_eval = json.loads(clean_path.read_text(encoding="utf-8"))
                            assert clean_eval["mean_hf_cost"] == float(clean["mean_hf_cost"])
                            assert evaluation["train_seed"] == seed and evaluation["eval_seed"] == 10000
                            value = 100 * float(evaluation["mean_hf_cost"]) / float(clean_eval["mean_hf_cost"])
                        values.append(value)
                    source = str((HYBRID_EVALS if section == "hf" else HYBRID_PAIRS).relative_to(SOURCE))

                if status == "available":
                    mean, sd = summarize(values)
                    assert all(np.isfinite(values))
                else:
                    mean = sd = None
                cells.append({
                    "panel": section, "task": task, "method": method,
                    "seed0": values[0] if values else "",
                    "seed1": values[1] if values else "",
                    "seed2": values[2] if values else "",
                    "mean": mean if mean is not None else "",
                    "sample_sd": sd if sd is not None else "",
                    "status": status, "source": source,
                })
    return cells


def render(cells: list[dict]) -> None:
    index = {(r["panel"], r["task"], r["method"]): r for r in cells}
    cmap = LinearSegmentedColormap.from_list(
        "original_heatmap", [(0.0, "#50b185"), (0.5, "#f1f2f2"), (1.0, "#dc7878")]
    )
    cmap.set_bad("#e6e6e6")
    norm = TwoSlopeNorm(vmin=0, vcenter=100, vmax=300)
    fig, axes = plt.subplots(1, 3, figsize=(24.3, 8.75), gridspec_kw={"wspace": 0.045})
    fig.subplots_adjust(left=0.068, right=0.958, top=0.91, bottom=0.26)
    titles = ("A. Task Performance", "B. Actuator Load", "C. High-Frequency Behavior")

    for ax, section, title in zip(axes, SECTIONS, titles):
        matrix = np.array([
            [float(index[(section, task, method)]["mean"])
             if index[(section, task, method)]["status"] == "available" else np.nan
             for method in METHODS]
            for task in TASKS
        ])
        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        ax.set_title(title, fontsize=17, fontweight="bold", pad=11)
        ax.set_xticks(range(7), METHOD_LABELS, rotation=45, ha="right", fontsize=10, fontweight="bold")
        ax.set_yticks(range(8), TASK_LABELS if section == "tracking" else [""] * 8,
                      fontsize=11, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-.5, 7, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
        ax.grid(which="minor", color="#cccccc", linewidth=.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, task in enumerate(TASKS):
            for j, method in enumerate(METHODS):
                record = index[(section, task, method)]
                if record["status"] != "available":
                    ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor="#e6e6e6",
                                           hatch="///", edgecolor="#b8b8b8", linewidth=.4))
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=10, fontweight="bold")
                    continue
                label = f'{record["mean"]:.1f}\n±{record["sample_sd"]:.1f}'
                ax.text(j, i, label, ha="center", va="center", fontsize=9.6,
                        fontweight="bold", color="#222222", linespacing=1.3)
        ax.add_patch(Rectangle((5.5, -.5), 1, 8, fill=False,
                               edgecolor="#364c69", linewidth=1.75))

    cax = fig.add_axes([.965, .26, .012, .65])
    colorbar = fig.colorbar(im, cax=cax, ticks=[0, 50, 100, 150, 200, 250, 300])
    colorbar.set_label("Normalized score\n(Clean PPO = 100)", fontsize=12, fontweight="bold")
    colorbar.ax.tick_params(labelsize=10)
    fig.text(.068, .108,
             "Mean ± sample SD across 3 matched training seeds; lower scores are better. "
             "G1 performance = XY/yaw tracking error; manipulation performance = failure rate.",
             fontsize=10.3, color="#333333")
    fig.text(.068, .081,
             "N/A: hybrid G1 offline 25–100 Hz torque/speed spectra were not retained. "
             "Manipulation HF uses the original unweighted causal HF cost.",
             fontsize=10.3, color="#333333")
    fig.text(.068, .054,
             "† Stack Cube: Clean and Hybrid success = 0%; a score of 100 indicates unchanged failure, "
             "not task competence. Open Drawer is excluded to preserve the original 8 tasks.",
             fontsize=10.3, color="#333333")
    fig.text(.068, .027,
             "G1 historical columns use 20 heldout episodes/seed; Hybrid uses 256 paired episodes/seed. "
             "Cross-column G1 comparisons therefore include an evaluation-size difference.",
             fontsize=10.3, color="#333333")
    fig.savefig(ROOT / "safe_humanoid_heatmap_hybrid_pid.png", dpi=180, facecolor="white")
    fig.savefig(ROOT / "safe_humanoid_heatmap_hybrid_pid.pdf", facecolor="white")
    plt.close(fig)


def main() -> None:
    cells = score_data()
    with (ROOT / "safe_humanoid_heatmap_values.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    render(cells)
    print(f"Wrote 3 panels × 8 tasks × 7 methods = {len(cells)} cells")
    for r in cells:
        if r["method"] == "hybrid_pid":
            value = "N/A" if r["status"] != "available" else f'{r["mean"]:.1f} ± {r["sample_sd"]:.1f}'
            print(r["panel"], r["task"], value)


if __name__ == "__main__":
    main()
