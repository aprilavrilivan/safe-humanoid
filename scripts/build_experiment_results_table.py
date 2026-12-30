#!/usr/bin/env python3
"""Rebuild the normalized composite-score table from per-seed evaluations.

Tracking uses the two metrics retained by every historical evaluation: planar
XY velocity-error magnitude and yaw-rate error. Load and HF scores preserve the
existing per-seed held-out evaluation definitions.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "locomotion_baselines"
LATEX_OUTPUT = RESULTS_DIR / "experiment_results.tex"
CSV_OUTPUT = RESULTS_DIR / "experiment_results_composite_scores.csv"
AUDIT_OUTPUT = RESULTS_DIR / "experiment_results_data_audit.md"

TASKS = ("nominal", "aggressive", "abrupt", "push_recovery")
TASK_LABELS = {
    "nominal": "Nominal",
    "aggressive": "Aggressive",
    "abrupt": "Abrupt",
    "push_recovery": "Push Recovery",
}
MANIPULATION_TASKS = ("Peg Insertion", "Gear Meshing", "Nut Threading", "Stack Cube")
SEEDS = (0, 1, 2)

METHODS = (
    "clean_ppo",
    "td_reward",
    "fd_reward",
    "td_constraint",
    "hf_constraint",
    "action_projection",
)
METHOD_HEADERS = {
    "clean_ppo": r"\shortstack{Clean\\PPO}",
    "td_reward": r"\shortstack{TD\\Reward}",
    "fd_reward": r"\shortstack{FD\\Reward}",
    "td_constraint": r"\shortstack{TD\\Constraint}",
    "hf_constraint": r"\shortstack{HF\\Constraint}",
    "action_projection": r"\shortstack{Action\\Projection}",
}

SECTIONS = ("tracking", "load", "hf")
SECTION_LABELS = {
    "tracking": "A. Task Performance --- Normalized Tracking Score",
    "load": "B. Actuator Load --- Normalized Load Score",
    "hf": "C. High-Frequency Behavior --- Normalized HF Score",
}

TIME_ROOT = ROOT / "outputs" / "safe_matrix" / "time-safe-v1"
FREQUENCY_ROOT = (
    ROOT
    / "artifacts"
    / "remote_exports"
    / "frequency-safe-v1-final-20261024"
    / "outputs"
    / "safe_matrix"
    / "frequency-safe-v1"
)
REWARD_ROOT = (
    ROOT
    / "outputs"
    / "archives"
    / "reward-ppo-v1-20260922"
    / "data"
    / "outputs"
    / "reward_matrix"
    / "reward-ppo-v1"
)

METRIC_COLUMNS = {
    "tracking_xy": "mean_tracking_error_xy_m_s",
    "tracking_yaw": "mean_tracking_error_yaw_rad_s",
    "torque_rms": "mean_joint_torque_rms_nm",
    "power": "physics_mean_estimated_absolute_mechanical_power_w",
    "torque_hf": "frequency_mean_estimated_torque_high_25_100_power_nm2",
    "speed_hf": "frequency_mean_joint_speed_high_25_100_power_rad2_s2",
}


@dataclass(frozen=True)
class Evaluation:
    task: str
    method: str
    train_seed: int
    path: Path
    metrics: dict[str, float]


@dataclass(frozen=True)
class Score:
    section: str
    task: str
    method: str
    seed: int
    score: float | None
    components: tuple[str, ...]
    method_values: tuple[float, ...]
    clean_values: tuple[float, ...]
    ratios: tuple[float, ...]
    status: str
    method_source: Path
    clean_source: Path


def evaluation_path(task: str, method: str, seed: int) -> Path:
    names = {
        "clean_ppo": (TIME_ROOT, f"{task}_clean_ppo_seed{seed}"),
        "td_reward": (TIME_ROOT, f"{task}_transition_time_reward_ppo_seed{seed}"),
        "fd_reward": (REWARD_ROOT, f"{task}_frequency_seed{seed}"),
        "td_constraint": (TIME_ROOT, f"{task}_ppo_lagrangian_seed{seed}"),
        "hf_constraint": (FREQUENCY_ROOT, f"{task}_ppo_lagrangian_hf_seed{seed}"),
        "action_projection": (TIME_ROOT, f"{task}_clean_ppo_projection_seed{seed}"),
    }
    root, run_name = names[method]
    return root / run_name / "comparison.csv"


def read_matching_row(path: Path, task: str) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("scenario") == task]
    if len(rows) != 1:
        raise ValueError(f"expected one '{task}' row in {path}, found {len(rows)}")
    return rows[0]


def finite_number(row: dict[str, str], key: str, path: Path) -> float:
    raw = row.get(key, "")
    if raw == "":
        raise ValueError(f"missing {key} in {path}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key} in {path}: {raw}")
    return value


def validate_identity(path: Path, row: dict[str, str], task: str, seed: int) -> None:
    # All policies were evaluated under the same held-out rollout seed so that
    # the scenario randomness is controlled across training seeds and methods.
    expected_eval_seed = 10000
    row_seed = int(row.get("seed", "-1"))
    if row_seed != expected_eval_seed:
        raise ValueError(f"{path}: evaluation seed {row_seed}, expected {expected_eval_seed}")
    metadata_path = path.parent / task / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("scenario") != task or int(metadata.get("seed", -1)) != expected_eval_seed:
        raise ValueError(f"{metadata_path}: task/evaluation seed mismatch")
    train_seed = metadata.get("train_seed")
    # The oldest reward-engineering export predates the train_seed metadata
    # field. Its run directory remains explicitly seed-indexed, while the fixed
    # held-out seed is validated above.
    if train_seed is not None and int(train_seed) != seed:
        raise ValueError(f"{metadata_path}: train seed {train_seed}, expected {seed}")


def load_data() -> dict[str, dict[str, dict[int, Evaluation]]]:
    data: dict[str, dict[str, dict[int, Evaluation]]] = {}
    for task in TASKS:
        data[task] = {}
        for method in METHODS:
            data[task][method] = {}
            for seed in SEEDS:
                path = evaluation_path(task, method, seed)
                row = read_matching_row(path, task)
                validate_identity(path, row, task, seed)
                metrics = {
                    name: finite_number(row, column, path)
                    for name, column in METRIC_COLUMNS.items()
                }
                data[task][method][seed] = Evaluation(
                    task=task,
                    method=method,
                    train_seed=seed,
                    path=path,
                    metrics=metrics,
                )

    # The archived FD-reward study also evaluated the same Clean PPO
    # checkpoints. Exact metric agreement guards against silently pairing the
    # reward study with a different baseline.
    for task in TASKS:
        for seed in SEEDS:
            archived_path = REWARD_ROOT / f"{task}_clean_seed{seed}" / "comparison.csv"
            archived_row = read_matching_row(archived_path, task)
            current = data[task]["clean_ppo"][seed]
            for metric, column in METRIC_COLUMNS.items():
                archived = finite_number(archived_row, column, archived_path)
                if not math.isclose(
                    current.metrics[metric], archived, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"clean baseline mismatch for {task}, seed {seed}, {metric}: "
                        f"{current.metrics[metric]} vs {archived}"
                    )
    return data


def compute_scores(
    data: dict[str, dict[str, dict[int, Evaluation]]]
) -> list[Score]:
    scores: list[Score] = []
    for task in TASKS:
        for method in METHODS:
            for seed in SEEDS:
                evaluation = data[task][method][seed]
                clean = data[task]["clean_ppo"][seed]

                tracking_components = ("tracking_xy", "tracking_yaw")
                tracking_method_values = tuple(
                    evaluation.metrics[key] for key in tracking_components
                )
                tracking_clean_values = tuple(
                    clean.metrics[key] for key in tracking_components
                )
                if any(value <= 0.0 for value in tracking_clean_values):
                    raise ValueError(
                        f"non-positive clean denominator for {task}/tracking/seed{seed}"
                    )
                tracking_ratios = tuple(
                    method_value / clean_value
                    for method_value, clean_value in zip(
                        tracking_method_values, tracking_clean_values
                    )
                )
                tracking_score = 100.0 * statistics.fmean(tracking_ratios)

                scores.append(
                    Score(
                        section="tracking",
                        task=task,
                        method=method,
                        seed=seed,
                        score=tracking_score,
                        components=tracking_components,
                        method_values=tracking_method_values,
                        clean_values=tracking_clean_values,
                        ratios=tracking_ratios,
                        status="available",
                        method_source=evaluation.path,
                        clean_source=clean.path,
                    )
                )

                for section, components in (
                    ("load", ("torque_rms", "power")),
                    ("hf", ("torque_hf", "speed_hf")),
                ):
                    method_values = tuple(evaluation.metrics[key] for key in components)
                    clean_values = tuple(clean.metrics[key] for key in components)
                    if any(value <= 0.0 for value in clean_values):
                        raise ValueError(
                            f"non-positive clean denominator for {task}/{section}/seed{seed}"
                        )
                    ratios = tuple(
                        method_value / clean_value
                        for method_value, clean_value in zip(method_values, clean_values)
                    )
                    score = 100.0 * statistics.fmean(ratios)
                    scores.append(
                        Score(
                            section=section,
                            task=task,
                            method=method,
                            seed=seed,
                            score=score,
                            components=components,
                            method_values=method_values,
                            clean_values=clean_values,
                            ratios=ratios,
                            status="available",
                            method_source=evaluation.path,
                            clean_source=clean.path,
                        )
                    )
    return scores


def grouped_scores(scores: list[Score]) -> dict[tuple[str, str, str], list[Score]]:
    groups: dict[tuple[str, str, str], list[Score]] = {}
    for score in scores:
        groups.setdefault((score.section, score.task, score.method), []).append(score)
    for values in groups.values():
        values.sort(key=lambda item: item.seed)
    return groups


def mean_sample_sd(values: list[float]) -> tuple[float, float]:
    if len(values) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} values, found {len(values)}")
    return statistics.fmean(values), statistics.stdev(values)


def format_score(group: list[Score]) -> str:
    values = [item.score for item in group]
    if any(value is None for value in values):
        return "--"
    mean, sd = mean_sample_sd([float(value) for value in values])
    body = rf"${mean:.1f}\!\pm\!{sd:.1f}$"
    if mean < 99.95:
        return rf"\good{{{body}}}"
    if mean > 100.05:
        return rf"\bad{{{body}}}"
    return rf"\plain{{{body}}}"


def section_rows(
    groups: dict[tuple[str, str, str], list[Score]], section: str
) -> list[str]:
    rows: list[str] = []
    for task in TASKS:
        entries = [TASK_LABELS[task]] + [
            format_score(groups[(section, task, method)]) for method in METHODS
        ]
        rows.append(" & ".join(entries) + r" \\")
    rows.append(r"\addlinespace[1pt]")
    for task in MANIPULATION_TASKS:
        rows.append(task + " & " + " & ".join(["--"] * len(METHODS)) + r" \\")
    return rows


def build_latex(groups: dict[tuple[str, str, str], list[Score]]) -> str:
    header = " & ".join(["Task"] + [METHOD_HEADERS[method] for method in METHODS]) + r" \\"
    lines = [
        r"% Required packages: \usepackage{booktabs,tabularx,array,xcolor}",
        r"\providecommand{\good}[1]{\textcolor{green!50!black}{#1}}",
        r"\providecommand{\bad}[1]{\textcolor{red!70!black}{#1}}",
        r"\providecommand{\plain}[1]{#1}",
        r"\begin{table*}[t]",
        r"\caption{Normalized composite comparison of task performance, actuator load, and high-frequency behavior. Lower is better; Clean PPO is normalized to 100.}",
        r"\label{tab:safe-humanoid-results}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}m{1.72cm}*{6}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        header,
    ]
    for index, section in enumerate(SECTIONS):
        lines.append(r"\midrule" if index == 0 else r"\addlinespace[2pt]\midrule")
        lines.append(
            rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{SECTION_LABELS[section]}}}}} \\"
        )
        lines.extend(section_rows(groups, section))
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""])
    return "\n".join(lines)


def joined(values: tuple[object, ...]) -> str:
    return ";".join(f"{value:.12g}" if isinstance(value, float) else str(value) for value in values)


def write_csv(scores: list[Score]) -> None:
    groups = grouped_scores(scores)
    fields = (
        "record_type",
        "section",
        "task",
        "method",
        "seed",
        "component_names",
        "method_component_values",
        "clean_component_values",
        "component_ratios",
        "composite_score",
        "mean",
        "sample_sd_ddof1",
        "n",
        "status",
        "method_source",
        "clean_source",
    )
    CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for score in scores:
            writer.writerow(
                {
                    "record_type": "seed",
                    "section": score.section,
                    "task": score.task,
                    "method": score.method,
                    "seed": score.seed,
                    "component_names": joined(score.components),
                    "method_component_values": joined(score.method_values),
                    "clean_component_values": joined(score.clean_values),
                    "component_ratios": joined(score.ratios),
                    "composite_score": "" if score.score is None else f"{score.score:.12g}",
                    "mean": "",
                    "sample_sd_ddof1": "",
                    "n": 1 if score.score is not None else 0,
                    "status": score.status,
                    "method_source": score.method_source.relative_to(ROOT),
                    "clean_source": score.clean_source.relative_to(ROOT),
                }
            )
        for key in sorted(groups):
            section, task, method = key
            group = groups[key]
            available = [float(item.score) for item in group if item.score is not None]
            complete = len(available) == len(SEEDS)
            mean, sd = mean_sample_sd(available) if complete else (None, None)
            writer.writerow(
                {
                    "record_type": "summary",
                    "section": section,
                    "task": task,
                    "method": method,
                    "seed": "",
                    "component_names": joined(group[0].components),
                    "method_component_values": "",
                    "clean_component_values": "",
                    "component_ratios": "",
                    "composite_score": "",
                    "mean": "" if mean is None else f"{mean:.12g}",
                    "sample_sd_ddof1": "" if sd is None else f"{sd:.12g}",
                    "n": len(available),
                    "status": "available" if complete else group[0].status,
                    "method_source": "",
                    "clean_source": "",
                }
            )
        for section in SECTIONS:
            for task in MANIPULATION_TASKS:
                for method in METHODS:
                    for seed in SEEDS:
                        writer.writerow(
                            {
                                "record_type": "seed",
                                "section": section,
                                "task": task,
                                "method": method,
                                "seed": seed,
                                "component_names": "",
                                "method_component_values": "",
                                "clean_component_values": "",
                                "component_ratios": "",
                                "composite_score": "",
                                "mean": "",
                                "sample_sd_ddof1": "",
                                "n": 0,
                                "status": "unavailable_manipulation_experiments_incomplete",
                                "method_source": "",
                                "clean_source": "",
                            }
                        )
                    writer.writerow(
                        {
                            "record_type": "summary",
                            "section": section,
                            "task": task,
                            "method": method,
                            "seed": "",
                            "component_names": "",
                            "method_component_values": "",
                            "clean_component_values": "",
                            "component_ratios": "",
                            "composite_score": "",
                            "mean": "",
                            "sample_sd_ddof1": "",
                            "n": 0,
                            "status": "unavailable_manipulation_experiments_incomplete",
                            "method_source": "",
                            "clean_source": "",
                        }
                    )


def build_audit(scores: list[Score]) -> str:
    unavailable = sum(score.score is None for score in scores)
    return f"""# Experiment results table data audit

## Calculation

- Humanoid scores use three matched training seeds (`0`, `1`, `2`). Every policy uses the same held-out rollout seed (`10000`) to control evaluation randomness; the script validates the evaluation seed and the available `train_seed` metadata independently.
- Tracking score per seed: `50 * (tracking_xy / clean_tracking_xy + tracking_yaw / clean_tracking_yaw)`. Here `tracking_xy` is the retained planar velocity-error magnitude; it is one composite component and is not treated as separate vx and vy errors.
- Load score per seed: `50 * (torque_rms / clean_torque_rms + mean_power / clean_mean_power)`.
- HF score per seed: `50 * (torque_hf_25_100 / clean_torque_hf_25_100 + speed_hf_25_100 / clean_speed_hf_25_100)`.
- Final entries are the arithmetic mean and sample standard deviation (`ddof=1`) of the three per-seed scores. No cross-seed aggregate is used as a denominator.
- The HF metrics preserve the existing offline definition: 25--100 Hz spectral power from 200 Hz physics traces, using 128-sample windows and 64-sample hops.

## Data sources

- Clean PPO, TD Reward, TD Constraint, and Action Projection: `{TIME_ROOT.relative_to(ROOT)}`.
- FD Reward: `{REWARD_ROOT.relative_to(ROOT)}`.
- HF Constraint: `{FREQUENCY_ROOT.relative_to(ROOT)}`.
- The archived FD study's Clean PPO rows were checked for exact equality with the selected Clean PPO baseline for every tracking, load, and HF component.

## Missing or inconsistent data

1. **The normalized tracking score is intentionally a two-component score.** Historical evaluations retain planar XY error magnitude and yaw-rate error, but not separate vx/vy errors or actual base vx/vy values. The score therefore averages the normalized XY and yaw metrics; it must not be described as a three-axis vx/vy/wz score.
2. **The FD Reward checkpoints are not present in the local reward archive.** Its retained per-seed evaluation summaries are complete for the two-component tracking, load, and HF calculations, but a future re-evaluation would require recovering those checkpoints.
3. **Manipulation policy evaluations are not complete.** All manipulation cells are `--`; smoke tests and environment audits are intentionally excluded.
4. There are {unavailable} unavailable humanoid per-seed composite records. Tracking, load, and HF records are complete for all 72 humanoid task-method-seed combinations.

Three seeds provide variability estimates but are not, by themselves, a claim of statistical significance.
"""


def main() -> None:
    data = load_data()
    scores = compute_scores(data)
    groups = grouped_scores(scores)
    LATEX_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    LATEX_OUTPUT.write_text(build_latex(groups), encoding="utf-8")
    write_csv(scores)
    AUDIT_OUTPUT.write_text(build_audit(scores), encoding="utf-8")
    print(f"validated {len(TASKS) * len(METHODS) * len(SEEDS)} per-seed evaluations")
    print(f"wrote {LATEX_OUTPUT}")
    print(f"wrote {CSV_OUTPUT}")
    print(f"wrote {AUDIT_OUTPUT}")


if __name__ == "__main__":
    main()
