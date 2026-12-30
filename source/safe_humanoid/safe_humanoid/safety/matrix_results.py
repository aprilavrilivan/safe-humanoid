"""Portable loading and validation for the safe-control experiment matrix."""

from __future__ import annotations

import csv
import json
from pathlib import Path


CORE_METRICS = (
    "termination_rate",
    "mean_tracking_error_xy_m_s",
    "mean_tracking_error_yaw_rad_s",
    "mean_joint_torque_rms_nm",
    "mean_estimated_absolute_mechanical_power_w",
    "mean_estimated_torque_high_25_100_power_nm2",
    "mean_joint_speed_high_25_100_power_rad2_s2",
)
OPTIONAL_METRICS = (
    "mean_projection_fraction",
    "mean_projection_l2",
    "mean_time_cost_torque_load",
    "p95_time_cost_torque_load",
    "mean_frequency_cost_torque_hf",
    "p95_frequency_cost_torque_hf",
)


def _number(mapping: dict, key: str, source: Path) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"missing numeric {key!r} in {source}")
    return float(value)


def load_safe_matrix_results(
    evaluation_root: str | Path,
    *,
    scenarios: tuple[str, ...],
    methods: tuple[str, ...],
    expected_seeds: int | None,
) -> list[dict[str, str | int | float | None]]:
    """Load only matched train/evaluation tasks and reject incomplete designs."""

    root = Path(evaluation_root)
    rows = []
    for metadata_path in sorted(root.glob("*/*/metadata.json")):
        run_dir = metadata_path.parent
        if ".incomplete-" in run_dir.name:
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        train_scenario = metadata.get("train_scenario")
        eval_scenario = metadata.get("scenario")
        method = metadata.get("experiment_method")
        if train_scenario != eval_scenario:
            continue
        if train_scenario not in scenarios or method not in methods:
            continue
        seed = metadata.get("train_seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"invalid or missing train_seed in {metadata_path}")
        summary_path = run_dir / "summary.json"
        safety_path = run_dir / "safety_summary.json"
        if not summary_path.is_file() or not safety_path.is_file():
            raise ValueError(f"incomplete held-out evaluation: {run_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        safety = json.loads(safety_path.read_text(encoding="utf-8"))
        episodes = _number(summary, "terminations", summary_path) + _number(
            summary, "timeouts", summary_path
        )
        if episodes <= 0:
            raise ValueError(f"evaluation has no completed episodes: {run_dir}")
        temporal = safety.get("temporal_aggregate")
        frequency = safety.get("frequency_aggregate")
        if not isinstance(temporal, dict) or not isinstance(frequency, dict):
            raise ValueError(f"invalid safety summary: {safety_path}")
        row: dict[str, str | int | float | None] = {
            "run_dir": str(run_dir),
            "scenario": train_scenario,
            "method": method,
            "seed": seed,
            "episodes": int(episodes),
            "termination_rate": _number(summary, "terminations", summary_path) / episodes,
            "mean_tracking_error_xy_m_s": _number(
                summary, "mean_tracking_error_xy_m_s", summary_path
            ),
            "mean_tracking_error_yaw_rad_s": _number(
                summary, "mean_tracking_error_yaw_rad_s", summary_path
            ),
            "mean_joint_torque_rms_nm": _number(
                summary, "mean_joint_torque_rms_nm", summary_path
            ),
            "mean_estimated_absolute_mechanical_power_w": _number(
                temporal, "mean_estimated_absolute_mechanical_power_w", safety_path
            ),
            "mean_estimated_torque_high_25_100_power_nm2": _number(
                frequency, "mean_estimated_torque_high_25_100_power_nm2", safety_path
            ),
            "mean_joint_speed_high_25_100_power_rad2_s2": _number(
                frequency, "mean_joint_speed_high_25_100_power_rad2_s2", safety_path
            ),
        }
        for field in OPTIONAL_METRICS:
            value = summary.get(field)
            row[field] = (
                float(value)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else None
            )
        rows.append(row)

    identities = [(row["scenario"], row["method"], row["seed"]) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate within-task scenario/method/seed evaluations")
    if expected_seeds is not None:
        if expected_seeds <= 0:
            raise ValueError("expected_seeds must be positive")
        missing = []
        for scenario in scenarios:
            for method in methods:
                count = sum(
                    row["scenario"] == scenario and row["method"] == method
                    for row in rows
                )
                if count != expected_seeds:
                    missing.append(f"{scenario}/{method}={count}")
        if missing:
            raise ValueError(
                f"expected {expected_seeds} seeds for every pair; found " + ", ".join(missing)
            )
    if not rows:
        raise ValueError(f"no safe-matrix evaluations found under {root}")
    return rows


def write_safe_matrix_csv(rows: list[dict], output: str | Path) -> None:
    if not rows:
        raise ValueError("cannot write an empty safe-matrix table")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
