"""Portable transition-cost traces and calibration statistics.

The simulator writes one row per active policy transition.  The reader and
summary functions intentionally use only the standard library so calibration
artifacts can be inspected on a laptop after GPU data has been downloaded.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


TRACE_FILENAME = "time_cost_trace.csv"
TRACE_FIELDS = (
    "env_id",
    "episode_id",
    "transition_id",
    "time_s",
    "torque_load",
    "torque_violation_fraction",
    "torque_violation_severity",
)
VALUE_FIELDS = TRACE_FIELDS[4:]


def _finite(value: object, label: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{label} must be finite and >= {minimum}")
    return result


def percentile(values: list[float], quantile: float) -> float:
    """Return the linearly interpolated quantile of a non-empty sample."""

    if not values:
        raise ValueError("cannot compute a percentile of an empty sample")
    quantile = _finite(quantile, "quantile")
    if quantile > 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_values(rows: Iterable[dict[str, float]]) -> dict[str, float | int]:
    """Summarize transition cost rows using reproducible, unweighted samples."""

    collected = {field: [] for field in VALUE_FIELDS}
    count = 0
    for row in rows:
        count += 1
        for field in VALUE_FIELDS:
            collected[field].append(_finite(row[field], field))
    if count == 0:
        raise ValueError("time-cost trace contains no transitions")
    result: dict[str, float | int] = {"time_cost_transitions": count}
    for field, values in collected.items():
        result[f"mean_time_cost_{field}"] = sum(values) / count
    loads = collected["torque_load"]
    for label, quantile in (("p50", 0.50), ("p90", 0.90), ("p95", 0.95), ("p99", 0.99)):
        result[f"{label}_time_cost_torque_load"] = percentile(loads, quantile)
    return result


@dataclass(frozen=True)
class TimeCostSample:
    env_id: int
    episode_id: int
    transition_id: int
    time_s: float
    torque_load: float
    torque_violation_fraction: float
    torque_violation_severity: float


def _validated_row(sample: TimeCostSample) -> dict[str, int | float]:
    for name in ("env_id", "episode_id", "transition_id"):
        value = getattr(sample, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    row: dict[str, int | float] = {
        "env_id": sample.env_id,
        "episode_id": sample.episode_id,
        "transition_id": sample.transition_id,
        "time_s": _finite(sample.time_s, "time_s"),
        "torque_load": _finite(sample.torque_load, "torque_load"),
        "torque_violation_fraction": _finite(
            sample.torque_violation_fraction, "torque_violation_fraction"
        ),
        "torque_violation_severity": _finite(
            sample.torque_violation_severity, "torque_violation_severity"
        ),
    }
    if row["torque_violation_fraction"] > 1.0:
        raise ValueError("torque_violation_fraction cannot exceed one")
    return row


class TimeCostTraceWriter:
    """Stream transition costs to CSV and return distribution statistics."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / TRACE_FILENAME
        if path.exists():
            raise FileExistsError(f"time-cost trace already exists: {path}")
        self._handle = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=TRACE_FIELDS)
        self._writer.writeheader()
        self._rows: list[dict[str, float]] = []
        self._closed = False

    def record(self, sample: TimeCostSample) -> None:
        if self._closed:
            raise ValueError("time-cost trace is closed")
        row = _validated_row(sample)
        self._writer.writerow(row)
        self._rows.append({field: float(row[field]) for field in VALUE_FIELDS})

    def close(self) -> dict[str, float | int | None]:
        if not self._closed:
            self._handle.close()
            self._closed = True
        if not self._rows:
            return {
                "time_cost_transitions": 0,
                **{f"mean_time_cost_{field}": None for field in VALUE_FIELDS},
                **{
                    f"{label}_time_cost_torque_load": None
                    for label in ("p50", "p90", "p95", "p99")
                },
            }
        return summarize_values(self._rows)


def read_time_cost_trace(path_or_directory: str | Path) -> list[dict[str, int | float]]:
    path = Path(path_or_directory)
    if path.is_dir():
        path = path / TRACE_FILENAME
    rows: list[dict[str, int | float]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TRACE_FIELDS:
            raise ValueError(f"invalid time-cost trace columns in {path}")
        for raw in reader:
            sample = TimeCostSample(
                env_id=int(raw["env_id"]),
                episode_id=int(raw["episode_id"]),
                transition_id=int(raw["transition_id"]),
                time_s=float(raw["time_s"]),
                torque_load=float(raw["torque_load"]),
                torque_violation_fraction=float(raw["torque_violation_fraction"]),
                torque_violation_severity=float(raw["torque_violation_severity"]),
            )
            rows.append(_validated_row(sample))
    if not rows:
        raise ValueError(f"time-cost trace contains no rows: {path}")
    return rows


def write_calibration_report(
    evaluation_dirs: Iterable[str | Path],
    output: str | Path,
    *,
    mean_multipliers: tuple[float, ...],
) -> dict:
    """Aggregate clean-PPO traces and emit auditable budget candidates."""

    directories = [Path(item) for item in evaluation_dirs]
    if not directories:
        raise ValueError("at least one evaluation directory is required")
    if not mean_multipliers:
        raise ValueError("at least one budget multiplier is required")
    multipliers = tuple(_finite(value, "budget multiplier") for value in mean_multipliers)
    if any(value <= 0 for value in multipliers) or len(set(multipliers)) != len(multipliers):
        raise ValueError("budget multipliers must be positive and unique")

    combined: list[dict[str, float]] = []
    groups = []
    contract_hashes = set()
    for directory in directories:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("reward_profile") != "clean":
            raise ValueError(f"calibration requires clean PPO: {directory}")
        if metadata.get("ppo_lagrangian"):
            raise ValueError(f"calibration source cannot be PPO-Lagrangian: {directory}")
        if metadata.get("training_action_projection", "off") != "off" or metadata.get(
            "evaluation_action_projection", "off"
        ) != "off":
            raise ValueError(f"calibration source must have projection disabled: {directory}")
        cost_contract = metadata.get("time_cost_contract")
        cost_hash = metadata.get("time_cost_config_sha256")
        if not isinstance(cost_contract, dict) or not isinstance(cost_hash, str):
            raise ValueError(f"evaluation lacks a versioned time-cost contract: {directory}")
        contract_hashes.add(cost_hash)
        rows = read_time_cost_trace(directory)
        value_rows = [
            {field: float(row[field]) for field in VALUE_FIELDS}
            for row in rows
        ]
        combined.extend(value_rows)
        group_summary = summarize_values(value_rows)
        groups.append({
            "evaluation_dir": str(directory.resolve()),
            "scenario": metadata.get("scenario"),
            "train_seed": metadata.get("train_seed"),
            **group_summary,
        })
    if len(contract_hashes) != 1:
        raise ValueError("calibration inputs use different time-cost contracts")

    aggregate = summarize_values(combined)
    group_means = [float(group["mean_time_cost_torque_load"]) for group in groups]
    balanced_group_mean = sum(group_means) / len(group_means)
    scenario_means = {}
    for scenario in sorted({str(group["scenario"]) for group in groups}):
        values = [
            float(group["mean_time_cost_torque_load"])
            for group in groups
            if str(group["scenario"]) == scenario
        ]
        scenario_means[scenario] = sum(values) / len(values)
    baseline_mean = balanced_group_mean
    candidates = [
        {
            "name": f"baseline_mean_x_{multiplier:g}",
            "mean_multiplier": multiplier,
            "average_cost_budget": baseline_mean * multiplier,
        }
        for multiplier in multipliers
    ]
    report = {
        "schema_version": 1,
        "method": "clean_ppo_transition_cost_calibration",
        "cost_signal": "normalized_squared_torque_load",
        "constraint_estimator": "rollout_mean_per_transition",
        "source_requirement": "clean PPO with action projection disabled",
        "time_cost_config_sha256": next(iter(contract_hashes)),
        "aggregate": aggregate,
        "balanced_group_mean_time_cost_torque_load": balanced_group_mean,
        "scenario_mean_time_cost_torque_load": scenario_means,
        "groups": groups,
        "budget_candidates": candidates,
        "candidate_basis": (
            "equal-weight mean of evaluation-group mean transition costs; this avoids giving "
            "shorter failed episodes or any single scenario disproportionate weight"
        ),
        "selection_rule": (
            "Run a short PPO-Lagrangian pilot for every candidate. Select the smallest "
            "budget that remains trainable across tasks; do not label it a hardware limit."
        ),
    }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
