"""Portable CSV trace for the causal transition-local HF torque cost."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from safe_humanoid.telemetry.time_cost_trace import percentile


TRACE_FILENAME = "frequency_cost_trace.csv"
TRACE_FIELDS = ("env_id", "episode_id", "transition_id", "time_s", "torque_hf")


@dataclass(frozen=True)
class FrequencyCostSample:
    env_id: int
    episode_id: int
    transition_id: int
    time_s: float
    torque_hf: float


def _row(sample: FrequencyCostSample) -> dict[str, int | float]:
    for name in ("env_id", "episode_id", "transition_id"):
        value = getattr(sample, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    values = (float(sample.time_s), float(sample.torque_hf))
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("frequency cost values must be finite and nonnegative")
    return {
        "env_id": sample.env_id,
        "episode_id": sample.episode_id,
        "transition_id": sample.transition_id,
        "time_s": values[0],
        "torque_hf": values[1],
    }


class FrequencyCostTraceWriter:
    def __init__(self, output_dir: str | Path):
        path = Path(output_dir) / TRACE_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"frequency-cost trace already exists: {path}")
        self._handle = path.open("x", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=TRACE_FIELDS)
        self._writer.writeheader()
        self._values: list[float] = []
        self._closed = False

    def record(self, sample: FrequencyCostSample) -> None:
        if self._closed:
            raise ValueError("frequency-cost trace is closed")
        row = _row(sample)
        self._writer.writerow(row)
        self._values.append(float(row["torque_hf"]))

    def close(self) -> dict[str, float | int | None]:
        if not self._closed:
            self._handle.close()
            self._closed = True
        if not self._values:
            return {
                "frequency_cost_transitions": 0,
                "mean_frequency_cost_torque_hf": None,
                **{
                    f"{label}_frequency_cost_torque_hf": None
                    for label in ("p50", "p90", "p95", "p99")
                },
            }
        result: dict[str, float | int | None] = {
            "frequency_cost_transitions": len(self._values),
            "mean_frequency_cost_torque_hf": sum(self._values) / len(self._values),
        }
        for label, quantile in (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99)):
            result[f"{label}_frequency_cost_torque_hf"] = percentile(
                self._values, quantile
            )
        return result


def read_frequency_cost_trace(path_or_directory: str | Path) -> list[dict[str, int | float]]:
    path = Path(path_or_directory)
    if path.is_dir():
        path = path / TRACE_FILENAME
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TRACE_FIELDS:
            raise ValueError(f"invalid frequency-cost trace columns in {path}")
        for raw in reader:
            rows.append(_row(FrequencyCostSample(
                env_id=int(raw["env_id"]),
                episode_id=int(raw["episode_id"]),
                transition_id=int(raw["transition_id"]),
                time_s=float(raw["time_s"]),
                torque_hf=float(raw["torque_hf"]),
            )))
    if not rows:
        raise ValueError(f"frequency-cost trace contains no rows: {path}")
    return rows


def write_frequency_calibration_report(
    evaluation_dirs: Iterable[str | Path],
    output: str | Path,
    *,
    mean_multipliers: tuple[float, ...],
) -> dict:
    directories = [Path(item) for item in evaluation_dirs]
    if not directories or not mean_multipliers:
        raise ValueError("frequency calibration needs inputs and multipliers")
    checked_multipliers = tuple(float(value) for value in mean_multipliers)
    if any(
        not math.isfinite(value) or value <= 0 for value in checked_multipliers
    ) or len(set(checked_multipliers)) != len(checked_multipliers):
        raise ValueError("frequency budget multipliers must be positive and unique")

    groups = []
    contract_hashes = set()
    for directory in directories:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("reward_profile") != "clean"
            or metadata.get("ppo_lagrangian")
            or metadata.get("training_action_projection", "off") != "off"
            or metadata.get("evaluation_action_projection", "off") != "off"
        ):
            raise ValueError(f"frequency calibration requires unprojected clean PPO: {directory}")
        contract_hash = metadata.get("frequency_cost_config_sha256")
        if not isinstance(contract_hash, str):
            raise ValueError(f"evaluation lacks the frequency cost contract: {directory}")
        contract_hashes.add(contract_hash)
        values = [
            float(row["torque_hf"]) for row in read_frequency_cost_trace(directory)
        ]
        groups.append({
            "evaluation_dir": str(directory.resolve()),
            "scenario": metadata.get("scenario"),
            "train_seed": metadata.get("train_seed"),
            "transitions": len(values),
            "mean_frequency_cost_torque_hf": sum(values) / len(values),
            "p95_frequency_cost_torque_hf": percentile(values, 0.95),
        })
    if len(contract_hashes) != 1:
        raise ValueError("frequency calibration inputs use different contracts")
    group_means = [float(group["mean_frequency_cost_torque_hf"]) for group in groups]
    balanced_mean = sum(group_means) / len(group_means)
    report = {
        "schema_version": 1,
        "method": "clean_ppo_causal_frequency_cost_calibration",
        "cost_signal": "normalized_highpass_torque_energy",
        "constraint_estimator": "rollout_mean_per_transition",
        "frequency_cost_config_sha256": next(iter(contract_hashes)),
        "balanced_group_mean_frequency_cost_torque_hf": balanced_mean,
        "groups": groups,
        "budget_candidates": [
            {
                "name": f"baseline_mean_x_{multiplier:g}",
                "mean_multiplier": multiplier,
                "average_cost_budget": balanced_mean * multiplier,
            }
            for multiplier in checked_multipliers
        ],
        "selection_rule": (
            "Pilot every candidate on all four tasks and select a trainable budget; "
            "this is a simulation research target, not a hardware limit."
        ),
    }
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
