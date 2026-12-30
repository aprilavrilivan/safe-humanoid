"""Versioned, simulator-independent contract for time-domain CMDP costs.

The primary cost is local to one policy transition.  For the pinned G1 task,
one 50 Hz policy transition contains four 200 Hz physics samples.  The cost is
the mean squared torque utilization over those samples and over joints.

The tensor helper intentionally has no top-level PyTorch import.  This keeps
configuration and reference-formula tests runnable on a laptop without the
Isaac Sim stack; at runtime it operates on ``torch.Tensor`` objects.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


NORMALIZATION_SOURCE = "isaaclab_articulation_joint_effort_limits"
BOUND_KIND = "simulation_research_bound"
PRIMARY_COST = "normalized_squared_torque_load"
DIAGNOSTICS = ("torque_violation_fraction", "torque_violation_severity")


@dataclass(frozen=True)
class TimeDomainCostConfig:
    name: str
    physics_sample_rate_hz: float
    policy_rate_hz: float
    physics_samples_per_transition: int
    torque_limit_source: str
    soft_bound_fraction: float
    bound_kind: str
    primary_cost: str
    diagnostics: tuple[str, ...]
    hardware_limit_claim_available: bool
    notes: str
    source: Path

    def as_metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "physics_sample_rate_hz": self.physics_sample_rate_hz,
            "policy_rate_hz": self.policy_rate_hz,
            "physics_samples_per_transition": self.physics_samples_per_transition,
            "torque_limit_source": self.torque_limit_source,
            "soft_bound_fraction": self.soft_bound_fraction,
            "bound_kind": self.bound_kind,
            "primary_cost": self.primary_cost,
            "diagnostics": list(self.diagnostics),
            "hardware_limit_claim_available": self.hardware_limit_claim_available,
        }


@dataclass(frozen=True)
class TorqueCostComponents:
    """Per-environment reference results for one complete transition."""

    torque_load: tuple[float, ...]
    torque_violation_fraction: tuple[float, ...]
    torque_violation_severity: tuple[float, ...]


def _positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return result


def load_time_domain_cost_config(path: str | Path) -> TimeDomainCostConfig:
    """Load the exact v1 contract and reject ambiguous cost definitions."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "name",
        "physics_sample_rate_hz",
        "policy_rate_hz",
        "physics_samples_per_transition",
        "torque_normalization",
        "aggregation",
        "primary_cost",
        "diagnostics",
        "hardware_limit_claim_available",
        "notes",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid time-domain cost config fields")
    if payload["schema_version"] != 1 or payload["name"] != "transition_torque_load_v1":
        raise ValueError("unsupported time-domain cost schema or name")

    physics_rate = _positive_number(payload["physics_sample_rate_hz"], "physics sample rate")
    policy_rate = _positive_number(payload["policy_rate_hz"], "policy rate")
    samples = payload["physics_samples_per_transition"]
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        raise ValueError("physics_samples_per_transition must be a positive integer")
    if not math.isclose(physics_rate / policy_rate, samples, rel_tol=0, abs_tol=1.0e-9):
        raise ValueError("sample-rate ratio must equal physics_samples_per_transition")

    normalization = payload["torque_normalization"]
    if not isinstance(normalization, dict) or set(normalization) != {
        "source", "soft_bound_fraction", "bound_kind"
    }:
        raise ValueError("invalid torque normalization")
    if normalization["source"] != NORMALIZATION_SOURCE:
        raise ValueError("time-domain torque cost must use live per-joint simulation limits")
    fraction = _positive_number(normalization["soft_bound_fraction"], "soft-bound fraction")
    if fraction > 1:
        raise ValueError("soft-bound fraction cannot exceed the simulation effort limit")
    if normalization["bound_kind"] != BOUND_KIND:
        raise ValueError("torque bounds must be labelled as simulation research bounds")

    aggregation = payload["aggregation"]
    if not isinstance(aggregation, dict) or aggregation != {
        "physics_samples": "mean",
        "joints": "mean",
        "temporal_scope": "current_policy_transition",
    }:
        raise ValueError("unsupported time-domain cost aggregation")
    diagnostics = payload["diagnostics"]
    if payload["primary_cost"] != PRIMARY_COST or diagnostics != list(DIAGNOSTICS):
        raise ValueError("unsupported primary cost or diagnostics")
    if payload["hardware_limit_claim_available"] is not False:
        raise ValueError("simulation research bounds cannot support a hardware-limit claim")
    if not isinstance(payload["notes"], str) or not payload["notes"]:
        raise ValueError("time-domain cost notes must explain the research-bound semantics")

    return TimeDomainCostConfig(
        name=payload["name"],
        physics_sample_rate_hz=physics_rate,
        policy_rate_hz=policy_rate,
        physics_samples_per_transition=samples,
        torque_limit_source=normalization["source"],
        soft_bound_fraction=fraction,
        bound_kind=normalization["bound_kind"],
        primary_cost=payload["primary_cost"],
        diagnostics=tuple(diagnostics),
        hardware_limit_claim_available=False,
        notes=payload["notes"],
        source=source,
    )


def instantaneous_torque_components(
    applied_torque: Any, soft_torque_bound: Any
) -> tuple[Any, Any, Any]:
    """Return per-environment load, violation fraction, and severity tensors.

    Both arguments must have shape ``[num_envs, num_joints]``.  Validation of
    device, shape, finiteness and positivity belongs at recorder construction;
    this function stays allocation-light because it runs at 200 Hz.
    """

    utilization = applied_torque / soft_torque_bound
    excess = utilization.abs().sub(1.0).clamp_min(0.0)
    return (
        utilization.square().mean(dim=1),
        excess.gt(0).to(dtype=applied_torque.dtype).mean(dim=1),
        excess.square().mean(dim=1),
    )


def transition_torque_components_reference(
    torque_samples: Sequence[Sequence[Sequence[float]]],
    soft_torque_bounds: Sequence[Sequence[float]],
) -> TorqueCostComponents:
    """Portable reference implementation for tests and audit tools.

    ``torque_samples`` has shape ``[environment, physics_sample, joint]`` and
    bounds have shape ``[environment, joint]``.  Production GPU code uses the
    equivalent tensor formula in :func:`instantaneous_torque_components` and
    averages its output across the transition's physics samples.
    """

    if not torque_samples or len(torque_samples) != len(soft_torque_bounds):
        raise ValueError("torque samples and bounds must contain the same environments")
    loads: list[float] = []
    fractions: list[float] = []
    severities: list[float] = []
    for env_samples, bounds in zip(torque_samples, soft_torque_bounds, strict=True):
        if not env_samples or not bounds:
            raise ValueError("each environment needs samples and joint bounds")
        joint_count = len(bounds)
        checked_bounds = tuple(_positive_number(value, "soft torque bound") for value in bounds)
        load_sum = fraction_sum = severity_sum = 0.0
        value_count = 0
        for sample in env_samples:
            if len(sample) != joint_count:
                raise ValueError("every torque sample must match the joint-bound vector")
            for torque, bound in zip(sample, checked_bounds, strict=True):
                if isinstance(torque, bool) or not isinstance(torque, (int, float)):
                    raise ValueError("torque samples must be finite numbers")
                torque = float(torque)
                if not math.isfinite(torque):
                    raise ValueError("torque samples must be finite numbers")
                utilization = abs(torque) / bound
                excess = max(utilization - 1.0, 0.0)
                load_sum += utilization * utilization
                fraction_sum += float(excess > 0)
                severity_sum += excess * excess
                value_count += 1
        loads.append(load_sum / value_count)
        fractions.append(fraction_sum / value_count)
        severities.append(severity_sum / value_count)
    return TorqueCostComponents(tuple(loads), tuple(fractions), tuple(severities))
