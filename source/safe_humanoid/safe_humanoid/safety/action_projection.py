"""Simulator-independent contract and math for joint-target action projection.

The official G1 velocity task uses normalized joint-position actions with
``q_target = q_default + scale * action``.  This module projects that target
onto an intersection of live simulation bounds.  The torque constraint uses
the implicit-PD approximation

``tau_hat = kp * (q_target - q) - kd * qdot``.

Neither the estimate nor its limits are hardware measurements.  The portable
reference function keeps the semantics testable without PyTorch; the tensor
function uses the same interval construction at runtime.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ACTION_TYPE = "normalized_joint_position"
TARGET_MAPPING = "default_joint_position_plus_scale_times_action"
TORQUE_ESTIMATOR = "implicit_pd_target_torque"
POSITION_LIMIT_SOURCE = "isaaclab_articulation_soft_joint_pos_limits"
TORQUE_LIMIT_SOURCE = "isaaclab_articulation_joint_effort_limits"
ALLOWED_MODES = (
    "position",
    "position_target_rate",
    "position_target_rate_torque",
)
CONSTRAINT_PRIORITY = (
    "joint_position_bound",
    "normalized_action_bound",
    "predicted_torque_bound",
    "target_rate_bound",
)


def _finite_number(value: object, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        qualifier = "positive " if positive else ""
        raise ValueError(f"{label} must be a {qualifier}finite number")
    return result


@dataclass(frozen=True)
class ActionProjectionConfig:
    name: str
    action_type: str
    target_mapping: str
    torque_estimator: str
    policy_rate_hz: float
    normalized_action_abs_bound: float
    position_limit_source: str
    max_target_delta_rad_per_transition: float
    torque_limit_source: str
    torque_soft_bound_fraction: float
    allowed_modes: tuple[str, ...]
    constraint_priority_high_to_low: tuple[str, ...]
    projection_tolerance: float
    hardware_limit_claim_available: bool
    notes: str
    source: Path

    def as_metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "action_type": self.action_type,
            "target_mapping": self.target_mapping,
            "torque_estimator": self.torque_estimator,
            "policy_rate_hz": self.policy_rate_hz,
            "normalized_action_abs_bound": self.normalized_action_abs_bound,
            "position_limit_source": self.position_limit_source,
            "max_target_delta_rad_per_transition": self.max_target_delta_rad_per_transition,
            "torque_limit_source": self.torque_limit_source,
            "torque_soft_bound_fraction": self.torque_soft_bound_fraction,
            "projection_tolerance": self.projection_tolerance,
            "allowed_modes": list(self.allowed_modes),
            "constraint_priority_high_to_low": list(
                self.constraint_priority_high_to_low
            ),
            "hardware_limit_claim_available": self.hardware_limit_claim_available,
        }


def load_action_projection_config(path: str | Path) -> ActionProjectionConfig:
    """Load the exact v1 action-projection contract."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "name",
        "semantics",
        "constraints",
        "allowed_modes",
        "constraint_priority_high_to_low",
        "projection_tolerance",
        "hardware_limit_claim_available",
        "notes",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid action projection config fields")
    if payload["schema_version"] != 1 or payload["name"] != "g1_joint_target_projection_v1":
        raise ValueError("unsupported action projection schema or name")

    semantics = payload["semantics"]
    if not isinstance(semantics, dict) or set(semantics) != {
        "action_type", "target_mapping", "torque_estimator", "policy_rate_hz"
    }:
        raise ValueError("invalid action projection semantics")
    if semantics["action_type"] != ACTION_TYPE:
        raise ValueError("unsupported action type")
    if semantics["target_mapping"] != TARGET_MAPPING:
        raise ValueError("unsupported action-to-target mapping")
    if semantics["torque_estimator"] != TORQUE_ESTIMATOR:
        raise ValueError("unsupported torque estimator")
    policy_rate = _finite_number(semantics["policy_rate_hz"], "policy rate", positive=True)

    constraints = payload["constraints"]
    if not isinstance(constraints, dict) or set(constraints) != {
        "normalized_action_abs_bound",
        "position_limit_source",
        "max_target_delta_rad_per_transition",
        "torque_limit_source",
        "torque_soft_bound_fraction",
    }:
        raise ValueError("invalid action projection constraints")
    action_bound = _finite_number(
        constraints["normalized_action_abs_bound"], "normalized action bound", positive=True
    )
    target_delta = _finite_number(
        constraints["max_target_delta_rad_per_transition"],
        "maximum target delta",
        positive=True,
    )
    torque_fraction = _finite_number(
        constraints["torque_soft_bound_fraction"], "torque soft-bound fraction", positive=True
    )
    if torque_fraction > 1.0:
        raise ValueError("torque soft-bound fraction cannot exceed the simulation effort limit")
    if constraints["position_limit_source"] != POSITION_LIMIT_SOURCE:
        raise ValueError("position constraints must use live Isaac Lab soft joint limits")
    if constraints["torque_limit_source"] != TORQUE_LIMIT_SOURCE:
        raise ValueError("torque constraints must use live Isaac Lab effort limits")

    if payload["allowed_modes"] != list(ALLOWED_MODES):
        raise ValueError("unsupported action projection modes")
    if payload["constraint_priority_high_to_low"] != list(CONSTRAINT_PRIORITY):
        raise ValueError("unsupported action projection constraint priority")
    tolerance = _finite_number(payload["projection_tolerance"], "projection tolerance", positive=True)
    if payload["hardware_limit_claim_available"] is not False:
        raise ValueError("simulation projection cannot claim calibrated hardware limits")
    if not isinstance(payload["notes"], str) or not payload["notes"]:
        raise ValueError("action projection notes must document its simulation semantics")

    return ActionProjectionConfig(
        name=payload["name"],
        action_type=semantics["action_type"],
        target_mapping=semantics["target_mapping"],
        torque_estimator=semantics["torque_estimator"],
        policy_rate_hz=policy_rate,
        normalized_action_abs_bound=action_bound,
        position_limit_source=constraints["position_limit_source"],
        max_target_delta_rad_per_transition=target_delta,
        torque_limit_source=constraints["torque_limit_source"],
        torque_soft_bound_fraction=torque_fraction,
        allowed_modes=tuple(payload["allowed_modes"]),
        constraint_priority_high_to_low=tuple(payload["constraint_priority_high_to_low"]),
        projection_tolerance=tolerance,
        hardware_limit_claim_available=False,
        notes=payload["notes"],
        source=source,
    )


def _mode_flags(mode: str, config: ActionProjectionConfig) -> tuple[bool, bool]:
    if mode not in config.allowed_modes:
        raise ValueError(f"unsupported action projection mode: {mode}")
    use_rate = mode in ("position_target_rate", "position_target_rate_torque")
    use_torque = mode == "position_target_rate_torque"
    return use_rate, use_torque


@dataclass(frozen=True)
class ProjectionReferenceResult:
    raw_action: tuple[float, ...]
    projected_action: tuple[float, ...]
    raw_target: tuple[float, ...]
    projected_target: tuple[float, ...]
    target_lower: tuple[float, ...]
    target_upper: tuple[float, ...]
    raw_predicted_torque: tuple[float, ...]
    projected_predicted_torque: tuple[float, ...]
    projected_joints: tuple[bool, ...]
    action_bound_relaxed: tuple[bool, ...]
    torque_bound_relaxed: tuple[bool, ...]
    target_rate_bound_relaxed: tuple[bool, ...]
    raw_action_bound_violations: tuple[bool, ...]
    projected_action_bound_violations: tuple[bool, ...]
    raw_position_violations: tuple[bool, ...]
    projected_position_violations: tuple[bool, ...]
    raw_target_rate_violations: tuple[bool, ...]
    projected_target_rate_violations: tuple[bool, ...]
    raw_predicted_torque_violations: tuple[bool, ...]
    projected_predicted_torque_violations: tuple[bool, ...]

    def diagnostics(self) -> dict[str, float]:
        count = len(self.projected_action)

        def fraction(values: Sequence[bool]) -> float:
            return sum(bool(value) for value in values) / count

        deltas = [
            abs(projected - raw)
            for projected, raw in zip(
                self.projected_action, self.raw_action, strict=True
            )
        ]
        return {
            "projection_fraction": fraction(self.projected_joints),
            "mean_action_delta": sum(deltas) / count,
            "max_action_delta": max(deltas),
            "any_constraint_relaxation_fraction": fraction(
                tuple(
                    action or torque or rate
                    for action, torque, rate in zip(
                        self.action_bound_relaxed,
                        self.torque_bound_relaxed,
                        self.target_rate_bound_relaxed,
                        strict=True,
                    )
                )
            ),
            "action_bound_relaxation_fraction": fraction(self.action_bound_relaxed),
            "torque_bound_relaxation_fraction": fraction(self.torque_bound_relaxed),
            "target_rate_bound_relaxation_fraction": fraction(
                self.target_rate_bound_relaxed
            ),
            "raw_action_bound_violation_fraction": fraction(
                self.raw_action_bound_violations
            ),
            "projected_action_bound_violation_fraction": fraction(
                self.projected_action_bound_violations
            ),
            "raw_position_violation_fraction": fraction(self.raw_position_violations),
            "projected_position_violation_fraction": fraction(
                self.projected_position_violations
            ),
            "raw_target_rate_violation_fraction": fraction(
                self.raw_target_rate_violations
            ),
            "projected_target_rate_violation_fraction": fraction(
                self.projected_target_rate_violations
            ),
            "raw_predicted_torque_violation_fraction": fraction(
                self.raw_predicted_torque_violations
            ),
            "projected_predicted_torque_violation_fraction": fraction(
                self.projected_predicted_torque_violations
            ),
        }


def project_joint_position_action_reference(
    action: Sequence[float],
    current_position: Sequence[float],
    current_velocity: Sequence[float],
    previous_target: Sequence[float],
    default_position: Sequence[float],
    action_scale: Sequence[float],
    position_lower: Sequence[float],
    position_upper: Sequence[float],
    stiffness: Sequence[float],
    damping: Sequence[float],
    effort_limit: Sequence[float],
    config: ActionProjectionConfig,
    *,
    mode: str = "position_target_rate_torque",
) -> ProjectionReferenceResult:
    """Project one environment's action using scalar reference arithmetic."""

    use_rate, use_torque = _mode_flags(mode, config)
    vectors = (
        action,
        current_position,
        current_velocity,
        previous_target,
        default_position,
        action_scale,
        position_lower,
        position_upper,
        stiffness,
        damping,
        effort_limit,
    )
    joint_count = len(action)
    if joint_count == 0 or any(len(vector) != joint_count for vector in vectors):
        raise ValueError("all projection vectors must have the same nonzero joint count")
    numeric = [
        tuple(_finite_number(value, "projection input") for value in vector)
        for vector in vectors
    ]
    (
        checked_action,
        checked_position,
        checked_velocity,
        checked_previous,
        checked_default,
        checked_scale,
        checked_lower,
        checked_upper,
        checked_stiffness,
        checked_damping,
        checked_effort,
    ) = numeric

    output: dict[str, list[Any]] = {
        name: []
        for name in ProjectionReferenceResult.__dataclass_fields__
    }
    tolerance = config.projection_tolerance
    for values in zip(
        checked_action,
        checked_position,
        checked_velocity,
        checked_previous,
        checked_default,
        checked_scale,
        checked_lower,
        checked_upper,
        checked_stiffness,
        checked_damping,
        checked_effort,
        strict=True,
    ):
        raw, q, qd, previous, default, scale, pos_low, pos_high, kp, kd, effort = values
        if scale <= 0 or kp <= 0 or kd < 0 or effort <= 0 or pos_low >= pos_high:
            raise ValueError(
                "projection requires positive scale/stiffness/effort, nonnegative damping, "
                "and ordered position bounds"
            )
        raw_target = default + scale * raw
        action_low = default - scale * config.normalized_action_abs_bound
        action_high = default + scale * config.normalized_action_abs_bound

        lower = max(pos_low, action_low)
        upper = min(pos_high, action_high)
        action_relaxed = lower > upper
        if action_relaxed:
            lower, upper = pos_low, pos_high

        torque_bound = effort * config.torque_soft_bound_fraction
        torque_low = q + (kd * qd - torque_bound) / kp
        torque_high = q + (kd * qd + torque_bound) / kp
        torque_relaxed = False
        if use_torque:
            candidate_low = max(lower, torque_low)
            candidate_high = min(upper, torque_high)
            torque_relaxed = candidate_low > candidate_high
            if not torque_relaxed:
                lower, upper = candidate_low, candidate_high

        rate_relaxed = False
        if use_rate:
            rate_low = previous - config.max_target_delta_rad_per_transition
            rate_high = previous + config.max_target_delta_rad_per_transition
            candidate_low = max(lower, rate_low)
            candidate_high = min(upper, rate_high)
            rate_relaxed = candidate_low > candidate_high
            if not rate_relaxed:
                lower, upper = candidate_low, candidate_high

        target = min(max(raw_target, lower), upper)
        projected_action = (target - default) / scale
        raw_torque = kp * (raw_target - q) - kd * qd
        projected_torque = kp * (target - q) - kd * qd

        output["raw_action"].append(raw)
        output["projected_action"].append(projected_action)
        output["raw_target"].append(raw_target)
        output["projected_target"].append(target)
        output["target_lower"].append(lower)
        output["target_upper"].append(upper)
        output["raw_predicted_torque"].append(raw_torque)
        output["projected_predicted_torque"].append(projected_torque)
        output["projected_joints"].append(abs(projected_action - raw) > tolerance)
        output["action_bound_relaxed"].append(action_relaxed)
        output["torque_bound_relaxed"].append(torque_relaxed)
        output["target_rate_bound_relaxed"].append(rate_relaxed)
        output["raw_action_bound_violations"].append(
            abs(raw) > config.normalized_action_abs_bound + tolerance
        )
        output["projected_action_bound_violations"].append(
            abs(projected_action) > config.normalized_action_abs_bound + tolerance
        )
        output["raw_position_violations"].append(
            raw_target < pos_low - tolerance or raw_target > pos_high + tolerance
        )
        output["projected_position_violations"].append(
            target < pos_low - tolerance or target > pos_high + tolerance
        )
        output["raw_target_rate_violations"].append(
            abs(raw_target - previous)
            > config.max_target_delta_rad_per_transition + tolerance
        )
        output["projected_target_rate_violations"].append(
            abs(target - previous)
            > config.max_target_delta_rad_per_transition + tolerance
        )
        output["raw_predicted_torque_violations"].append(
            abs(raw_torque) > torque_bound + tolerance
        )
        output["projected_predicted_torque_violations"].append(
            abs(projected_torque) > torque_bound + tolerance
        )
    return ProjectionReferenceResult(
        **{name: tuple(values) for name, values in output.items()}
    )


@dataclass(frozen=True)
class TensorProjectionResult:
    projected_action: Any
    raw_target: Any
    projected_target: Any
    target_lower: Any
    target_upper: Any
    diagnostics: dict[str, Any]
    relaxation_masks: dict[str, Any]


def project_joint_position_actions_tensor(
    actions: Any,
    current_position: Any,
    current_velocity: Any,
    previous_target: Any,
    default_position: Any,
    action_scale: Any,
    position_lower: Any,
    position_upper: Any,
    stiffness: Any,
    damping: Any,
    effort_limit: Any,
    config: ActionProjectionConfig,
    *,
    mode: str = "position_target_rate_torque",
) -> TensorProjectionResult:
    """Vectorized tensor implementation for ``[num_envs, num_joints]`` actions.

    Static articulation inputs may be ``[num_joints]`` or broadcast-compatible
    ``[num_envs, num_joints]`` tensors.  Value/provenance validation belongs to
    the runtime adapter's construction path so this per-step function does not
    introduce GPU synchronizations.
    """

    import torch

    use_rate, use_torque = _mode_flags(mode, config)
    if len(actions.shape) != 2:
        raise ValueError("actions must have shape [num_envs, num_joints]")
    dynamic = (current_position, current_velocity, previous_target)
    if any(tuple(value.shape) != tuple(actions.shape) for value in dynamic):
        raise ValueError("dynamic projection tensors must match the action shape")

    raw_target = default_position + action_scale * actions
    action_low = (
        default_position - action_scale * config.normalized_action_abs_bound
    )
    action_high = (
        default_position + action_scale * config.normalized_action_abs_bound
    )
    lower = torch.maximum(position_lower, action_low)
    upper = torch.minimum(position_upper, action_high)
    action_relaxed = lower > upper
    lower = torch.where(action_relaxed, position_lower, lower)
    upper = torch.where(action_relaxed, position_upper, upper)

    torque_bound = effort_limit * config.torque_soft_bound_fraction
    torque_low = current_position + (damping * current_velocity - torque_bound) / stiffness
    torque_high = current_position + (damping * current_velocity + torque_bound) / stiffness
    torque_relaxed = torch.zeros_like(actions, dtype=torch.bool)
    if use_torque:
        candidate_lower = torch.maximum(lower, torque_low)
        candidate_upper = torch.minimum(upper, torque_high)
        torque_relaxed = candidate_lower > candidate_upper
        lower = torch.where(torque_relaxed, lower, candidate_lower)
        upper = torch.where(torque_relaxed, upper, candidate_upper)

    rate_relaxed = torch.zeros_like(actions, dtype=torch.bool)
    if use_rate:
        rate_low = previous_target - config.max_target_delta_rad_per_transition
        rate_high = previous_target + config.max_target_delta_rad_per_transition
        candidate_lower = torch.maximum(lower, rate_low)
        candidate_upper = torch.minimum(upper, rate_high)
        rate_relaxed = candidate_lower > candidate_upper
        lower = torch.where(rate_relaxed, lower, candidate_lower)
        upper = torch.where(rate_relaxed, upper, candidate_upper)

    projected_target = torch.maximum(torch.minimum(raw_target, upper), lower)
    projected_action = (projected_target - default_position) / action_scale
    raw_torque = stiffness * (raw_target - current_position) - damping * current_velocity
    projected_torque = (
        stiffness * (projected_target - current_position) - damping * current_velocity
    )
    tolerance = config.projection_tolerance
    delta = (projected_action - actions).abs()

    def fraction(mask: Any) -> Any:
        return mask.to(dtype=actions.dtype).mean(dim=1)

    diagnostics = {
        "projection_fraction": fraction(delta > tolerance),
        "mean_action_delta": delta.mean(dim=1),
        "max_action_delta": delta.max(dim=1).values,
        "any_constraint_relaxation_fraction": fraction(
            action_relaxed | torque_relaxed | rate_relaxed
        ),
        "action_bound_relaxation_fraction": fraction(action_relaxed),
        "torque_bound_relaxation_fraction": fraction(torque_relaxed),
        "target_rate_bound_relaxation_fraction": fraction(rate_relaxed),
        "raw_action_bound_violation_fraction": fraction(
            actions.abs() > config.normalized_action_abs_bound + tolerance
        ),
        "projected_action_bound_violation_fraction": fraction(
            projected_action.abs()
            > config.normalized_action_abs_bound + tolerance
        ),
        "raw_position_violation_fraction": fraction(
            (raw_target < position_lower - tolerance)
            | (raw_target > position_upper + tolerance)
        ),
        "projected_position_violation_fraction": fraction(
            (projected_target < position_lower - tolerance)
            | (projected_target > position_upper + tolerance)
        ),
        "raw_target_rate_violation_fraction": fraction(
            (raw_target - previous_target).abs()
            > config.max_target_delta_rad_per_transition + tolerance
        ),
        "projected_target_rate_violation_fraction": fraction(
            (projected_target - previous_target).abs()
            > config.max_target_delta_rad_per_transition + tolerance
        ),
        "raw_predicted_torque_violation_fraction": fraction(
            raw_torque.abs() > torque_bound + tolerance
        ),
        "projected_predicted_torque_violation_fraction": fraction(
            projected_torque.abs() > torque_bound + tolerance
        ),
    }
    return TensorProjectionResult(
        projected_action=projected_action,
        raw_target=raw_target,
        projected_target=projected_target,
        target_lower=lower,
        target_upper=upper,
        diagnostics=diagnostics,
        relaxation_masks={
            "action_bound": action_relaxed,
            "predicted_torque_bound": torque_relaxed,
            "target_rate_bound": rate_relaxed,
        },
    )
