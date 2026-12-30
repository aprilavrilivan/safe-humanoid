"""Portable configuration and dual update for PPO-Lagrangian.

The simulator runtime lives under :mod:`safe_humanoid.algorithms.rsl_rl`.
This module intentionally depends only on the Python standard library so the
constraint definition and its arithmetic can be audited on a laptop.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


METHOD = "ppo_lagrangian"
COST_SIGNAL = "normalized_squared_torque_load"
HF_COST_SIGNAL = "normalized_highpass_torque_energy"
CONSTRAINT_ESTIMATOR = "rollout_mean_per_transition"
ADVANTAGE_FORMULA = "reward_advantage_minus_lagrange_cost_advantage"
_COST_KEYS = {
    COST_SIGNAL: "torque_load",
    HF_COST_SIGNAL: "torque_hf",
    "normalized_topk_torque_excess": "torque_peak_excess",
    "contact_weighted_highpass_torque_energy": "contact_torque_hf",
}


def _finite_number(value: object, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{label} must be a finite number >= {minimum}")
    return result


def _unit_interval(value: object, label: str, *, zero_allowed: bool) -> float:
    result = _finite_number(value, label)
    lower_ok = result >= 0.0 if zero_allowed else result > 0.0
    if not lower_ok or result > 1.0:
        bound = "[0, 1]" if zero_allowed else "(0, 1]"
        raise ValueError(f"{label} must be in {bound}")
    return result


@dataclass(frozen=True)
class ConstraintConfig:
    name: str
    cost_signal: str
    cost_key: str
    estimator: str
    average_cost_budget: float


@dataclass(frozen=True)
class PPOLagrangianConfig:
    """Versioned definition of a one- or multi-constraint PPO experiment."""

    schema_version: int
    name: str
    method: str
    constraints: tuple[ConstraintConfig, ...]
    cost_gamma: float
    cost_gae_lambda: float
    cost_critic_learning_rate: float
    cost_value_loss_coefficient: float
    initial_lagrange_multiplier: float
    lagrange_learning_rate: float
    max_lagrange_multiplier: float
    advantage_formula: str
    normalize_combined_advantage: bool
    normalize_costs_by_budget: bool
    notes: str
    source: Path
    pid_gains: tuple[float, float, float] | None = None
    pid_ema: float = 0.9
    pid_integral_limit: float = 10.0

    @property
    def cost_signal(self) -> str:
        return self.constraints[0].cost_signal

    @property
    def constraint_estimator(self) -> str:
        return self.constraints[0].estimator

    @property
    def average_cost_budget(self) -> float:
        return self.constraints[0].average_cost_budget

    @property
    def constraint_names(self) -> tuple[str, ...]:
        return tuple(constraint.name for constraint in self.constraints)

    @property
    def cost_keys(self) -> tuple[str, ...]:
        return tuple(constraint.cost_key for constraint in self.constraints)

    def as_metadata(self) -> dict[str, object]:
        common = {
            "name": self.name,
            "method": self.method,
            "cost_gamma": self.cost_gamma,
            "cost_gae_lambda": self.cost_gae_lambda,
            "cost_critic_learning_rate": self.cost_critic_learning_rate,
            "cost_value_loss_coefficient": self.cost_value_loss_coefficient,
            "initial_lagrange_multiplier": self.initial_lagrange_multiplier,
            "lagrange_learning_rate": self.lagrange_learning_rate,
            "max_lagrange_multiplier": self.max_lagrange_multiplier,
            "advantage_formula": self.advantage_formula,
            "normalize_combined_advantage": self.normalize_combined_advantage,
        }
        # Keep legacy checkpoint metadata byte-for-byte compatible.  New
        # scale-invariant experiments opt in explicitly.
        if self.normalize_costs_by_budget:
            common["normalize_costs_by_budget"] = True
        if self.pid_gains is not None:
            common["pid"] = {
                "kp": self.pid_gains[0], "ki": self.pid_gains[1],
                "kd": self.pid_gains[2], "ema": self.pid_ema,
                "integral_limit": self.pid_integral_limit,
            }
        if self.schema_version == 1:
            constraint = self.constraints[0]
            return {
                **common,
                "cost_signal": constraint.cost_signal,
                "constraint_estimator": constraint.estimator,
                "average_cost_budget": constraint.average_cost_budget,
            }
        return {
            **common,
            "schema_version": self.schema_version,
            "constraints": [
                {
                    "name": item.name,
                    "cost_signal": item.cost_signal,
                    "cost_key": item.cost_key,
                    "constraint_estimator": item.estimator,
                    "average_cost_budget": item.average_cost_budget,
                }
                for item in self.constraints
            ],
        }


def _parse_constraint(raw: object, label: str, *, legacy: bool) -> ConstraintConfig:
    expected = {"cost_signal", "estimator", "average_cost_budget"}
    if not legacy:
        expected |= {"name", "cost_key"}
    if not isinstance(raw, dict) or set(raw) != expected:
        raise ValueError(f"invalid {label} definition")
    signal = raw["cost_signal"]
    if signal not in _COST_KEYS or raw["estimator"] != CONSTRAINT_ESTIMATOR:
        raise ValueError("unsupported cost signal or constraint estimator")
    cost_key = _COST_KEYS[signal] if legacy else raw["cost_key"]
    if cost_key != _COST_KEYS[signal]:
        raise ValueError("constraint cost key does not match its signal")
    name = "load" if legacy else raw["name"]
    if not isinstance(name, str) or not name:
        raise ValueError("constraint name must be a non-empty string")
    return ConstraintConfig(
        name=name,
        cost_signal=signal,
        cost_key=cost_key,
        estimator=raw["estimator"],
        average_cost_budget=_finite_number(
            raw["average_cost_budget"], f"{label} average cost budget", minimum=0.0
        ),
    )


def load_ppo_lagrangian_config(path: str | Path) -> PPOLagrangianConfig:
    """Load legacy v1 or multi-constraint v2 definitions without silent drift."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    common_required = {
        "schema_version",
        "name",
        "method",
        "cost_critic",
        "lagrangian",
        "policy_advantage",
        "notes",
    }
    if not isinstance(payload, dict) or payload.get("schema_version") not in (1, 2, 3):
        raise ValueError("unsupported PPO-Lagrangian schema")
    schema_version = payload["schema_version"]
    constraint_field = "constraint" if schema_version == 1 else "constraints"
    expected_fields = common_required | {constraint_field}
    if schema_version == 3:
        expected_fields |= {"pid"}
    if set(payload) != expected_fields:
        raise ValueError("invalid PPO-Lagrangian config fields")
    allowed_names = {
        1: {"velocity_time_ppo_lagrangian_v1"},
        2: {
            "velocity_hf_ppo_lagrangian_v1",
            "velocity_load_hf_ppo_lagrangian_v1",
            "manipulation_hf_ppo_lagrangian_v1",
            "manipulation_load_ppo_lagrangian_v1",
        },
        3: {
            "velocity_peak_contact_hf_pid_v1",
            "manipulation_peak_contact_hf_pid_v1",
        },
    }
    if payload["name"] not in allowed_names[schema_version] or payload["method"] != METHOD:
        raise ValueError("unsupported PPO-Lagrangian experiment name or method")

    if schema_version == 1:
        constraints = (_parse_constraint(payload["constraint"], "constraint", legacy=True),)
    else:
        raw_constraints = payload["constraints"]
        if not isinstance(raw_constraints, list) or not 1 <= len(raw_constraints) <= 2:
            raise ValueError("v2 constraints must contain one or two entries")
        constraints = tuple(
            _parse_constraint(raw, f"constraint {index}", legacy=False)
            for index, raw in enumerate(raw_constraints)
        )
        if len({item.name for item in constraints}) != len(constraints):
            raise ValueError("constraint names must be unique")
        if len({item.cost_key for item in constraints}) != len(constraints):
            raise ValueError("constraint cost keys must be unique")
        expected_keys = {
            "velocity_hf_ppo_lagrangian_v1": ("torque_hf",),
            "velocity_load_hf_ppo_lagrangian_v1": ("torque_load", "torque_hf"),
            "manipulation_hf_ppo_lagrangian_v1": ("torque_hf",),
            "manipulation_load_ppo_lagrangian_v1": ("torque_load",),
            "velocity_peak_contact_hf_pid_v1": ("torque_peak_excess", "contact_torque_hf"),
            "manipulation_peak_contact_hf_pid_v1": ("torque_peak_excess", "contact_torque_hf"),
        }[payload["name"]]
        if tuple(item.cost_key for item in constraints) != expected_keys:
            raise ValueError("experiment name and ordered constraints do not match")

    critic = payload["cost_critic"]
    if not isinstance(critic, dict) or set(critic) != {
        "gamma", "gae_lambda", "learning_rate", "loss_coefficient"
    }:
        raise ValueError("invalid cost critic definition")
    cost_gamma = _unit_interval(critic["gamma"], "cost gamma", zero_allowed=False)
    cost_gae_lambda = _unit_interval(critic["gae_lambda"], "cost GAE lambda", zero_allowed=True)
    cost_lr = _finite_number(critic["learning_rate"], "cost critic learning rate", minimum=0.0)
    cost_loss_coef = _finite_number(
        critic["loss_coefficient"], "cost value loss coefficient", minimum=0.0
    )
    if cost_lr == 0.0 or cost_loss_coef == 0.0:
        raise ValueError("cost critic learning rate and loss coefficient must be positive")

    lagrangian = payload["lagrangian"]
    if not isinstance(lagrangian, dict) or set(lagrangian) != {
        "initial_value", "learning_rate", "max_value"
    }:
        raise ValueError("invalid Lagrangian definition")
    initial = _finite_number(lagrangian["initial_value"], "initial multiplier", minimum=0.0)
    dual_lr = _finite_number(lagrangian["learning_rate"], "Lagrange learning rate", minimum=0.0)
    maximum = _finite_number(lagrangian["max_value"], "maximum multiplier", minimum=0.0)
    if dual_lr == 0.0 or maximum == 0.0 or initial > maximum:
        raise ValueError("Lagrange values require 0 <= initial <= max and positive rates")

    advantage = payload["policy_advantage"]
    if not isinstance(advantage, dict) or set(advantage) not in (
        {"formula", "normalize_after_combination"},
        {"formula", "normalize_after_combination", "normalize_costs_by_budget"},
    ):
        raise ValueError("invalid policy advantage definition")
    if advantage["formula"] != ADVANTAGE_FORMULA:
        raise ValueError("unsupported constrained policy advantage formula")
    if not isinstance(advantage["normalize_after_combination"], bool):
        raise ValueError("normalize_after_combination must be boolean")
    normalize_costs_by_budget = advantage.get("normalize_costs_by_budget", False)
    if not isinstance(normalize_costs_by_budget, bool):
        raise ValueError("normalize_costs_by_budget must be boolean")
    if normalize_costs_by_budget and any(
        constraint.average_cost_budget <= 0.0 for constraint in constraints
    ):
        raise ValueError("budget-normalized costs require strictly positive budgets")
    if not isinstance(payload["notes"], str) or not payload["notes"]:
        raise ValueError("PPO-Lagrangian notes must document the provisional budget")

    pid_gains = None
    pid_ema = 0.9
    pid_integral_limit = 10.0
    if schema_version == 3:
        pid = payload["pid"]
        if not isinstance(pid, dict) or set(pid) != {"kp", "ki", "kd", "ema", "integral_limit"}:
            raise ValueError("invalid PID controller definition")
        pid_gains = tuple(
            _finite_number(pid[key], f"PID {key}", minimum=0.0)
            for key in ("kp", "ki", "kd")
        )
        if not any(pid_gains):
            raise ValueError("at least one PID gain must be positive")
        pid_ema = _unit_interval(pid["ema"], "PID EMA", zero_allowed=True)
        pid_integral_limit = _finite_number(
            pid["integral_limit"], "PID integral limit", minimum=0.0
        )
        if pid_integral_limit == 0:
            raise ValueError("PID integral limit must be positive")

    return PPOLagrangianConfig(
        schema_version=schema_version,
        name=payload["name"],
        method=payload["method"],
        constraints=constraints,
        cost_gamma=cost_gamma,
        cost_gae_lambda=cost_gae_lambda,
        cost_critic_learning_rate=cost_lr,
        cost_value_loss_coefficient=cost_loss_coef,
        initial_lagrange_multiplier=initial,
        lagrange_learning_rate=dual_lr,
        max_lagrange_multiplier=maximum,
        advantage_formula=advantage["formula"],
        normalize_combined_advantage=advantage["normalize_after_combination"],
        normalize_costs_by_budget=normalize_costs_by_budget,
        notes=payload["notes"],
        source=source,
        pid_gains=pid_gains,
        pid_ema=pid_ema,
        pid_integral_limit=pid_integral_limit,
    )


class LagrangeController:
    """Projected dual-ascent controller for an average-cost constraint."""

    def __init__(self, config: PPOLagrangianConfig):
        self.config = config
        self.value = config.initial_lagrange_multiplier

    def update(self, mean_cost: float) -> dict[str, float]:
        mean_cost = _finite_number(mean_cost, "mean transition cost", minimum=0.0)
        raw_gap = mean_cost - self.config.average_cost_budget
        gap = (
            raw_gap / self.config.average_cost_budget
            if self.config.normalize_costs_by_budget
            else raw_gap
        )
        candidate = self.value + self.config.lagrange_learning_rate * gap
        self.value = min(max(candidate, 0.0), self.config.max_lagrange_multiplier)
        return {
            "rollout_mean_step_cost": mean_cost,
            "cost_budget": self.config.average_cost_budget,
            "constraint_gap": gap,
            "raw_constraint_gap": raw_gap,
            "lagrange_multiplier": self.value,
        }

    def state_dict(self) -> dict[str, float]:
        return {"lagrange_multiplier": self.value}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or set(state) != {"lagrange_multiplier"}:
            raise ValueError("invalid Lagrange controller state")
        value = _finite_number(state["lagrange_multiplier"], "Lagrange multiplier", minimum=0.0)
        if value > self.config.max_lagrange_multiplier:
            raise ValueError("saved Lagrange multiplier exceeds configured maximum")
        self.value = value


class MultiLagrangeController:
    """Independent projected dual-ascent multipliers for each constraint."""

    def __init__(self, config: PPOLagrangianConfig):
        self.config = config
        self.values = [config.initial_lagrange_multiplier] * len(config.constraints)
        self._ema_gaps = [0.0] * len(config.constraints)
        self._integrals = [0.0] * len(config.constraints)
        self._previous_gaps = [0.0] * len(config.constraints)

    def update(self, mean_costs: list[float] | tuple[float, ...]) -> dict[str, float]:
        if len(mean_costs) != len(self.config.constraints):
            raise ValueError("mean cost vector does not match configured constraints")
        metrics: dict[str, float] = {}
        for index, (constraint, raw_cost) in enumerate(
            zip(self.config.constraints, mean_costs, strict=True)
        ):
            mean_cost = _finite_number(
                raw_cost, f"{constraint.name} mean transition cost", minimum=0.0
            )
            raw_gap = mean_cost - constraint.average_cost_budget
            gap = (
                raw_gap / constraint.average_cost_budget
                if self.config.normalize_costs_by_budget
                else raw_gap
            )
            if self.config.pid_gains is None:
                candidate = self.values[index] + self.config.lagrange_learning_rate * gap
            else:
                kp, ki, kd = self.config.pid_gains
                smoothed = self.config.pid_ema * self._ema_gaps[index] + (1 - self.config.pid_ema) * gap
                integral = min(max(self._integrals[index] + smoothed, -self.config.pid_integral_limit), self.config.pid_integral_limit)
                derivative = smoothed - self._previous_gaps[index]
                candidate = self.values[index] + kp * smoothed + ki * integral + kd * derivative
                # Do not wind up the integral while the multiplier is saturated.
                if 0.0 < candidate < self.config.max_lagrange_multiplier:
                    self._integrals[index] = integral
                self._ema_gaps[index] = smoothed
                self._previous_gaps[index] = smoothed
                metrics[f"{constraint.name}/pid_smoothed_gap"] = smoothed
                metrics[f"{constraint.name}/pid_integral"] = self._integrals[index]
            self.values[index] = min(
                max(candidate, 0.0), self.config.max_lagrange_multiplier
            )
            prefix = constraint.name
            metrics[f"{prefix}/rollout_mean_step_cost"] = mean_cost
            metrics[f"{prefix}/cost_budget"] = constraint.average_cost_budget
            metrics[f"{prefix}/constraint_gap"] = gap
            metrics[f"{prefix}/raw_constraint_gap"] = raw_gap
            metrics[f"{prefix}/lagrange_multiplier"] = self.values[index]
        if len(self.values) == 1:
            name = self.config.constraints[0].name
            metrics.update({
                "rollout_mean_step_cost": metrics[f"{name}/rollout_mean_step_cost"],
                "cost_budget": metrics[f"{name}/cost_budget"],
                "constraint_gap": metrics[f"{name}/constraint_gap"],
                "lagrange_multiplier": metrics[f"{name}/lagrange_multiplier"],
            })
        return metrics

    def state_dict(self) -> dict[str, object]:
        if len(self.values) == 1:
            return {"lagrange_multiplier": self.values[0]}
        result = {
            "constraint_names": list(self.config.constraint_names),
            "lagrange_multipliers": list(self.values),
        }
        if self.config.pid_gains is not None:
            result["pid_ema_gaps"] = list(self._ema_gaps)
            result["pid_integrals"] = list(self._integrals)
            result["pid_previous_gaps"] = list(self._previous_gaps)
        return result

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if len(self.values) == 1 and isinstance(state, dict) and set(state) == {
            "lagrange_multiplier"
        }:
            values = [state["lagrange_multiplier"]]
        elif isinstance(state, dict) and {
            "constraint_names", "lagrange_multipliers"
        }.issubset(state):
            allowed = {"constraint_names", "lagrange_multipliers"}
            if self.config.pid_gains is not None:
                allowed |= {"pid_ema_gaps", "pid_integrals", "pid_previous_gaps"}
            if set(state) != allowed:
                raise ValueError("invalid multi-constraint controller state")
            if state["constraint_names"] != list(self.config.constraint_names):
                raise ValueError("saved constraint names do not match the config")
            values = state["lagrange_multipliers"]
        else:
            raise ValueError("invalid multi-constraint Lagrange controller state")
        if not isinstance(values, list) or len(values) != len(self.values):
            raise ValueError("saved multiplier vector has the wrong length")
        checked = [
            _finite_number(value, "Lagrange multiplier", minimum=0.0)
            for value in values
        ]
        if any(value > self.config.max_lagrange_multiplier for value in checked):
            raise ValueError("saved Lagrange multiplier exceeds configured maximum")
        self.values = checked
        if self.config.pid_gains is not None:
            for field, target in (
                ("pid_ema_gaps", self._ema_gaps),
                ("pid_integrals", self._integrals),
                ("pid_previous_gaps", self._previous_gaps),
            ):
                entries = state[field]
                if not isinstance(entries, list) or len(entries) != len(target):
                    raise ValueError("saved PID vector has the wrong length")
                target[:] = [_finite_number(v, field) for v in entries]


def scalar_gae_reference(
    signals: list[float],
    values: list[float],
    dones: list[bool],
    last_value: float,
    gamma: float,
    gae_lambda: float,
    timeout_bootstraps: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    """Small scalar reference for the cost GAE used by the tensor storage."""

    if not signals or not (len(signals) == len(values) == len(dones)):
        raise ValueError("signals, values, and dones must have the same nonzero length")
    bootstraps = timeout_bootstraps or [0.0] * len(signals)
    if len(bootstraps) != len(signals):
        raise ValueError("timeout bootstraps must match the rollout length")
    gamma = _unit_interval(gamma, "gamma", zero_allowed=False)
    gae_lambda = _unit_interval(gae_lambda, "GAE lambda", zero_allowed=True)
    advantages = [0.0] * len(signals)
    returns = [0.0] * len(signals)
    next_advantage = 0.0
    for step in reversed(range(len(signals))):
        next_value = last_value if step == len(signals) - 1 else values[step + 1]
        continuation = 0.0 if dones[step] else 1.0
        delta = (
            float(signals[step])
            + float(bootstraps[step])
            + continuation * gamma * float(next_value)
            - float(values[step])
        )
        next_advantage = delta + continuation * gamma * gae_lambda * next_advantage
        advantages[step] = next_advantage
        returns[step] = next_advantage + float(values[step])
    return advantages, returns
