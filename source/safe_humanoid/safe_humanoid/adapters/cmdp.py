"""Algorithm-facing contract for constrained Markov decision processes.

This module has no simulator or tensor-library dependency.  The concrete
RSL-RL adapter uses these names and validation helpers, while laptop tests can
verify the contract without importing Isaac Sim or PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from safe_humanoid.safety.costs import TimeDomainCostConfig
from safe_humanoid.safety.frequency_costs import FrequencyDomainCostConfig


CMDP_EXTRAS_KEY = "cmdp"
PRIMARY_COST_KEY = "torque_load"
COST_COMPONENT_KEYS = (
    PRIMARY_COST_KEY,
    "torque_violation_fraction",
    "torque_violation_severity",
)
TRANSITION_ID_KEY = "transition_id"


@dataclass(frozen=True)
class CMDPContract:
    """Stable names and provenance attached to every CMDP transition."""

    name: str
    primary_cost_key: str
    constraint_cost_keys: tuple[str, ...]
    cost_component_keys: tuple[str, ...]
    physics_samples_per_transition: int
    hardware_limit_claim_available: bool

    @classmethod
    def from_time_domain_config(cls, config: TimeDomainCostConfig) -> CMDPContract:
        if config.primary_cost != "normalized_squared_torque_load":
            raise ValueError("unsupported CMDP primary cost")
        expected_diagnostics = COST_COMPONENT_KEYS[1:]
        if config.diagnostics != expected_diagnostics:
            raise ValueError("time-domain diagnostics do not match the CMDP contract")
        return cls(
            name=config.name,
            primary_cost_key=PRIMARY_COST_KEY,
            constraint_cost_keys=(PRIMARY_COST_KEY,),
            cost_component_keys=COST_COMPONENT_KEYS,
            physics_samples_per_transition=config.physics_samples_per_transition,
            hardware_limit_claim_available=config.hardware_limit_claim_available,
        )

    @classmethod
    def from_safety_configs(
        cls,
        time_config: TimeDomainCostConfig,
        frequency_config: FrequencyDomainCostConfig | None,
        constraint_cost_keys: Sequence[str],
    ) -> CMDPContract:
        keys = tuple(constraint_cost_keys)
        allowed = {PRIMARY_COST_KEY}
        if frequency_config is not None:
            allowed.add(frequency_config.runtime_cost_key)
        if not keys or len(keys) != len(set(keys)) or set(keys) - allowed:
            raise ValueError("CMDP constraints request unavailable cost components")
        components = list(COST_COMPONENT_KEYS)
        if frequency_config is not None:
            components.append(frequency_config.runtime_cost_key)
        return cls(
            name=(
                time_config.name
                if frequency_config is None
                else f"{time_config.name}+{frequency_config.name}"
            ),
            primary_cost_key=keys[0],
            constraint_cost_keys=keys,
            cost_component_keys=tuple(components),
            physics_samples_per_transition=time_config.physics_samples_per_transition,
            hardware_limit_claim_available=False,
        )

    def as_metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "primary_cost_key": self.primary_cost_key,
            "constraint_cost_keys": list(self.constraint_cost_keys),
            "cost_component_keys": list(self.cost_component_keys),
            "physics_samples_per_transition": self.physics_samples_per_transition,
            "hardware_limit_claim_available": self.hardware_limit_claim_available,
        }


def _leading_size(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if shape is not None:
        if len(shape) != 1:
            raise ValueError("each CMDP cost component must be a one-dimensional vector")
        return int(shape[0])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return len(value)
    raise ValueError("each CMDP cost component must be a vector")


def validate_cost_snapshot(
    components: Mapping[str, Any],
    num_envs: int,
    cost_component_keys: Sequence[str] = COST_COMPONENT_KEYS,
) -> None:
    """Check names and vector shapes without synchronizing GPU values to CPU."""

    expected = {*cost_component_keys, TRANSITION_ID_KEY}
    if not isinstance(components, Mapping) or set(components) != expected:
        raise ValueError("cost snapshot does not match the CMDP component contract")
    if num_envs <= 0:
        raise ValueError("CMDP adapter requires at least one environment")
    for name, value in components.items():
        if _leading_size(value) != num_envs:
            raise ValueError(f"CMDP component {name!r} does not match num_envs={num_envs}")
