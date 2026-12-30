"""Five-output RSL-RL-style wrapper for transition-cost CMDP training.

The stock RSL-RL runner consumes ``(obs, reward, done, extras)``.  The safe
runner consumes ``(obs, reward, costs, done, extras)`` from this wrapper.
Clean task reward and one or more nonnegative safety costs remain separate.
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from safe_humanoid.adapters.cmdp import (
    CMDPContract,
    CMDP_EXTRAS_KEY,
    TRANSITION_ID_KEY,
    validate_cost_snapshot,
)
from safe_humanoid.safety.costs import TimeDomainCostConfig
from safe_humanoid.safety.frequency_costs import FrequencyDomainCostConfig


def _clone(value: Any) -> Any:
    clone = getattr(value, "clone", None)
    return clone() if clone is not None else deepcopy(value)


def _ids_advanced_by_one(current: Any, previous: Any) -> bool:
    """Compare tensor or sequence IDs without importing PyTorch on laptops."""

    if hasattr(current, "detach"):
        comparison = (current == previous + 1).all()
        item = getattr(comparison, "item", None)
        return bool(item() if item is not None else comparison)
    return all(
        int(now) == int(before) + 1
        for now, before in zip(current, previous, strict=True)
    )


class RslRlCMDPVecEnvWrapper:
    """Expose clean reward and the transition-local torque cost separately.

    The implementation composes Isaac Lab's pinned ``RslRlVecEnvWrapper``
    instead of changing it.  ``base_wrapper`` is an injection seam for laptop
    contract tests; production code should pass an Isaac Lab environment.
    """

    def __init__(
        self,
        env: Any,
        cost_config: TimeDomainCostConfig,
        clip_actions: float | None = None,
        *,
        frequency_cost_config: FrequencyDomainCostConfig | None = None,
        constraint_cost_keys: tuple[str, ...] | list[str] = ("torque_load",),
        base_wrapper: Any | None = None,
        check_transition_ids: bool = False,
    ):
        if base_wrapper is None:
            from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

            base_wrapper = RslRlVecEnvWrapper(env, clip_actions=clip_actions)
        elif env is not None:
            raise ValueError("env must be None when injecting a base wrapper")
        self._base = base_wrapper
        self._expose_cost_context = "torque_hf" in constraint_cost_keys
        self.contract = CMDPContract.from_safety_configs(
            cost_config, frequency_cost_config, constraint_cost_keys
        )
        self.num_envs = self._base.num_envs
        self.device = self._base.device
        self.max_episode_length = self._base.max_episode_length
        self.num_actions = self._base.num_actions
        self.check_transition_ids = check_transition_ids
        try:
            self._cost_buffer = self.unwrapped.safe_humanoid_time_cost_buffer
        except AttributeError as exc:
            raise ValueError(
                "environment has no transition time-cost buffer; "
                "apply_time_domain_cost_contract must run before gym.make"
            ) from exc
        self._validate_recorder_config(cost_config, frequency_cost_config)
        snapshot = self._snapshot()
        self._last_transition_ids = snapshot[TRANSITION_ID_KEY]

    @property
    def env(self):
        return self._base.env

    @property
    def unwrapped(self):
        return self._base.unwrapped

    @property
    def cfg(self):
        return self._base.cfg

    @property
    def observation_space(self):
        return self._base.observation_space

    @property
    def action_space(self):
        return self._base.action_space

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    def __str__(self) -> str:
        return f"<{type(self).__name__}{self._base}>"

    def __repr__(self) -> str:
        return str(self)

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    def seed(self, seed: int = -1) -> int:
        return self._base.seed(seed)

    def reset(self):
        observations, extras = self._base.reset()
        self._last_transition_ids = self._snapshot()[TRANSITION_ID_KEY]
        return self._with_cost_context(observations), extras

    def get_observations(self):
        return self._with_cost_context(self._base.get_observations())

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        components = self._snapshot()
        current_ids = components[TRANSITION_ID_KEY]
        if self.check_transition_ids and not _ids_advanced_by_one(
            current_ids, self._last_transition_ids
        ):
            raise RuntimeError(
                "time-domain cost did not advance exactly once with the environment transition"
            )
        self._last_transition_ids = _clone(current_ids)

        if CMDP_EXTRAS_KEY in extras:
            raise RuntimeError(
                f"environment extras already contains reserved key {CMDP_EXTRAS_KEY!r}"
            )
        result_extras = dict(extras)
        terminated = _clone(self.unwrapped.reset_terminated)
        time_outs = _clone(self.unwrapped.reset_time_outs)
        result_extras[CMDP_EXTRAS_KEY] = {
            "contract": self.contract.as_metadata(),
            "cost_components": {
                name: components[name] for name in self.contract.cost_component_keys
            },
            "transition_id": current_ids,
            "terminated": terminated,
            "time_outs": time_outs,
        }
        costs = self._selected_costs(components)
        return self._with_cost_context(observations), rewards, costs, dones, result_extras

    def close(self):
        return self._base.close()

    def _validate_recorder_config(
        self,
        config: TimeDomainCostConfig,
        frequency_config: FrequencyDomainCostConfig | None,
    ) -> None:
        recorder = self._cost_buffer.cfg
        numeric_fields = (
            ("physics_sample_rate_hz", config.physics_sample_rate_hz),
            ("policy_rate_hz", config.policy_rate_hz),
            ("soft_bound_fraction", config.soft_bound_fraction),
        )
        if any(
            not math.isclose(getattr(recorder, field), expected, rel_tol=0, abs_tol=1.0e-9)
            for field, expected in numeric_fields
        ) or recorder.physics_samples_per_transition != config.physics_samples_per_transition:
            raise ValueError("runtime recorder does not match the time-domain cost config")
        if frequency_config is not None and (
            not recorder.high_frequency_enabled
            or recorder.high_pass_filter_order != frequency_config.filter_order
            or not math.isclose(
                recorder.high_pass_cutoff_hz,
                frequency_config.high_pass_cutoff_hz,
                rel_tol=0,
                abs_tol=1.0e-9,
            )
        ):
            raise ValueError("runtime recorder does not match the frequency-domain cost config")

    def _snapshot(self) -> dict[str, Any]:
        required = {*self.contract.cost_component_keys, TRANSITION_ID_KEY}
        snapshot = {
            name: _clone(value)
            for name, value in self._cost_buffer.transition_components().items()
            if name in required
        }
        validate_cost_snapshot(snapshot, self.num_envs, self.contract.cost_component_keys)
        return snapshot

    def _selected_costs(self, components: dict[str, Any]) -> Any:
        selected = [components[name] for name in self.contract.constraint_cost_keys]
        if len(selected) == 1:
            return selected[0]
        first = selected[0]
        if hasattr(first, "detach"):
            import torch

            return torch.stack(selected, dim=1)
        return [list(row) for row in zip(*selected, strict=True)]

    def _with_cost_context(self, observations: Any) -> Any:
        context_getter = getattr(self._cost_buffer, "cost_context", None)
        context = context_getter() if context_getter is not None else None
        if (
            not self._expose_cost_context
            or context is None
            or not hasattr(observations, "__setitem__")
        ):
            return observations
        observations["cmdp_context"] = _clone(context)
        return observations
