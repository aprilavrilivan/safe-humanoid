"""Physics-rate high-frequency torque cost for Isaac Lab direct environments.

Factory and AutoMate are :class:`DirectRLEnv` tasks, so they do not run the
manager-based recorder used by the locomotion experiments.  This module keeps
the same causal Butterworth cost contract while attaching only to one concrete
environment instance.
"""

from __future__ import annotations

from typing import Any

import torch

from safe_humanoid.safety.frequency_costs import FrequencyDomainCostConfig


def _training_log(extras: dict[str, Any], hf_cost: torch.Tensor) -> dict[str, Any]:
    """Collect upstream scalar diagnostics under RSL-RL's reserved log key."""

    result = dict(extras.get("log", {}))
    for key, value in extras.items():
        if key.startswith("logs_") or key in {"successes", "curr_max_disp"}:
            result[key] = value
    result["safe/torque_hf_mean"] = hf_cost.mean()
    return result


class _HFStatistics:
    """GPU-resident aggregate transferred to the host only at shutdown."""

    def __init__(self, device):
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.samples = 0

    def update(self, values: torch.Tensor) -> None:
        self.total.add_(values.double().sum())
        self.samples += values.numel()

    def summary(self) -> dict[str, float | int]:
        return {
            "hf_cost_samples": self.samples,
            "mean_hf_cost": (
                float(self.total.item()) / self.samples if self.samples else 0.0
            ),
        }


class DirectHFTorqueBuffer:
    """Collect aligned load and normalized HF torque costs per transition."""

    def __init__(self, env: Any, config: FrequencyDomainCostConfig):
        physics_rate = 1.0 / float(env.cfg.sim.dt)
        policy_rate = physics_rate / int(env.cfg.decimation)
        if abs(physics_rate - config.physics_sample_rate_hz) > 1.0e-6:
            raise ValueError("HF cost physics rate does not match the direct environment")
        if abs(policy_rate - config.policy_rate_hz) > 1.0e-6:
            raise ValueError("HF cost policy rate does not match the direct environment")
        if int(env.cfg.decimation) != config.physics_samples_per_transition:
            raise ValueError("HF cost samples per transition must equal environment decimation")

        self.env = env
        self.config = config
        self.robot = env._robot
        limits = self.robot.data.joint_effort_limits.detach().clone()
        if limits.ndim != 2 or limits.shape[0] != env.num_envs:
            raise ValueError("unexpected joint effort limit shape")
        if not torch.isfinite(limits).all() or torch.any(limits <= 0):
            raise ValueError("joint effort limits must be positive and finite")
        self.soft_bounds = limits * config.soft_bound_fraction

        shape = tuple(limits.shape)
        self.x1 = torch.zeros(shape, device=env.device)
        self.x2 = torch.zeros(shape, device=env.device)
        self.y1 = torch.zeros(shape, device=env.device)
        self.y2 = torch.zeros(shape, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.transition_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_contact_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_contact_stage_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_load_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_peak_excess_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_raw_torque_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self.transition_speed_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self.last_cost = torch.zeros(env.num_envs, device=env.device)
        self.last_contact_hf = torch.zeros(env.num_envs, device=env.device)
        self.last_contact_stage = torch.zeros(env.num_envs, device=env.device)
        self.contact_stage_fn = None
        self.contact_weight = 0.0
        self.last_load_cost = torch.zeros(env.num_envs, device=env.device)
        self.last_peak_excess = torch.zeros(env.num_envs, device=env.device)
        self.peak_enabled = False
        self.last_raw_torque_hf = torch.zeros(env.num_envs, device=env.device)
        self.last_speed_hf = torch.zeros(env.num_envs, device=env.device)
        self.speed_x1 = torch.zeros(shape, device=env.device)
        self.speed_x2 = torch.zeros(shape, device=env.device)
        self.speed_y1 = torch.zeros(shape, device=env.device)
        self.speed_y2 = torch.zeros(shape, device=env.device)
        self.samples_in_transition = 0
        self.transition_id = 0
        self.coefficients = config.coefficients

        self._original_apply = env._apply_action
        self._original_step = env.sim.step
        self._original_reset_idx = env._reset_idx
        # DirectRLEnv calls ``_apply_action`` once before every decimated
        # physics substep.  Pair each call with exactly one simulator step.
        self._pending = False
        env._apply_action = self._apply_action
        env.sim.step = self._sim_step
        env._reset_idx = self._reset_idx

    def _apply_action(self, *args, **kwargs):
        result = self._original_apply(*args, **kwargs)
        if self._pending:
            raise RuntimeError("direct environment applied two actions without a physics step")
        self._pending = True
        return result

    def _sim_step(self, *args, **kwargs):
        result = self._original_step(*args, **kwargs)
        if self._pending:
            self.record(self.robot.data.applied_torque)
            self._pending = False
        return result

    def _reset_idx(self, env_ids):
        result = self._original_reset_idx(env_ids)
        self.reset_filter(env_ids)
        return result

    def record(self, torque: torch.Tensor) -> None:
        """Advance the causal filter by one physics sample on the GPU."""

        normalized = torque / self.soft_bounds
        self.transition_load_sum.add_(normalized.square().mean(dim=1))
        if self.peak_enabled:
            excess = (normalized.abs() - 1.0).clamp_min_(0.0)
            top_k = max(1, (normalized.shape[1] + 4) // 5)
            self.transition_peak_excess_sum.add_(excess.square().topk(top_k, dim=1).values.mean(dim=1))
        first = ~self.initialized
        self.x1[first] = normalized[first]
        self.x2[first] = normalized[first]
        self.y1[first] = 0
        self.y2[first] = 0

        c = self.coefficients
        filtered = (
            c.b0 * normalized
            + c.b1 * self.x1
            + c.b2 * self.x2
            - c.a1 * self.y1
            - c.a2 * self.y2
        )
        filtered[first] = 0
        speed = self.robot.root_physx_view.get_dof_velocities()
        self.speed_x1[first] = speed[first]
        self.speed_x2[first] = speed[first]
        self.speed_y1[first] = 0
        self.speed_y2[first] = 0
        filtered_speed = (
            c.b0 * speed
            + c.b1 * self.speed_x1
            + c.b2 * self.speed_x2
            - c.a1 * self.speed_y1
            - c.a2 * self.speed_y2
        )
        filtered_speed[first] = 0
        self.initialized.fill_(True)
        self.x2.copy_(self.x1)
        self.x1.copy_(normalized)
        self.y2.copy_(self.y1)
        self.y1.copy_(filtered)
        self.speed_x2.copy_(self.speed_x1)
        self.speed_x1.copy_(speed)
        self.speed_y2.copy_(self.speed_y1)
        self.speed_y1.copy_(filtered_speed)
        hf_sample = filtered.square().mean(dim=1)
        self.transition_sum.add_(hf_sample)
        if self.contact_stage_fn is not None:
            stage = self.contact_stage_fn().clamp(0.0, 1.0)
            self.transition_contact_hf_sum.add_(hf_sample * (1.0 + self.contact_weight * stage))
            self.transition_contact_stage_sum.add_(stage)
        self.transition_raw_torque_hf_sum.add_(
            (filtered * self.soft_bounds).square().mean(dim=1)
        )
        self.transition_speed_hf_sum.add_(filtered_speed.square().mean(dim=1))
        self.samples_in_transition += 1

        if self.samples_in_transition == self.config.physics_samples_per_transition:
            self.last_cost.copy_(
                self.transition_sum / float(self.config.physics_samples_per_transition)
            )
            if self.contact_stage_fn is not None:
                self.last_contact_hf.copy_(
                    self.transition_contact_hf_sum / float(self.config.physics_samples_per_transition)
                )
                self.last_contact_stage.copy_(
                    self.transition_contact_stage_sum / float(self.config.physics_samples_per_transition)
                )
            self.last_load_cost.copy_(
                self.transition_load_sum
                / float(self.config.physics_samples_per_transition)
            )
            self.last_peak_excess.copy_(
                self.transition_peak_excess_sum
                / float(self.config.physics_samples_per_transition)
            )
            self.last_raw_torque_hf.copy_(
                self.transition_raw_torque_hf_sum
                / float(self.config.physics_samples_per_transition)
            )
            self.last_speed_hf.copy_(
                self.transition_speed_hf_sum
                / float(self.config.physics_samples_per_transition)
            )
            self.transition_sum.zero_()
            self.transition_contact_hf_sum.zero_()
            self.transition_contact_stage_sum.zero_()
            self.transition_load_sum.zero_()
            self.transition_peak_excess_sum.zero_()
            self.transition_raw_torque_hf_sum.zero_()
            self.transition_speed_hf_sum.zero_()
            self.samples_in_transition = 0
            self.transition_id += 1
        elif self.samples_in_transition > self.config.physics_samples_per_transition:
            raise RuntimeError("HF cost crossed a policy-transition boundary")

    def reset_filter(self, env_ids=None) -> None:
        """Reset only causal history; retain the completed terminal cost."""

        indices = slice(None) if env_ids is None else env_ids
        self.x1[indices] = 0
        self.x2[indices] = 0
        self.y1[indices] = 0
        self.y2[indices] = 0
        self.speed_x1[indices] = 0
        self.speed_x2[indices] = 0
        self.speed_y1[indices] = 0
        self.speed_y2[indices] = 0
        self.initialized[indices] = False

    def context(self) -> torch.Tensor:
        return torch.cat((self.x1, self.x2, self.y1, self.y2), dim=1)

    def close(self) -> None:
        self.env._apply_action = self._original_apply
        self.env.sim.step = self._original_step
        self.env._reset_idx = self._original_reset_idx


class DirectHFMonitorWrapper:
    """Preserve stock RSL-RL's four-output API while computing HF telemetry."""

    def __init__(self, base_wrapper: Any, buffer: DirectHFTorqueBuffer):
        self._base = base_wrapper
        self._buffer = buffer
        self._stats = _HFStatistics(base_wrapper.device)

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        self._stats.update(self._buffer.last_cost)
        result_extras = dict(extras)
        result_extras["log"] = _training_log(extras, self._buffer.last_cost)
        result_extras["safe_humanoid_hf"] = {
            "torque_hf": self._buffer.last_cost.clone(),
            "transition_id": self._buffer.transition_id,
        }
        return observations, rewards, dones, result_extras

    def hf_summary(self):
        return self._stats.summary()

    def close(self):
        self._buffer.close()
        return self._base.close()


class DirectHFCMDPWrapper:
    """Adapt an RSL-RL direct-environment wrapper to the five-output runner."""

    def __init__(
        self,
        base_wrapper: Any,
        buffer: DirectHFTorqueBuffer,
        *,
        constraint_cost_key: str = "torque_hf",
    ):
        if constraint_cost_key not in {"torque_hf", "torque_load"}:
            raise ValueError("unsupported direct manipulation constraint cost")
        self._base = base_wrapper
        self._buffer = buffer
        self.constraint_cost_key = constraint_cost_key
        self.num_envs = base_wrapper.num_envs
        self.device = base_wrapper.device
        self.max_episode_length = base_wrapper.max_episode_length
        self.num_actions = base_wrapper.num_actions
        self._stats = _HFStatistics(base_wrapper.device)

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

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    def seed(self, seed: int = -1) -> int:
        return self._base.seed(seed)

    def _with_context(self, observations):
        observations["cmdp_context"] = self._buffer.context().clone()
        return observations

    def reset(self):
        observations, extras = self._base.reset()
        return self._with_context(observations), extras

    def get_observations(self):
        return self._with_context(self._base.get_observations())

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        self._stats.update(self._buffer.last_cost)
        result_extras = dict(extras)
        result_extras["log"] = _training_log(extras, self._buffer.last_cost)
        costs = (
            self._buffer.last_cost
            if self.constraint_cost_key == "torque_hf"
            else self._buffer.last_load_cost
        )
        result_extras["safe_humanoid_cmdp"] = {
            "torque_hf": self._buffer.last_cost.clone(),
            "torque_load": self._buffer.last_load_cost.clone(),
            "transition_id": self._buffer.transition_id,
        }
        return (
            self._with_context(observations),
            rewards,
            costs.clone(),
            dones,
            result_extras,
        )

    def hf_summary(self):
        return self._stats.summary()

    def close(self):
        self._buffer.close()
        return self._base.close()


class ManagerHFMonitorWrapper:
    """Clean-PPO monitor for manager environments using the recorder buffer."""

    def __init__(self, base_wrapper: Any):
        self._base = base_wrapper
        try:
            self._buffer = base_wrapper.unwrapped.safe_humanoid_time_cost_buffer
        except AttributeError as exc:
            raise ValueError("manager environment has no HF recorder") from exc
        self._stats = _HFStatistics(base_wrapper.device)

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        cost = self._buffer.transition_components()["torque_hf"]
        self._stats.update(cost)
        result_extras = dict(extras)
        result_extras["log"] = _training_log(extras, cost)
        result_extras["safe_humanoid_hf"] = {
            "torque_hf": cost.clone(),
            "transition_id": self._buffer.transition_components()["transition_id"].clone(),
        }
        return observations, rewards, dones, result_extras

    def hf_summary(self):
        return self._stats.summary()

    def close(self):
        return self._base.close()


class SafetyRewardPenaltyWrapper:
    """Subtract a transition-local safety cost from the task reward.

    The wrapped environment keeps the stock four-output RSL-RL contract.  The
    coefficient is positive, so the executed reward is ``r_task - beta*c``.
    """

    def __init__(self, base_wrapper: Any, cost_getter, coefficient: float, cost_key: str):
        if coefficient <= 0:
            raise ValueError("reward-penalty coefficient must be positive")
        if cost_key not in {"torque_load", "torque_hf"}:
            raise ValueError("unsupported reward-penalty cost")
        self._base = base_wrapper
        self._cost_getter = cost_getter
        self.coefficient = float(coefficient)
        self.cost_key = cost_key

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        cost = self._cost_getter()
        shaped = rewards - self.coefficient * cost
        result_extras = dict(extras)
        log = dict(result_extras.get("log", {}))
        log[f"safe/{self.cost_key}_reward_cost_mean"] = cost.mean()
        log["safe/reward_penalty_mean"] = (self.coefficient * cost).mean()
        result_extras["log"] = log
        result_extras["safe_humanoid_reward_penalty"] = {
            "cost_key": self.cost_key,
            "coefficient": self.coefficient,
            "cost": cost.clone(),
        }
        return observations, shaped, dones, result_extras

    def close(self):
        return self._base.close()


class NormalizedActionProjectionWrapper:
    """Project task-space actions onto box and transition-rate constraints.

    Factory and Franka manipulation policies emit normalized task-space
    commands rather than G1 joint-position targets.  Their portable runtime
    projection therefore operates in action space and deliberately makes no
    uncalibrated joint-torque claim.
    """

    def __init__(
        self,
        base_wrapper: Any,
        *,
        action_abs_bound: float = 1.0,
        max_action_delta: float = 0.25,
    ):
        if action_abs_bound <= 0 or max_action_delta <= 0:
            raise ValueError("projection bounds must be positive")
        self._base = base_wrapper
        self.action_abs_bound = float(action_abs_bound)
        self.max_action_delta = float(max_action_delta)
        self._previous = None

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    def reset(self):
        observations, extras = self._base.reset()
        self._previous = None
        return observations, extras

    def step(self, actions):
        import torch

        bounded = actions.clamp(-self.action_abs_bound, self.action_abs_bound)
        if self._previous is None:
            previous = torch.zeros_like(bounded)
        else:
            previous = self._previous
        projected = torch.maximum(
            torch.minimum(bounded, previous + self.max_action_delta),
            previous - self.max_action_delta,
        )
        delta = (projected - actions).abs()
        output = self._base.step(projected)
        if len(output) != 4:
            raise RuntimeError("manipulation action projection expects a PPO environment")
        observations, rewards, dones, extras = output
        self._previous = torch.where(dones.bool().unsqueeze(1), 0.0, projected).detach()
        result_extras = dict(extras)
        log = dict(result_extras.get("log", {}))
        log["ActionProjection/projection_fraction"] = (
            delta > 1.0e-7
        ).to(dtype=actions.dtype).mean(dim=1)
        log["ActionProjection/mean_action_delta"] = delta.mean(dim=1)
        result_extras["log"] = log
        result_extras["action_projection"] = {
            "action_abs_bound": self.action_abs_bound,
            "max_action_delta": self.max_action_delta,
            "projection_fraction": (delta > 1.0e-7).float().mean(dim=1),
            "mean_action_delta": delta.mean(dim=1),
        }
        return observations, rewards, dones, result_extras

    def close(self):
        return self._base.close()
