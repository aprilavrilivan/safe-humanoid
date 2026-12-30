"""Two transition-local CMDP costs for the exploratory PID PPO-Lagrangian method.

The actor sees the original task observations.  Only the cost critic receives
the causal high-pass filter state.  The contact proxy is evaluated from the
current simulator state after each transition, never from future success.
"""

from __future__ import annotations

from typing import Any, Callable

import torch


class HybridCMDPWrapper:
    """Expose peak excess and contact-weighted HF costs to SafeOnPolicyRunner."""

    def __init__(
        self,
        base_wrapper: Any,
        buffer: Any,
        contact_stage: Callable[[], torch.Tensor],
        *,
        contact_weight: float = 2.0,
    ) -> None:
        if contact_weight < 0:
            raise ValueError("contact weight must be nonnegative")
        self._base = base_wrapper
        self._buffer = buffer
        self.contact_weight = float(contact_weight)
        buffer.contact_stage_fn = contact_stage
        buffer.contact_weight = self.contact_weight
        buffer.peak_enabled = True
        self.num_envs = base_wrapper.num_envs
        self.device = base_wrapper.device
        self.max_episode_length = base_wrapper.max_episode_length
        self.num_actions = base_wrapper.num_actions
        self._hf_total = torch.zeros((), dtype=torch.float64, device=self.device)
        self._hf_samples = 0

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def episode_length_buf(self):
        return self._base.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self._base.episode_length_buf = value

    @classmethod
    def class_name(cls) -> str:
        return cls.__name__

    def _context(self, observations):
        getter = getattr(self._buffer, "cost_context", None)
        if getter is None:
            getter = getattr(self._buffer, "context", None)
        context = getter() if getter is not None else None
        if context is not None:
            observations["cmdp_context"] = context.clone()
        return observations

    def get_observations(self):
        return self._context(self._base.get_observations())

    def reset(self):
        observations, extras = self._base.reset()
        return self._context(observations), extras

    def step(self, actions):
        observations, rewards, dones, extras = self._base.step(actions)
        if hasattr(self._buffer, "transition_components"):
            components = self._buffer.transition_components()
            peak = components["torque_peak_excess"]
            hf = components["torque_hf"]
            weighted_hf = components["contact_torque_hf"]
            q = components["contact_stage"]
        else:
            peak = self._buffer.last_peak_excess
            hf = self._buffer.last_cost
            weighted_hf = self._buffer.last_contact_hf
            q = self._buffer.last_contact_stage
        costs = torch.stack((peak, weighted_hf), dim=1)
        self._hf_total.add_(hf.double().sum())
        self._hf_samples += hf.numel()
        result_extras = dict(extras)
        log = dict(result_extras.get("log", {}))
        log.update({
            "safe/peak_excess": peak.mean(),
            "safe/torque_hf_raw": hf.mean(),
            "safe/torque_hf_contact": weighted_hf.mean(),
            "safe/contact_stage": q.mean(),
        })
        result_extras["log"] = log
        result_extras["safe_humanoid_hybrid"] = {
            "torque_peak_excess": peak.clone(),
            "contact_torque_hf": weighted_hf.clone(),
            "contact_stage": q.clone(),
        }
        return self._context(observations), rewards, costs, dones, result_extras

    def hf_summary(self):
        return {
            "hf_cost_samples": self._hf_samples,
            "mean_hf_cost": float(self._hf_total.item()) / max(1, self._hf_samples),
        }

    def close(self):
        # DirectHFTorqueBuffer owns its physics-step hook. Manager-based
        # recorder terms are owned by the environment and their close method
        # requires a recorder-managed file_path argument.
        if not hasattr(self._buffer, "transition_components"):
            close_buffer = getattr(self._buffer, "close", None)
            if close_buffer is not None:
                close_buffer()
        return self._base.close()
