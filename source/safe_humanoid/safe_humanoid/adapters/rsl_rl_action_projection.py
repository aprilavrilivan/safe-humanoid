"""RSL-RL wrapper that projects G1 joint-position actions before simulation.

The wrapper composes either Isaac Lab's stock four-output RSL-RL wrapper or
this project's five-output CMDP wrapper.  It does not change policy outputs or
log-probabilities; it only transforms the action executed by the environment
and exposes projection diagnostics in ``extras`` and the existing RSL logger.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from safe_humanoid.safety.action_projection import (
    ActionProjectionConfig,
    project_joint_position_actions_tensor,
)


ACTION_PROJECTION_EXTRAS_KEY = "action_projection"
ACTION_PROJECTION_LOG_PREFIX = "ActionProjection/"


class IsaacJointPositionProjectionRuntime:
    """Bind the portable projector to one pinned Isaac Lab G1 environment."""

    def __init__(self, env: Any, config: ActionProjectionConfig, mode: str):
        import torch
        from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

        self.env = env
        self.config = config
        self.mode = mode
        if mode not in config.allowed_modes:
            raise ValueError(f"unsupported action projection mode: {mode}")

        action_manager = env.action_manager
        if action_manager.active_terms != ["joint_pos"]:
            raise ValueError(
                "action projection v1 requires exactly one action term named 'joint_pos'"
            )
        term = action_manager.get_term("joint_pos")
        if not isinstance(term, JointPositionAction):
            raise ValueError("action projection v1 requires Isaac Lab JointPositionAction")
        if not term.cfg.use_default_offset:
            raise ValueError("action projection v1 requires use_default_offset=True")
        if term.cfg.clip is not None:
            raise ValueError(
                "action projection requires the joint action term clip to be disabled"
            )

        self._torch = torch
        self._term = term
        self._robot = term._asset
        self._joint_ids = term._joint_ids
        self.joint_names = tuple(term._joint_names)
        self._scale = term._scale
        self._default_position = term._offset
        self.num_envs = env.num_envs
        self.num_joints = term.action_dim
        expected_shape = (self.num_envs, self.num_joints)
        if action_manager.total_action_dim != self.num_joints:
            raise ValueError("action projection v1 does not support multiple action slices")

        physics_rate = 1.0 / env.cfg.sim.dt
        policy_rate = physics_rate / env.cfg.decimation
        if not math.isclose(
            policy_rate, config.policy_rate_hz, rel_tol=0, abs_tol=1.0e-6
        ):
            raise ValueError("action projection policy rate does not match the environment")

        if isinstance(self._scale, (int, float)):
            if not math.isfinite(float(self._scale)) or float(self._scale) <= 0:
                raise ValueError("joint action scale must be positive and finite")
        else:
            self._validate_tensor(self._scale, expected_shape, "joint action scale", positive=True)
        self._validate_tensor(
            self._default_position, expected_shape, "joint action default offset"
        )
        live_default = self._select(self._robot.data.default_joint_pos)
        if not torch.allclose(self._default_position, live_default, rtol=0, atol=1.0e-7):
            raise ValueError("joint action offset does not match the live default joint positions")
        self._validate_live_articulation()
        self._previous_target = self._select(self._robot.data.joint_pos).detach().clone()

    def _select(self, value: Any) -> Any:
        return value[:, self._joint_ids]

    def _validate_tensor(
        self,
        value: Any,
        shape: tuple[int, ...],
        label: str,
        *,
        positive: bool = False,
        nonnegative: bool = False,
    ) -> None:
        torch = self._torch
        if tuple(value.shape) != shape:
            raise ValueError(f"{label} has shape {tuple(value.shape)}, expected {shape}")
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"{label} must be finite")
        if positive and bool((value <= 0).any().item()):
            raise ValueError(f"{label} must be positive")
        if nonnegative and bool((value < 0).any().item()):
            raise ValueError(f"{label} must be nonnegative")

    def _live_inputs(self) -> dict[str, Any]:
        data = self._robot.data
        position_limits = data.soft_joint_pos_limits[:, self._joint_ids, :]
        return {
            "current_position": self._select(data.joint_pos),
            "current_velocity": self._select(data.joint_vel),
            "position_lower": position_limits[..., 0],
            "position_upper": position_limits[..., 1],
            "stiffness": self._select(data.joint_stiffness),
            "damping": self._select(data.joint_damping),
            "effort_limit": self._select(data.joint_effort_limits),
        }

    def _validate_live_articulation(self) -> None:
        expected = (self.num_envs, self.num_joints)
        live = self._live_inputs()
        self._validate_tensor(live["current_position"], expected, "joint position")
        self._validate_tensor(live["current_velocity"], expected, "joint velocity")
        self._validate_tensor(live["position_lower"], expected, "soft position lower bound")
        self._validate_tensor(live["position_upper"], expected, "soft position upper bound")
        if bool((live["position_lower"] >= live["position_upper"]).any().item()):
            raise ValueError("soft joint position bounds must be strictly ordered")
        self._validate_tensor(
            live["stiffness"], expected, "joint stiffness", positive=True
        )
        self._validate_tensor(
            live["damping"], expected, "joint damping", nonnegative=True
        )
        self._validate_tensor(
            live["effort_limit"], expected, "joint effort limit", positive=True
        )

    def project(self, actions: Any) -> Any:
        if tuple(actions.shape) != (self.num_envs, self.num_joints):
            raise ValueError(
                "projection action shape must be "
                f"{(self.num_envs, self.num_joints)}, got {tuple(actions.shape)}"
            )
        live = self._live_inputs()
        with self._torch.inference_mode():
            result = project_joint_position_actions_tensor(
                actions,
                live["current_position"],
                live["current_velocity"],
                self._previous_target,
                self._default_position,
                self._scale,
                live["position_lower"],
                live["position_upper"],
                live["stiffness"],
                live["damping"],
                live["effort_limit"],
                self.config,
                mode=self.mode,
            )
            self._previous_target.copy_(result.projected_target)
        return result

    def after_step(self, dones: Any) -> None:
        """Start the next episode's target-rate history at its reset pose."""

        done_mask = dones.to(device=self._previous_target.device, dtype=self._torch.bool)
        current = self._select(self._robot.data.joint_pos)
        self._previous_target.copy_(
            self._torch.where(done_mask.unsqueeze(1), current, self._previous_target)
        )

    def reset(self) -> None:
        self._previous_target.copy_(self._select(self._robot.data.joint_pos))

    def metadata(self) -> dict[str, object]:
        scale = (
            float(self._scale)
            if isinstance(self._scale, (int, float))
            else self._scale[0].detach().cpu().tolist()
        )
        return {
            **self.config.as_metadata(),
            "mode": self.mode,
            "action_term": "joint_pos",
            "joint_names": list(self.joint_names),
            "action_scale": scale,
            "default_joint_position_rad": (
                self._default_position[0].detach().cpu().tolist()
            ),
        }


class RslRlActionProjectionVecEnvWrapper:
    """Project actions while preserving four- or five-output RSL-RL contracts."""

    def __init__(
        self,
        base_wrapper: Any,
        config: ActionProjectionConfig,
        mode: str,
        *,
        runtime: Any | None = None,
    ) -> None:
        if mode not in config.allowed_modes:
            raise ValueError(f"unsupported action projection mode: {mode}")
        self._base = base_wrapper
        self.num_envs = base_wrapper.num_envs
        self.device = base_wrapper.device
        self.max_episode_length = base_wrapper.max_episode_length
        self.num_actions = base_wrapper.num_actions
        self.mode = mode
        self.config = config
        nested_base = base_wrapper
        while hasattr(nested_base, "_base"):
            nested_base = nested_base._base
        if getattr(nested_base, "clip_actions", None) is not None:
            raise ValueError(
                "action projection requires the underlying RSL-RL action clip to be disabled"
            )
        self._runtime = runtime or IsaacJointPositionProjectionRuntime(
            self.unwrapped, config, mode
        )
        self.contract = self._runtime.metadata()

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
        self._runtime.reset()
        return observations, extras

    def get_observations(self):
        return self._base.get_observations()

    def step(self, actions):
        projection = self._runtime.project(actions)
        output = self._base.step(projection.projected_action)
        if len(output) == 4:
            observations, rewards, dones, extras = output
            prefix = (observations, rewards)
        elif len(output) == 5:
            observations, rewards, costs, dones, extras = output
            prefix = (observations, rewards, costs)
        else:
            raise RuntimeError("action projection requires a four- or five-output wrapper")
        self._runtime.after_step(dones)
        result_extras = self._attach_diagnostics(extras, projection)
        return (*prefix, dones, result_extras)

    def _attach_diagnostics(self, extras: Any, projection: Any) -> dict[str, Any]:
        if not isinstance(extras, Mapping):
            raise TypeError("environment extras must be a mapping")
        if ACTION_PROJECTION_EXTRAS_KEY in extras:
            raise RuntimeError(
                f"environment extras already contains reserved key "
                f"{ACTION_PROJECTION_EXTRAS_KEY!r}"
            )
        result = dict(extras)
        log_key = "episode" if "episode" in result else "log"
        existing_log = result.get(log_key, {})
        if not isinstance(existing_log, Mapping):
            raise TypeError(f"extras[{log_key!r}] must be a mapping")
        log = dict(existing_log)
        for name, value in projection.diagnostics.items():
            metric = ACTION_PROJECTION_LOG_PREFIX + name
            if metric in log:
                raise RuntimeError(f"environment log already contains {metric!r}")
            log[metric] = value
        result[log_key] = log
        result[ACTION_PROJECTION_EXTRAS_KEY] = {
            "contract": self.contract,
            "diagnostics": projection.diagnostics,
            "relaxation_masks": projection.relaxation_masks,
        }
        return result

    def close(self):
        return self._base.close()
