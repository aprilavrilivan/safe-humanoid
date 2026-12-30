"""GPU-resident 200 Hz signal windows for online reward engineering.

The pinned Isaac Lab recorder callback runs after every physics step. This term
does not export a dataset or transfer rollout samples to the CPU. Its torque
signal is the implicit-PD *estimate* exposed by Isaac Lab, not motor telemetry.
"""

from __future__ import annotations

import math

import torch
from isaaclab.managers import (
    DatasetExportMode,
    RecorderManagerBaseCfg,
    RecorderTerm,
    RecorderTermCfg,
)
from isaaclab.utils import configclass

from safe_humanoid.safety.costs import instantaneous_torque_components
from safe_humanoid.safety.frequency_costs import butterworth_highpass_coefficients


class TransitionTorqueCostBuffer(RecorderTerm):
    """Accumulate one normalized torque cost per policy transition.

    This is deliberately separate from :class:`OnlineSafetyBuffer`, whose
    ``time`` profile is the legacy 0.5-second rolling reward.  The last
    completed transition is retained across an automatic environment reset so
    a future CMDP adapter can still read the terminal transition's cost.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        physics_rate = 1.0 / env.cfg.sim.dt
        policy_rate = physics_rate / env.cfg.decimation
        if not math.isclose(physics_rate, cfg.physics_sample_rate_hz, rel_tol=0, abs_tol=1e-6):
            raise ValueError("transition cost physics sample rate does not match the environment")
        if not math.isclose(policy_rate, cfg.policy_rate_hz, rel_tol=0, abs_tol=1e-6):
            raise ValueError("transition cost policy rate does not match the environment")
        if cfg.physics_samples_per_transition != env.cfg.decimation:
            raise ValueError("transition cost sample count must equal environment decimation")
        if not 0 < cfg.soft_bound_fraction <= 1:
            raise ValueError("transition cost soft-bound fraction must lie in (0, 1]")
        if cfg.high_frequency_enabled:
            if cfg.high_pass_filter_order != 2:
                raise ValueError("causal torque HF cost requires a second-order filter")
            coefficients = butterworth_highpass_coefficients(
                cfg.physics_sample_rate_hz, cfg.high_pass_cutoff_hz
            )
        else:
            coefficients = None

        self._robot = env.scene["robot"]
        effort_limits = self._robot.data.joint_effort_limits
        expected_shape = (env.num_envs, len(self._robot.data.joint_names))
        if tuple(effort_limits.shape) != expected_shape:
            raise ValueError(
                "joint effort limits have shape "
                f"{tuple(effort_limits.shape)}, expected {expected_shape}"
            )
        if not torch.isfinite(effort_limits).all() or torch.any(effort_limits <= 0):
            raise ValueError("joint effort limits must be positive and finite")
        self._soft_torque_bounds = effort_limits.detach().clone() * cfg.soft_bound_fraction

        self._sample_counts = torch.zeros(
            env.num_envs, dtype=torch.int32, device=env.device
        )
        self._load_sum = torch.zeros(env.num_envs, device=env.device)
        self._peak_excess_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_peak_excess = torch.zeros(env.num_envs, device=env.device)
        self.peak_enabled = False
        self._violation_fraction_sum = torch.zeros(env.num_envs, device=env.device)
        self._violation_severity_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_load = torch.zeros(env.num_envs, device=env.device)
        self._last_violation_fraction = torch.zeros(env.num_envs, device=env.device)
        self._last_violation_severity = torch.zeros(env.num_envs, device=env.device)
        self._hf_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_hf = torch.zeros(env.num_envs, device=env.device)
        self._contact_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_contact_hf = torch.zeros(env.num_envs, device=env.device)
        self._contact_stage_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_contact_stage = torch.zeros(env.num_envs, device=env.device)
        self.contact_stage_fn = None
        self.contact_weight = 0.0
        self._raw_torque_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self._speed_hf_sum = torch.zeros(env.num_envs, device=env.device)
        self._last_raw_torque_hf = torch.zeros(env.num_envs, device=env.device)
        self._last_speed_hf = torch.zeros(env.num_envs, device=env.device)
        self._transition_ids = torch.zeros(
            env.num_envs, dtype=torch.int64, device=env.device
        )
        self._high_frequency_enabled = cfg.high_frequency_enabled
        if coefficients is not None:
            state_shape = expected_shape
            self._hp_x1 = torch.zeros(state_shape, device=env.device)
            self._hp_x2 = torch.zeros(state_shape, device=env.device)
            self._hp_y1 = torch.zeros(state_shape, device=env.device)
            self._hp_y2 = torch.zeros(state_shape, device=env.device)
            self._speed_hp_x1 = torch.zeros(state_shape, device=env.device)
            self._speed_hp_x2 = torch.zeros(state_shape, device=env.device)
            self._speed_hp_y1 = torch.zeros(state_shape, device=env.device)
            self._speed_hp_y2 = torch.zeros(state_shape, device=env.device)
            self._hp_initialized = torch.zeros(
                env.num_envs, dtype=torch.bool, device=env.device
            )
            # Keep reset state on the host so the 200 Hz hot path does not
            # call ``torch.any`` and synchronise the CUDA stream every step.
            # Recorder callbacks process every environment together, so one
            # branch after reset is sufficient to initialise all pending rows.
            self._hp_needs_initialization = True
            self._hp_coefficients = coefficients
        env.safe_humanoid_time_cost_buffer = self
        env.safe_humanoid_cost_buffer = self

    def reset(self, env_ids=None):
        indices = slice(None) if env_ids is None else env_ids
        self._sample_counts[indices] = 0
        self._load_sum[indices] = 0
        self._peak_excess_sum[indices] = 0
        self._violation_fraction_sum[indices] = 0
        self._violation_severity_sum[indices] = 0
        self._hf_sum[indices] = 0
        self._contact_hf_sum[indices] = 0
        self._contact_stage_sum[indices] = 0
        self._raw_torque_hf_sum[indices] = 0
        self._speed_hf_sum[indices] = 0
        if self._high_frequency_enabled:
            self._hp_x1[indices] = 0
            self._hp_x2[indices] = 0
            self._hp_y1[indices] = 0
            self._hp_y2[indices] = 0
            self._speed_hp_x1[indices] = 0
            self._speed_hp_x2[indices] = 0
            self._speed_hp_y1[indices] = 0
            self._speed_hp_y2[indices] = 0
            self._hp_initialized[indices] = False
            self._hp_needs_initialization = True

    def record_post_physics_decimation_step(self):
        load, fraction, severity = instantaneous_torque_components(
            self._robot.data.applied_torque, self._soft_torque_bounds
        )
        self._load_sum.add_(load)
        # Top 20% of joints preserves localized overloads hidden by a joint mean.
        if self.peak_enabled:
            normalized_excess = (self._robot.data.applied_torque.abs() / self._soft_torque_bounds - 1.0).clamp_min_(0.0)
            top_k = max(1, math.ceil(normalized_excess.shape[1] * 0.2))
            self._peak_excess_sum.add_(normalized_excess.square().topk(top_k, dim=1).values.mean(dim=1))
        self._violation_fraction_sum.add_(fraction)
        self._violation_severity_sum.add_(severity)
        if self._high_frequency_enabled:
            normalized_torque = self._robot.data.applied_torque / self._soft_torque_bounds
            first = None
            if self._hp_needs_initialization:
                first = ~self._hp_initialized
                self._hp_x1[first] = normalized_torque[first]
                self._hp_x2[first] = normalized_torque[first]
                self._hp_y1[first] = 0
                self._hp_y2[first] = 0
                joint_speed = self._robot.root_physx_view.get_dof_velocities()
                self._speed_hp_x1[first] = joint_speed[first]
                self._speed_hp_x2[first] = joint_speed[first]
                self._speed_hp_y1[first] = 0
                self._speed_hp_y2[first] = 0
                self._hp_initialized.fill_(True)
                self._hp_needs_initialization = False
            else:
                joint_speed = self._robot.root_physx_view.get_dof_velocities()
            c = self._hp_coefficients
            filtered = (
                c.b0 * normalized_torque
                + c.b1 * self._hp_x1
                + c.b2 * self._hp_x2
                - c.a1 * self._hp_y1
                - c.a2 * self._hp_y2
            )
            if first is not None:
                filtered[first] = 0
            filtered_speed = (
                c.b0 * joint_speed
                + c.b1 * self._speed_hp_x1
                + c.b2 * self._speed_hp_x2
                - c.a1 * self._speed_hp_y1
                - c.a2 * self._speed_hp_y2
            )
            if first is not None:
                filtered_speed[first] = 0
            self._hp_x2.copy_(self._hp_x1)
            self._hp_x1.copy_(normalized_torque)
            self._hp_y2.copy_(self._hp_y1)
            self._hp_y1.copy_(filtered)
            self._speed_hp_x2.copy_(self._speed_hp_x1)
            self._speed_hp_x1.copy_(joint_speed)
            self._speed_hp_y2.copy_(self._speed_hp_y1)
            self._speed_hp_y1.copy_(filtered_speed)
            hf_sample = filtered.square().mean(dim=1)
            self._hf_sum.add_(hf_sample)
            if self.contact_stage_fn is not None:
                stage = self.contact_stage_fn().clamp(0.0, 1.0)
                self._contact_hf_sum.add_(hf_sample * (1.0 + self.contact_weight * stage))
                self._contact_stage_sum.add_(stage)
            self._raw_torque_hf_sum.add_(
                (filtered * self._soft_torque_bounds).square().mean(dim=1)
            )
            self._speed_hf_sum.add_(filtered_speed.square().mean(dim=1))
        self._sample_counts.add_(1)
        complete = self._sample_counts == self.cfg.physics_samples_per_transition
        denominator = float(self.cfg.physics_samples_per_transition)
        self._last_load[complete] = self._load_sum[complete] / denominator
        self._last_peak_excess[complete] = self._peak_excess_sum[complete] / denominator
        self._last_violation_fraction[complete] = (
            self._violation_fraction_sum[complete] / denominator
        )
        self._last_violation_severity[complete] = (
            self._violation_severity_sum[complete] / denominator
        )
        self._last_hf[complete] = self._hf_sum[complete] / denominator
        if self.contact_stage_fn is not None:
            self._last_contact_hf[complete] = self._contact_hf_sum[complete] / denominator
            self._last_contact_stage[complete] = self._contact_stage_sum[complete] / denominator
        self._last_raw_torque_hf[complete] = (
            self._raw_torque_hf_sum[complete] / denominator
        )
        self._last_speed_hf[complete] = self._speed_hf_sum[complete] / denominator
        self._transition_ids[complete] += 1
        self._sample_counts[complete] = 0
        self._load_sum[complete] = 0
        self._peak_excess_sum[complete] = 0
        self._violation_fraction_sum[complete] = 0
        self._violation_severity_sum[complete] = 0
        self._hf_sum[complete] = 0
        self._contact_hf_sum[complete] = 0
        self._contact_stage_sum[complete] = 0
        self._raw_torque_hf_sum[complete] = 0
        self._speed_hf_sum[complete] = 0
        return None, None

    def transition_components(self) -> dict[str, torch.Tensor]:
        """Return cached components for the most recently completed transition."""

        components = {
            "torque_load": self._last_load,
            "torque_peak_excess": self._last_peak_excess,
            "torque_violation_fraction": self._last_violation_fraction,
            "torque_violation_severity": self._last_violation_severity,
            "transition_id": self._transition_ids,
        }
        if self._high_frequency_enabled:
            components["torque_hf"] = self._last_hf
            if self.contact_stage_fn is not None:
                components["contact_torque_hf"] = self._last_contact_hf
                components["contact_stage"] = self._last_contact_stage
        return components

    def cost_context(self) -> torch.Tensor | None:
        """Return causal filter state for the cost critic, never for the actor."""

        if not self._high_frequency_enabled:
            return None
        return torch.cat(
            (self._hp_x1, self._hp_x2, self._hp_y1, self._hp_y2), dim=1
        )

    @property
    def soft_torque_bounds(self) -> torch.Tensor:
        """Per-environment research bounds used as the normalization denominator."""

        return self._soft_torque_bounds

    @property
    def last_raw_torque_hf(self) -> torch.Tensor:
        """Physical-unit high-pass torque energy for the last transition."""

        return self._last_raw_torque_hf

    @property
    def last_speed_hf(self) -> torch.Tensor:
        """Physical-unit high-pass joint-speed energy for the last transition."""

        return self._last_speed_hf


@configclass
class TransitionTorqueCostBufferCfg(RecorderTermCfg):
    class_type: type = TransitionTorqueCostBuffer
    physics_sample_rate_hz: float = 200.0
    policy_rate_hz: float = 50.0
    physics_samples_per_transition: int = 4
    soft_bound_fraction: float = 0.8
    high_frequency_enabled: bool = False
    high_pass_filter_order: int = 2
    high_pass_cutoff_hz: float = 25.0


@configclass
class TimeDomainCostRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset: bool = False
    export_in_close: bool = False
    transition_torque: TransitionTorqueCostBufferCfg = TransitionTorqueCostBufferCfg()


class OnlineSafetyBuffer(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not math.isclose(1.0 / env.cfg.sim.dt, cfg.sample_rate_hz, rel_tol=0, abs_tol=1e-6):
            raise ValueError("online safety reward requires the configured physics sample rate")
        if cfg.profile not in ("time", "frequency") or cfg.window_samples < 2:
            raise ValueError("online safety buffer needs a time or frequency profile")
        self._robot = env.scene["robot"]
        self._cursor = 0
        self._physics_ticks = 0
        self._last_fft_tick = 0
        self._counts = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        shape = (env.num_envs, len(self._robot.data.joint_names), cfg.window_samples)
        self._torques = torch.zeros(shape, device=env.device)
        self._speeds = torch.zeros(shape, device=env.device) if cfg.profile == "frequency" else None
        self._frequency_cost = torch.zeros(env.num_envs, device=env.device)
        if cfg.profile == "frequency":
            self._hann = torch.hann_window(cfg.window_samples, periodic=False, device=env.device)
            frequencies = torch.fft.rfftfreq(
                cfg.window_samples, d=1.0 / cfg.sample_rate_hz
            ).to(env.device)
            lower, upper = cfg.band_hz
            self._band_mask = (frequencies >= lower) & (
                (frequencies < upper) | ((frequencies == upper) & (upper == cfg.sample_rate_hz / 2))
            )
            self._one_sided = torch.full_like(frequencies, 2.0)
            self._one_sided[0] = 1.0
            self._one_sided[-1] = 1.0
        # RecorderManager is constructed before RewardManager in Isaac Lab 2.3.2.
        env.safe_humanoid_safety_buffer = self

    def reset(self, env_ids=None):
        indices = slice(None) if env_ids is None else env_ids
        self._counts[indices] = 0
        self._torques[indices] = 0
        if self._speeds is not None:
            self._speeds[indices] = 0
        self._frequency_cost[indices] = 0

    def record_post_physics_decimation_step(self):
        self._torques[:, :, self._cursor] = self._robot.data.applied_torque
        if self._speeds is not None:
            # The cached robot.data.joint_vel is updated *after* this callback.
            self._speeds[:, :, self._cursor] = self._robot.root_physx_view.get_dof_velocities()
        self._cursor = (self._cursor + 1) % self.cfg.window_samples
        self._physics_ticks += 1
        self._counts.add_(1).clamp_(max=self.cfg.window_samples)
        return None, None

    def time_cost(self) -> torch.Tensor:
        """Mean-joint squared rolling torque RMS, normalized by a soft reference."""

        denominator = self._counts.clamp(min=1).to(self._torques.dtype).unsqueeze(1)
        mean_square = self._torques.square().sum(dim=2) / denominator
        return mean_square.mean(dim=1) / self.cfg.torque_reference_nm**2

    def _band_power(self, history: torch.Tensor, reference: float) -> torch.Tensor:
        ordered = torch.roll(history, shifts=-self._cursor, dims=-1)
        centered = ordered - ordered.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(centered * self._hann, dim=-1)
        power = spectrum.abs().square() * self._one_sided
        power = power[..., self._band_mask].sum(dim=-1)
        return power.mean(dim=1) / (
            self.cfg.window_samples * self._hann.square().sum() * reference**2
        )

    def frequency_cost(self) -> torch.Tensor:
        """Held high-band Welch-like power; refreshed every configured hop."""

        if self._physics_ticks - self._last_fft_tick >= self.cfg.hop_samples:
            self._last_fft_tick = self._physics_ticks
            valid = self._counts >= self.cfg.window_samples
            self._frequency_cost[~valid] = 0
            if torch.any(valid):
                torque_power = self._band_power(
                    self._torques[valid], self.cfg.torque_reference_nm
                )
                speed_power = self._band_power(
                    self._speeds[valid], self.cfg.joint_speed_reference_rad_s
                )
                self._frequency_cost[valid] = 0.5 * (torque_power + speed_power)
        return self._frequency_cost


@configclass
class OnlineSafetyBufferCfg(RecorderTermCfg):
    class_type: type = OnlineSafetyBuffer
    profile: str = "time"
    sample_rate_hz: float = 200.0
    window_samples: int = 100
    hop_samples: int = 0
    band_hz: tuple[float, float] = (25.0, 100.0)
    torque_reference_nm: float = 50.0
    joint_speed_reference_rad_s: float = 10.0


@configclass
class OnlineSafetyRecorderCfg(RecorderManagerBaseCfg):
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset: bool = False
    export_in_close: bool = False
    safety_buffer: OnlineSafetyBufferCfg = OnlineSafetyBufferCfg()
