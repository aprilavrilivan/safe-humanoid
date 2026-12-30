"""Attach the versioned transition-local time-domain cost recorder."""

from __future__ import annotations

from safe_humanoid.safety.costs import TimeDomainCostConfig
from safe_humanoid.safety.frequency_costs import FrequencyDomainCostConfig
from safe_humanoid.telemetry.online_safety import TimeDomainCostRecorderCfg


def configure_time_domain_cost_recorder(recorder_cfg, config: TimeDomainCostConfig) -> None:
    """Apply the versioned contract to any recorder containing the cost term."""

    term_cfg = recorder_cfg.transition_torque
    term_cfg.physics_sample_rate_hz = config.physics_sample_rate_hz
    term_cfg.policy_rate_hz = config.policy_rate_hz
    term_cfg.physics_samples_per_transition = config.physics_samples_per_transition
    term_cfg.soft_bound_fraction = config.soft_bound_fraction


def apply_time_domain_cost_contract(env_cfg, config: TimeDomainCostConfig) -> None:
    """Expose the v1 torque cost without changing observations or task reward."""

    env_cfg.recorders = TimeDomainCostRecorderCfg()
    configure_time_domain_cost_recorder(env_cfg.recorders, config)


def configure_frequency_domain_cost_recorder(
    recorder_cfg, config: FrequencyDomainCostConfig
) -> None:
    """Enable the causal high-pass torque term on the shared recorder."""

    term_cfg = recorder_cfg.transition_torque
    term_cfg.high_frequency_enabled = True
    term_cfg.high_pass_filter_order = config.filter_order
    term_cfg.high_pass_cutoff_hz = config.high_pass_cutoff_hz


def apply_safety_cost_contract(
    env_cfg,
    time_config: TimeDomainCostConfig,
    frequency_config: FrequencyDomainCostConfig | None = None,
) -> None:
    """Attach load diagnostics and, when requested, the causal HF cost."""

    apply_time_domain_cost_contract(env_cfg, time_config)
    if frequency_config is None:
        return
    shared = (
        time_config.physics_sample_rate_hz == frequency_config.physics_sample_rate_hz
        and time_config.policy_rate_hz == frequency_config.policy_rate_hz
        and time_config.physics_samples_per_transition
        == frequency_config.physics_samples_per_transition
        and time_config.soft_bound_fraction == frequency_config.soft_bound_fraction
    )
    if not shared:
        raise ValueError("load and HF costs must share sampling and torque normalization")
    configure_frequency_domain_cost_recorder(env_cfg.recorders, frequency_config)
