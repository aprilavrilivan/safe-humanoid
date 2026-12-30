"""Versioned causal high-frequency torque-cost contract.

Unlike the legacy rolling FFT reward, this cost is available at every policy
transition without looking into the future.  A second-order Butterworth
high-pass filter runs at the physics rate on torque normalized by each joint's
live simulation effort bound.  The transition cost is the mean squared filter
output over joints and the physics samples inside that transition.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from safe_humanoid.safety.costs import BOUND_KIND, NORMALIZATION_SOURCE


PRIMARY_COST = "normalized_highpass_torque_energy"
RUNTIME_COST_KEY = "torque_hf"
FILTER_TYPE = "butterworth_highpass"


@dataclass(frozen=True)
class BiquadCoefficients:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


@dataclass(frozen=True)
class FrequencyDomainCostConfig:
    name: str
    physics_sample_rate_hz: float
    policy_rate_hz: float
    physics_samples_per_transition: int
    torque_limit_source: str
    soft_bound_fraction: float
    bound_kind: str
    filter_type: str
    filter_order: int
    high_pass_cutoff_hz: float
    reset_initialization: str
    primary_cost: str
    runtime_cost_key: str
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
            "filter_type": self.filter_type,
            "filter_order": self.filter_order,
            "high_pass_cutoff_hz": self.high_pass_cutoff_hz,
            "reset_initialization": self.reset_initialization,
            "primary_cost": self.primary_cost,
            "runtime_cost_key": self.runtime_cost_key,
            "hardware_limit_claim_available": self.hardware_limit_claim_available,
        }

    @property
    def coefficients(self) -> BiquadCoefficients:
        return butterworth_highpass_coefficients(
            self.physics_sample_rate_hz, self.high_pass_cutoff_hz
        )


def _positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be a positive finite number")
    return result


def butterworth_highpass_coefficients(
    sample_rate_hz: float, cutoff_hz: float
) -> BiquadCoefficients:
    """Return normalized direct-form-I coefficients for a 2-pole HP filter."""

    sample_rate_hz = _positive_number(sample_rate_hz, "sample rate")
    cutoff_hz = _positive_number(cutoff_hz, "cutoff")
    if cutoff_hz >= 0.5 * sample_rate_hz:
        raise ValueError("high-pass cutoff must be below Nyquist")
    k = math.tan(math.pi * cutoff_hz / sample_rate_hz)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    return BiquadCoefficients(
        b0=norm,
        b1=-2.0 * norm,
        b2=norm,
        a1=2.0 * (k * k - 1.0) * norm,
        a2=(1.0 - math.sqrt(2.0) * k + k * k) * norm,
    )


def load_frequency_domain_cost_config(path: str | Path) -> FrequencyDomainCostConfig:
    """Load the v1 causal high-frequency cost and reject ambiguous variants."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "name",
        "physics_sample_rate_hz",
        "policy_rate_hz",
        "physics_samples_per_transition",
        "torque_normalization",
        "filter",
        "reset_initialization",
        "aggregation",
        "primary_cost",
        "runtime_cost_key",
        "hardware_limit_claim_available",
        "notes",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid frequency-domain cost config fields")
    if payload["schema_version"] != 1 or payload["name"] != "causal_torque_highpass_v1":
        raise ValueError("unsupported frequency-domain cost schema or name")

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
    if normalization["source"] != NORMALIZATION_SOURCE or normalization["bound_kind"] != BOUND_KIND:
        raise ValueError("frequency cost must use labelled live simulation effort bounds")
    fraction = _positive_number(normalization["soft_bound_fraction"], "soft-bound fraction")
    if fraction > 1.0:
        raise ValueError("soft-bound fraction cannot exceed the simulation effort limit")

    filter_cfg = payload["filter"]
    if not isinstance(filter_cfg, dict) or set(filter_cfg) != {"type", "order", "cutoff_hz"}:
        raise ValueError("invalid high-pass filter definition")
    if filter_cfg["type"] != FILTER_TYPE or filter_cfg["order"] != 2:
        raise ValueError("v1 requires a second-order Butterworth high-pass filter")
    cutoff = _positive_number(filter_cfg["cutoff_hz"], "high-pass cutoff")
    butterworth_highpass_coefficients(physics_rate, cutoff)
    if payload["reset_initialization"] != "first_sample_steady_state_zero_output":
        raise ValueError("unsupported high-pass reset initialization")

    if payload["aggregation"] != {
        "physics_samples": "mean",
        "joints": "mean",
        "temporal_scope": "current_policy_transition",
    }:
        raise ValueError("unsupported frequency-domain cost aggregation")
    if payload["primary_cost"] != PRIMARY_COST or payload["runtime_cost_key"] != RUNTIME_COST_KEY:
        raise ValueError("unsupported frequency-domain primary cost")
    if payload["hardware_limit_claim_available"] is not False:
        raise ValueError("simulation research costs cannot support a hardware-limit claim")
    if not isinstance(payload["notes"], str) or not payload["notes"]:
        raise ValueError("frequency-domain notes must document semantics")

    return FrequencyDomainCostConfig(
        name=payload["name"],
        physics_sample_rate_hz=physics_rate,
        policy_rate_hz=policy_rate,
        physics_samples_per_transition=samples,
        torque_limit_source=normalization["source"],
        soft_bound_fraction=fraction,
        bound_kind=normalization["bound_kind"],
        filter_type=filter_cfg["type"],
        filter_order=filter_cfg["order"],
        high_pass_cutoff_hz=cutoff,
        reset_initialization=payload["reset_initialization"],
        primary_cost=payload["primary_cost"],
        runtime_cost_key=payload["runtime_cost_key"],
        hardware_limit_claim_available=False,
        notes=payload["notes"],
        source=source,
    )


def highpass_reference(samples: list[float], coefficients: BiquadCoefficients) -> list[float]:
    """Portable reset-safe scalar reference used by unit tests and audits."""

    if not samples:
        return []
    x1 = x2 = float(samples[0])
    y1 = y2 = 0.0
    result = [0.0]
    for raw in samples[1:]:
        x0 = float(raw)
        y0 = (
            coefficients.b0 * x0
            + coefficients.b1 * x1
            + coefficients.b2 * x2
            - coefficients.a1 * y1
            - coefficients.a2 * y2
        )
        result.append(y0)
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return result
