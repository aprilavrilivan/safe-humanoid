"""Portable contract and arithmetic tests for transition-local torque costs."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.safety.costs import (  # noqa: E402
    load_time_domain_cost_config,
    transition_torque_components_reference,
)

CONFIG = ROOT / "configs" / "safety" / "time_domain_costs.yaml"


class TestTimeDomainCosts(unittest.TestCase):
    def test_versioned_contract(self):
        config = load_time_domain_cost_config(CONFIG)
        self.assertEqual(config.name, "transition_torque_load_v1")
        self.assertEqual(config.physics_sample_rate_hz, 200)
        self.assertEqual(config.policy_rate_hz, 50)
        self.assertEqual(config.physics_samples_per_transition, 4)
        self.assertEqual(config.soft_bound_fraction, 0.8)
        self.assertEqual(config.bound_kind, "simulation_research_bound")
        self.assertFalse(config.hardware_limit_claim_available)

    def test_reference_formula_averages_current_transition_and_joints(self):
        # Environment 0 is exactly at each soft bound for all four physics samples.
        # Environment 1 is at twice each bound, so load=4 and squared excess=1.
        samples = [
            [[2.0, -4.0]] * 4,
            [[4.0, -8.0]] * 4,
        ]
        result = transition_torque_components_reference(samples, [[2.0, 4.0], [2.0, 4.0]])
        self.assertEqual(result.torque_load, (1.0, 4.0))
        self.assertEqual(result.torque_violation_fraction, (0.0, 1.0))
        self.assertEqual(result.torque_violation_severity, (0.0, 1.0))

        mixed = transition_torque_components_reference(
            [[[0.0, 2.0], [2.0, 0.0], [0.0, 2.0], [2.0, 0.0]]],
            [[2.0, 2.0]],
        )
        self.assertEqual(mixed.torque_load, (0.5,))
        self.assertEqual(mixed.torque_violation_fraction, (0.0,))

    def test_invalid_contract_and_signal_are_rejected(self):
        payload = json.loads(CONFIG.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cost.yaml"
            payload["physics_samples_per_transition"] = 5
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sample-rate ratio"):
                load_time_domain_cost_config(path)
            payload["physics_samples_per_transition"] = 4
            payload["hardware_limit_claim_available"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hardware-limit"):
                load_time_domain_cost_config(path)

        with self.assertRaisesRegex(ValueError, "joint-bound vector"):
            transition_torque_components_reference([[[1.0]]], [[1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "positive"):
            transition_torque_components_reference([[[1.0]]], [[0.0]])
        with self.assertRaisesRegex(ValueError, "finite"):
            transition_torque_components_reference([[[math.inf]]], [[1.0]])


if __name__ == "__main__":
    unittest.main()
