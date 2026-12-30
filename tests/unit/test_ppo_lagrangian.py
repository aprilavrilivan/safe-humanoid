"""Laptop tests for the PPO-Lagrangian experiment contract."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.algorithms.lagrangian import (  # noqa: E402
    LagrangeController,
    load_ppo_lagrangian_config,
    scalar_gae_reference,
)

CONFIG = ROOT / "configs" / "experiments" / "velocity_time_safe_rl.yaml"


class TestPPOLagrangianContract(unittest.TestCase):
    def test_versioned_config_and_dual_projection(self):
        config = load_ppo_lagrangian_config(CONFIG)
        self.assertEqual(config.method, "ppo_lagrangian")
        self.assertEqual(config.constraint_estimator, "rollout_mean_per_transition")
        self.assertEqual(config.average_cost_budget, 0.05)
        controller = LagrangeController(config)

        above = controller.update(0.15)
        self.assertAlmostEqual(above["constraint_gap"], 0.10)
        self.assertAlmostEqual(controller.value, 0.005)
        controller.update(0.0)
        self.assertAlmostEqual(controller.value, 0.0025)
        for _ in range(10):
            controller.update(0.0)
        self.assertEqual(controller.value, 0.0)

        controller.load_state_dict({"lagrange_multiplier": 2.5})
        self.assertEqual(controller.state_dict(), {"lagrange_multiplier": 2.5})

    def test_cost_gae_keeps_timeout_bootstrap_out_of_raw_cost(self):
        advantages, returns = scalar_gae_reference(
            signals=[1.0],
            values=[2.0],
            dones=[True],
            last_value=999.0,
            gamma=0.9,
            gae_lambda=0.95,
            timeout_bootstraps=[2.7],
        )
        self.assertAlmostEqual(advantages[0], 1.7)
        self.assertAlmostEqual(returns[0], 3.7)

        continuing_advantages, _ = scalar_gae_reference(
            signals=[1.0, 1.0],
            values=[0.0, 0.0],
            dones=[False, False],
            last_value=0.0,
            gamma=1.0,
            gae_lambda=1.0,
        )
        self.assertEqual(continuing_advantages, [2.0, 1.0])

    def test_invalid_config_and_controller_state_are_rejected(self):
        payload = json.loads(CONFIG.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "safe.yaml"
            payload["constraint"]["estimator"] = "episode_sum"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "estimator"):
                load_ppo_lagrangian_config(path)

        controller = LagrangeController(load_ppo_lagrangian_config(CONFIG))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            controller.load_state_dict({"lagrange_multiplier": 101.0})


if __name__ == "__main__":
    unittest.main()
