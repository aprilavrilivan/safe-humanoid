"""Portable checks for the new dual-constraint controller and selection rule."""

from __future__ import annotations

import unittest
from pathlib import Path

from safe_humanoid.algorithms.lagrangian import MultiLagrangeController, load_ppo_lagrangian_config
from scripts.run_hybrid_pid_nine_tasks import budgets, select_validation, tracking_guard


ROOT = Path(__file__).resolve().parents[2]


class HybridPIDTests(unittest.TestCase):
    def test_independent_pid_multipliers_and_resume(self):
        config = load_ppo_lagrangian_config(
            ROOT / "configs/experiments/manipulation_peak_contact_hf_pid.yaml"
        )
        controller = MultiLagrangeController(config)
        metrics = controller.update([0.01, 0.02])
        self.assertEqual(controller.values[0], 0.0)
        self.assertGreater(controller.values[1], 0.0)
        self.assertIn("contact_hf/pid_integral", metrics)
        resumed = MultiLagrangeController(config)
        resumed.load_state_dict(controller.state_dict())
        self.assertEqual(resumed.state_dict(), controller.state_dict())

    def test_calibration_prefers_successful_episodes(self):
        manifest = {"calibration": {"budget_multiplier": 0.95, "minimum_budget": 1e-6}}
        summary = {
            "successful_episodes": 6,
            "mean_success_peak_excess_cost": 0.2,
            "mean_success_contact_hf_cost": 0.1,
            "mean_peak_excess_cost": 0.02,
            "mean_contact_hf_cost": 0.01,
        }
        values, source = budgets(summary, manifest)
        self.assertEqual(source, "successful_episodes")
        self.assertAlmostEqual(values["peak"], 0.19)
        self.assertAlmostEqual(values["contact_hf"], 0.095)

    def test_success_guard_excludes_low_success_checkpoint(self):
        clean = {"success_rate": 0.4, "mean_peak_excess_cost": 0.02, "mean_contact_hf_cost": 0.03}
        candidates = [
            (Path("early.pt"), {"success_rate": 0.38, "mean_contact_hf_cost": 0.03, "mean_peak_excess_cost": 0.02}),
            (Path("collapsed.pt"), {"success_rate": 0.1, "mean_contact_hf_cost": 0.001, "mean_peak_excess_cost": 0.001}),
        ]
        selected, passed, floor = select_validation(candidates, clean, "manipulation", 5.0)
        self.assertEqual(selected[0].name, "early.pt")
        self.assertTrue(passed)
        self.assertAlmostEqual(floor, 0.35)

    def test_success_guard_selects_lower_worst_cost_and_rejects_zero_success_baseline(self):
        clean = {"success_rate": 0.5, "mean_peak_excess_cost": 0.02, "mean_contact_hf_cost": 0.04}
        candidates = [
            (Path("high_success.pt"), {"success_rate": 0.52, "mean_peak_excess_cost": 0.019, "mean_contact_hf_cost": 0.04}),
            (Path("safer.pt"), {"success_rate": 0.47, "mean_peak_excess_cost": 0.015, "mean_contact_hf_cost": 0.02}),
        ]
        selected, passed, _ = select_validation(candidates, clean, "manipulation", 5.0)
        self.assertTrue(passed)
        self.assertEqual(selected[0].name, "safer.pt")
        selected, passed, _ = select_validation(candidates, {**clean, "success_rate": 0.0}, "manipulation", 5.0)
        self.assertFalse(passed)
        self.assertEqual(selected[0].name, "high_success.pt")

    def test_locomotion_tracking_guard_rejects_low_cost_standing_policy(self):
        clean = {
            "terminations": 0, "timeouts": 64,
            "mean_tracking_error_xy_m_s": 0.10,
            "mean_tracking_error_yaw_rad_s": 0.30,
            "mean_peak_excess_cost": 0.02, "mean_contact_hf_cost": 0.04,
        }
        capable = {**clean, "mean_tracking_error_xy_m_s": 0.115,
                   "mean_peak_excess_cost": 0.019, "mean_contact_hf_cost": 0.038}
        idle = {**clean, "mean_tracking_error_xy_m_s": 0.5,
                "mean_peak_excess_cost": 0.0001, "mean_contact_hf_cost": 0.0001}
        self.assertFalse(tracking_guard(idle, clean, "locomotion"))
        selected, passed, floor = select_validation(
            [(Path("capable.pt"), capable), (Path("idle.pt"), idle)],
            clean, "locomotion", 5.0,
        )
        self.assertTrue(passed)
        self.assertAlmostEqual(floor, 0.95)
        self.assertEqual(selected[0].name, "capable.pt")


if __name__ == "__main__":
    unittest.main()
