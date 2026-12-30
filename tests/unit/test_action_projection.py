"""Portable tests for the deterministic action-projection core."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.safety.action_projection import (  # noqa: E402
    load_action_projection_config,
    project_joint_position_action_reference,
)

CONFIG = ROOT / "configs" / "safety" / "action_projection.yaml"


def project(
    *,
    action=(1.0,),
    position=(0.0,),
    velocity=(0.0,),
    previous=(0.0,),
    default=(0.0,),
    scale=(0.5,),
    lower=(-1.0,),
    upper=(1.0,),
    stiffness=(100.0,),
    damping=(1.0,),
    effort=(20.0,),
    mode="position_target_rate_torque",
):
    return project_joint_position_action_reference(
        action,
        position,
        velocity,
        previous,
        default,
        scale,
        lower,
        upper,
        stiffness,
        damping,
        effort,
        load_action_projection_config(CONFIG),
        mode=mode,
    )


class TestActionProjection(unittest.TestCase):
    def test_versioned_contract_is_explicitly_simulation_only(self):
        config = load_action_projection_config(CONFIG)
        self.assertEqual(config.name, "g1_joint_target_projection_v1")
        self.assertEqual(config.policy_rate_hz, 50.0)
        self.assertEqual(config.normalized_action_abs_bound, 1.0)
        self.assertEqual(config.max_target_delta_rad_per_transition, 0.25)
        self.assertEqual(config.torque_soft_bound_fraction, 0.8)
        self.assertFalse(config.hardware_limit_claim_available)

    def test_full_mode_projects_the_pd_torque_estimate(self):
        result = project()
        self.assertAlmostEqual(result.raw_target[0], 0.5)
        self.assertAlmostEqual(result.projected_target[0], 0.16)
        self.assertAlmostEqual(result.projected_action[0], 0.32)
        self.assertAlmostEqual(result.projected_predicted_torque[0], 16.0)
        self.assertTrue(result.raw_predicted_torque_violations[0])
        self.assertFalse(result.projected_predicted_torque_violations[0])
        self.assertFalse(result.torque_bound_relaxed[0])
        diagnostics = result.diagnostics()
        self.assertEqual(diagnostics["projection_fraction"], 1.0)
        self.assertAlmostEqual(diagnostics["mean_action_delta"], 0.68)
        self.assertEqual(diagnostics["raw_target_rate_violation_fraction"], 1.0)
        self.assertEqual(diagnostics["projected_target_rate_violation_fraction"], 0.0)

    def test_modes_only_enable_the_named_constraints(self):
        position_only = project(mode="position")
        self.assertAlmostEqual(position_only.projected_action[0], 1.0)
        self.assertFalse(position_only.target_rate_bound_relaxed[0])

        rate = project(action=(0.8,), mode="position_target_rate")
        self.assertAlmostEqual(rate.raw_target[0], 0.4)
        self.assertAlmostEqual(rate.projected_target[0], 0.25)
        self.assertAlmostEqual(rate.projected_action[0], 0.5)

    def test_infeasible_lower_priority_constraints_are_reported_and_relaxed(self):
        torque_conflict = project(
            action=(0.0,),
            position=(10.0,),
            previous=(0.0,),
        )
        self.assertTrue(torque_conflict.torque_bound_relaxed[0])
        self.assertAlmostEqual(torque_conflict.projected_target[0], 0.0)
        self.assertTrue(torque_conflict.projected_predicted_torque_violations[0])

        rate_conflict = project(previous=(1.0,))
        self.assertFalse(rate_conflict.torque_bound_relaxed[0])
        self.assertTrue(rate_conflict.target_rate_bound_relaxed[0])
        self.assertAlmostEqual(rate_conflict.projected_target[0], 0.16)

        action_conflict = project(
            action=(0.0,),
            default=(2.0,),
            mode="position",
        )
        self.assertTrue(action_conflict.action_bound_relaxed[0])
        self.assertAlmostEqual(action_conflict.projected_target[0], 1.0)
        self.assertAlmostEqual(action_conflict.projected_action[0], -2.0)
        self.assertFalse(action_conflict.projected_position_violations[0])
        diagnostics = action_conflict.diagnostics()
        self.assertEqual(diagnostics["any_constraint_relaxation_fraction"], 1.0)
        self.assertEqual(diagnostics["projected_action_bound_violation_fraction"], 1.0)

    def test_invalid_config_mode_and_vectors_are_rejected(self):
        payload = json.loads(CONFIG.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "projection.json"
            payload["constraints"]["torque_soft_bound_fraction"] = 1.1
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot exceed"):
                load_action_projection_config(path)

        with self.assertRaisesRegex(ValueError, "unsupported"):
            project(mode="hardware_safe")
        with self.assertRaisesRegex(ValueError, "same nonzero"):
            project_joint_position_action_reference(
                [0.0, 0.0],
                [0.0],
                [0.0],
                [0.0],
                [0.0],
                [0.5],
                [-1.0],
                [1.0],
                [100.0],
                [1.0],
                [20.0],
                load_action_projection_config(CONFIG),
            )
        with self.assertRaisesRegex(ValueError, "positive scale"):
            project(scale=(0.0,))


if __name__ == "__main__":
    unittest.main()
