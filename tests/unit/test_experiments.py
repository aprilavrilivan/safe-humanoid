"""Portable experiment naming and checkpoint-resume tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from safe_humanoid.experiments import (
    checkpoint_iteration,
    experiment_method,
    latest_checkpoint,
    validate_resume_metadata,
)


class TestExperiments(unittest.TestCase):
    def test_method_names_are_stable(self):
        self.assertEqual(
            experiment_method("clean", ppo_lagrangian=False, action_projection="off"),
            "clean_ppo",
        )
        self.assertEqual(
            experiment_method(
                "clean", ppo_lagrangian=True,
                action_projection="position_target_rate_torque",
            ),
            "ppo_lagrangian_projection",
        )
        self.assertEqual(
            experiment_method(
                "time", ppo_lagrangian=False,
                action_projection="position_target_rate_torque",
            ),
            "time_reward_ppo_projection",
        )
        self.assertEqual(
            experiment_method(
                "transition_time", ppo_lagrangian=False,
                action_projection="off",
            ),
            "transition_time_reward_ppo",
        )

    def test_latest_checkpoint_uses_numeric_iteration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("model_9.pt", "model_100.pt", "model_bad.pt"):
                (root / name).write_bytes(b"")
            self.assertEqual(latest_checkpoint(root).name, "model_100.pt")
            self.assertEqual(checkpoint_iteration(root / "model_100.pt"), 100)

    def test_resume_contract_rejects_drift(self):
        validate_resume_metadata({"seed": 1, "method": "x"}, {"seed": 1})
        with self.assertRaisesRegex(ValueError, "seed"):
            validate_resume_metadata({"seed": 2}, {"seed": 1})


if __name__ == "__main__":
    unittest.main()
