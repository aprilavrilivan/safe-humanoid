"""The safe matrix planner must be complete, selective, and read-only."""

from __future__ import annotations

import subprocess
import sys
import json
import tempfile
import unittest
from pathlib import Path

from safe_humanoid.experiments import validate_evaluation_artifacts

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "safe_experiment_matrix.py"


class TestSafeExperimentMatrix(unittest.TestCase):
    def test_evaluation_validation_rejects_zero_sample_placeholders(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            checkpoint = run / "model_1499.pt"
            checkpoint.touch()
            (run / "metadata.json").write_text(json.dumps({
                "checkpoint": str(checkpoint),
            }))
            (run / "summary.json").write_text(json.dumps({
                "samples": 0, "time_cost_transitions": 0,
                "terminations": 0, "timeouts": 0,
            }))
            (run / "safety_summary.json").write_text(json.dumps({
                "temporal_aggregate": {"physics_samples": 0, "episode_count": 0},
                "frequency_aggregate": {"episode_count": 0},
            }))
            complete, reason = validate_evaluation_artifacts(
                run, checkpoint=checkpoint, num_envs=4, episodes_per_env=5
            )
            self.assertFalse(complete)
            self.assertIn("no policy samples", reason)

    def test_evaluation_validation_can_skip_physics_safety_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            checkpoint = run / "model_1499.pt"
            checkpoint.touch()
            (run / "metadata.json").write_text(json.dumps({
                "checkpoint": str(checkpoint),
                "frequency_cost_contract": {"name": "causal_hf_torque_v1"},
            }))
            (run / "summary.json").write_text(json.dumps({
                "samples": 32,
                "time_cost_transitions": 32,
                "frequency_cost_transitions": 32,
                "terminations": 0,
                "timeouts": 32,
            }))
            complete, reason = validate_evaluation_artifacts(
                run,
                checkpoint=checkpoint,
                num_envs=32,
                episodes_per_env=1,
                require_safety=False,
            )
            self.assertTrue(complete, reason)

    def test_default_plan_has_forty_eight_runs_and_no_writes(self):
        batch = ROOT / "logs" / "rsl_rl" / "safe_matrix" / "unit-safe-plan"
        result = subprocess.run([
            sys.executable, str(SCRIPT), "plan",
            "--batch-name", "unit-safe-plan",
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.count("scripts/train.py"), 36)
        self.assertEqual(result.stdout.count("scripts/train_time_safe_rl.py"), 12)
        self.assertEqual(result.stdout.count("evaluate_all.py"), 48)
        self.assertIn("--reward-profile transition_time", result.stdout)
        self.assertEqual(result.stdout.count("--time-cost-config"), 24)
        self.assertIn("--scenarios nominal", result.stdout)
        self.assertIn("[PLAN] 48 training runs; 48 within-task evaluations", result.stdout)
        self.assertFalse(batch.exists())

    def test_selective_budget_and_video_plan(self):
        result = subprocess.run([
            sys.executable, str(SCRIPT), "plan",
            "--batch-name", "unit-safe-select",
            "--methods", "ppo_lagrangian",
            "--scenarios", "abrupt",
            "--seeds", "2",
            "--cost-budget", "0.0125",
            "--video-seed", "2",
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.count("train_time_safe_rl.py"), 1)
        self.assertIn("--cost-budget 0.0125", result.stdout)
        self.assertIn("--video-scenarios abrupt", result.stdout)
        self.assertIn("--scenarios abrupt", result.stdout)

    def test_unknown_method_is_rejected(self):
        result = subprocess.run([
            sys.executable, str(SCRIPT), "plan",
            "--batch-name", "unit-safe-bad",
            "--methods", "not_a_method",
        ], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)

    def test_frequency_plan_builds_two_new_methods_with_named_budgets(self):
        result = subprocess.run([
            sys.executable, str(SCRIPT), "plan",
            "--batch-name", "unit-frequency-plan",
            "--manifest", str(
                ROOT / "configs" / "experiments" / "velocity_frequency_safe_matrix.yaml"
            ),
            "--methods", "ppo_lagrangian_hf", "ppo_lagrangian_load_hf",
            "--load-budget", "0.04",
            "--hf-budget", "0.008",
            "--parallel", "12",
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.count("train_time_safe_rl.py"), 24)
        self.assertEqual(result.stdout.count("evaluate_all.py"), 24)
        self.assertEqual(result.stdout.count("--constraint-budget hf=0.008"), 24)
        self.assertEqual(result.stdout.count("--constraint-budget load=0.04"), 12)
        self.assertIn("[PLAN] 24 training runs", result.stdout)
        self.assertIn("at most 12 training", result.stdout)


if __name__ == "__main__":
    unittest.main()
