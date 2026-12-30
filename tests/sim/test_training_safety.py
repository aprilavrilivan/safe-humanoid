"""Linux GPU regression checks for scenario training and online reward paths."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from simulator_subprocess import run_simulator
from test_env_contract import simulator_available

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(simulator_available(), "requires installed Linux Isaac Lab GPU stack")
class TestTrainingSafetyPaths(unittest.TestCase):
    def test_action_projection_runtime(self):
        result = run_simulator([
            sys.executable, str(ROOT / "scripts" / "smoke_action_projection.py"),
            "--headless", "--mode", "position_target_rate_torque",
            "--num-envs", "2", "--steps", "16",
        ], cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[PASS] action projection", result.stdout, msg=result.stdout)

    def test_ppo_lagrangian_two_iteration_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "safe-run"
            result = run_simulator([
                sys.executable, str(ROOT / "scripts" / "train_time_safe_rl.py"),
                "--headless", "--scenario", "nominal", "--num-envs", "16",
                "--max-iterations", "2", "--run-dir", str(run_dir),
            ], cwd=ROOT, timeout=900)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[PASS] PPO-Lagrangian training artifacts", result.stdout)
            self.assertTrue((run_dir / "model_1.pt").is_file())
            self.assertTrue((run_dir / "metadata.json").is_file())

    def test_multi_constraint_ppo_lagrangian_two_iteration_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "load-hf-safe-run"
            result = run_simulator([
                sys.executable, str(ROOT / "scripts" / "train_time_safe_rl.py"),
                "--headless", "--scenario", "nominal", "--num-envs", "16",
                "--max-iterations", "2", "--run-dir", str(run_dir),
                "--safe-rl-config",
                str(ROOT / "configs" / "experiments" / "velocity_load_hf_safe_rl.yaml"),
            ], cwd=ROOT, timeout=900)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[PASS] PPO-Lagrangian training artifacts", result.stdout)
            self.assertTrue((run_dir / "model_1.pt").is_file())

    def test_transition_reward_two_iteration_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "transition-reward-run"
            result = run_simulator([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--headless", "--scenario", "nominal", "--reward-profile",
                "transition_time", "--num-envs", "16", "--max-iterations", "2",
                "--run-dir", str(run_dir),
            ], cwd=ROOT, timeout=900)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[PASS] Training artifacts", result.stdout)
            self.assertTrue((run_dir / "model_1.pt").is_file())
            self.assertTrue((run_dir / "transition_reward_config.json").is_file())
            self.assertTrue((run_dir / "time_domain_cost_config.json").is_file())
            metadata = json.loads((run_dir / "metadata.json").read_text())
            self.assertEqual(
                metadata["experiment_method"], "transition_time_reward_ppo"
            )
            self.assertEqual(
                metadata["time_cost_contract"]["name"], "transition_torque_load_v1"
            )
            self.assertEqual(metadata["time_reward_penalty_coefficient"], 0.1)

    def test_transition_time_cost_contract(self):
        result = run_simulator([
            sys.executable, str(ROOT / "scripts" / "smoke_time_cost.py"),
            "--headless", "--num-envs", "2", "--steps", "8",
        ], cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("[PASS] CMDP transition torque cost", result.stdout, msg=result.stdout)

    def test_training_scenarios_and_reward_profiles(self):
        cases = (
            ("abrupt", "clean", 400),
            ("push_recovery", "clean", 400),
            ("nominal", "time", 150),
            ("nominal", "frequency", 150),
            ("nominal", "transition_time", 16),
        )
        for scenario, profile, steps in cases:
            with self.subTest(scenario=scenario, profile=profile):
                result = run_simulator([
                    sys.executable, str(ROOT / "scripts" / "smoke_training.py"),
                    "--headless", "--scenario", scenario, "--reward-profile", profile,
                    "--num-envs", "2", "--steps", str(steps),
                ], cwd=ROOT)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(
                    f"[PASS] training scenario={scenario} reward={profile}",
                    result.stdout, msg=result.stdout + result.stderr,
                )


if __name__ == "__main__":
    unittest.main()
