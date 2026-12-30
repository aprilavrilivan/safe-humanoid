"""GPU-free contracts for controlled Abrupt and matched Push diagnostics."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.evaluation_profiles import abrupt_profile, schedule_sha256  # noqa: E402
from safe_humanoid.scenarios import load_scenario  # noqa: E402
from safe_humanoid.telemetry.episode_writer import EvaluationWriter  # noqa: E402
from safe_humanoid.telemetry.physics_trace import PhysicsSample, PhysicsTraceWriter  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "frequency_followup_analysis_for_tests", ROOT / "scripts/analyze_frequency_followup.py"
)
assert spec is not None and spec.loader is not None
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)
runner_spec = importlib.util.spec_from_file_location(
    "frequency_followup_runner_for_tests", ROOT / "scripts/run_frequency_followup.py"
)
assert runner_spec is not None and runner_spec.loader is not None
runner = importlib.util.module_from_spec(runner_spec)
sys.modules[runner_spec.name] = runner
runner_spec.loader.exec_module(runner)


class TestFrequencyFollowup(unittest.TestCase):
    def test_default_matrix_plan_has_no_training_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(
                methods=runner.METHODS, seeds=(0, 1, 2), stages=("abrupt", "push"),
                profiles=("original", "id_full", "ood_no_reversal", "id_no_reversal"),
                time_root=root / "time", frequency_root=root / "frequency",
                output_root=root / "output", num_envs=2, episodes=3, eval_seed=42,
            )
            jobs = runner.build_jobs(args)
            self.assertEqual(len(jobs), 54)
            self.assertEqual(sum(job.scenario == "push_recovery" for job in jobs), 6)
            abrupt_cmd = runner.command(next(job for job in jobs if job.profile == "id_full"), args)
            push_cmd = runner.command(next(job for job in jobs if job.scenario == "push_recovery"), args)
            self.assertIn("--no-physics-trace", abrupt_cmd)
            self.assertIn("--joint-diagnostics", push_cmd)
            self.assertIn("--record-initial-states", push_cmd)
            self.assertNotIn("train.py", " ".join(abrupt_cmd + push_cmd))

    def test_abrupt_profiles_form_controlled_two_by_two(self):
        base = load_scenario("abrupt", ROOT / "configs/task/velocity")
        self.assertEqual(abrupt_profile(base, "original").evaluation, base.evaluation)
        self.assertEqual(base.command_at(4.5), (-0.5, 0.0, 0.0))
        self.assertEqual(abrupt_profile(base, "id_full").command_at(4.5), (0.0, 0.0, 0.0))
        self.assertEqual(abrupt_profile(base, "id_no_reversal").command_at(5.5), (0.0, 0.5, 1.0))
        self.assertEqual(abrupt_profile(base, "ood_no_reversal").command_at(5.0), (0.0, 0.5, 1.0))
        self.assertEqual(abrupt_profile(base, "id_large_full").command_at(4.0), (0.0, 0.0, 0.0))
        self.assertEqual(abrupt_profile(base, "id_large_full").command_at(4.5), (1.0, 0.0, 0.0))
        self.assertEqual(base.training, abrupt_profile(base, "id_full").training)
        self.assertNotEqual(schedule_sha256(base), schedule_sha256(abrupt_profile(base, "id_full")))
        with self.assertRaisesRegex(ValueError, "unknown Abrupt profile"):
            abrupt_profile(base, "unregistered")

    def test_abrupt_trace_summary_keeps_termination_time_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "abrupt/ppo_lagrangian_hf/seed1/id_full"
            writer = EvaluationWriter(output, {
                "experiment_method": "ppo_lagrangian_hf", "train_seed": 1,
                "evaluation_profile": "id_full", "seed": 42,
                "num_envs": 1, "episodes_per_env": 1,
            })
            writer.record({
                "env_id": 0, "episode_id": 0, "time_s": 5.82,
                "command_vx_m_s": 0.5, "command_vy_m_s": -0.5, "command_wz_rad_s": -1.0,
                "tracking_error_xy_m_s": 0.4, "tracking_error_yaw_rad_s": 0.2,
                "upright_alignment": 0.3, "joint_torque_rms_nm": 20.0,
                "joint_torque_peak_nm": 30.0, "joint_speed_peak_rad_s": 4.0,
                "absolute_mechanical_power_w": 70.0, "transition_reward": 0.1,
                "terminated": True, "truncated": False, "push_fired": False,
            })
            writer.close()
            runs, episodes = analysis.abrupt_rows(root)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["termination_rate"], 1)
            self.assertEqual(episodes[0]["termination_window"], "after_5.5")
            self.assertEqual(episodes[0]["termination_pre_step_time_s"], 5.82)

    def test_push_joint_pairs_use_simulation_caps_and_same_episode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for method, scale in (("clean_ppo", 1.0), ("ppo_lagrangian_hf", 2.0)):
                output = root / "push_recovery" / method / "seed0"
                output.mkdir(parents=True)
                (output / "metadata.json").write_text(json.dumps({
                    "experiment_method": method, "train_seed": 0, "seed": 42,
                    "num_envs": 1, "episodes_per_env": 1,
                }), encoding="utf-8")
                (output / "joint_effort_limits.json").write_text(json.dumps({
                    "schema_version": 1, "joint_names": ["hip", "knee"],
                    "effort_limits_nm_by_env": [[10.0, 20.0]],
                    "source": "isaaclab_articulation_joint_effort_limits",
                    "kind": "simulation_asset_cap_not_hardware_rating",
                }), encoding="utf-8")
                (output / "initial_states.jsonl").write_text(json.dumps({
                    "env_id": 0, "episode_id": 0, "time_s": 0.0,
                    "root_state_w": [0.0, 0.0, 0.8],
                    "joint_pos_rad": [0.1, 0.2], "joint_vel_rad_s": [0.0, 0.0],
                    "command": [0.5, 0.0, 0.0],
                }) + "\n", encoding="utf-8")
                writer = PhysicsTraceWriter(
                    output, ["hip", "knee"], 0.005, "Isaac Lab v2.3.2 G1_MINIMAL_CFG"
                )
                for step in range(1, 1201):
                    torque = scale * math.sin(2 * math.pi * 40 * step / 200)
                    writer.record(PhysicsSample(
                        0, 0, step, step * 0.005, (torque, 0.5 * torque), (1.0, 2.0)
                    ))
                writer.close()
            rows = analysis.push_rows(root)
            initial, valid = analysis.initial_state_rows(root)
            self.assertEqual(len(initial), 2)
            self.assertEqual(valid, {(0, 42, 0, 0)})
            paired = analysis.matched_push_rows(rows, valid)
            hip_pre = next(row for row in paired if row["joint"] == "hip" and row["phase"] == "pre")
            self.assertGreater(hip_pre["delta_hf_minus_clean_torque_rms_nm"], 0)
            self.assertGreater(hip_pre["delta_hf_minus_clean_torque_hf_25_100_nm2"], 0)
            self.assertEqual(hip_pre["eval_seed"], 42)
            self.assertEqual(analysis.percentile([0, 10], 0.95), 9.5)
            self.assertEqual(analysis.matched_push_rows(rows, set()), [])


if __name__ == "__main__":
    unittest.main()
