"""Portable validation of unified safe-matrix result loading."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from safe_humanoid.safety.matrix_results import load_safe_matrix_results


class TestSafeMatrixResults(unittest.TestCase):
    def _write_run(self, root: Path, job: str, scenario: str, method: str, seed: int) -> None:
        run = root / job / scenario
        run.mkdir(parents=True)
        (run / "metadata.json").write_text(json.dumps({
            "scenario": scenario,
            "train_scenario": scenario,
            "experiment_method": method,
            "train_seed": seed,
        }))
        (run / "summary.json").write_text(json.dumps({
            "terminations": 1,
            "timeouts": 3,
            "mean_tracking_error_xy_m_s": 0.1,
            "mean_tracking_error_yaw_rad_s": 0.2,
            "mean_joint_torque_rms_nm": 10.0,
            "mean_time_cost_torque_load": 0.03,
        }))
        (run / "safety_summary.json").write_text(json.dumps({
            "temporal_aggregate": {
                "mean_estimated_absolute_mechanical_power_w": 100.0,
            },
            "frequency_aggregate": {
                "mean_estimated_torque_high_25_100_power_nm2": 5.0,
                "mean_joint_speed_high_25_100_power_rad2_s2": 0.5,
            },
        }))

    def test_loads_matched_task_and_fixed_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_run(root, "job", "nominal", "clean_ppo", 0)
            rows = load_safe_matrix_results(
                root,
                scenarios=("nominal",),
                methods=("clean_ppo",),
                expected_seeds=1,
            )
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["termination_rate"], 0.25)
            self.assertEqual(rows[0]["mean_time_cost_torque_load"], 0.03)

    def test_rejects_missing_seed_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_run(root, "job", "nominal", "clean_ppo", 0)
            with self.assertRaisesRegex(ValueError, "expected 2 seeds"):
                load_safe_matrix_results(
                    root,
                    scenarios=("nominal",),
                    methods=("clean_ppo",),
                    expected_seeds=2,
                )

    def test_ignores_preserved_incomplete_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self._write_run(root, "job", "nominal", "clean_ppo", 0)
            self._write_run(root, "job", "nominal.incomplete-1", "clean_ppo", 0)
            rows = load_safe_matrix_results(
                root,
                scenarios=("nominal",),
                methods=("clean_ppo",),
                expected_seeds=1,
            )
            self.assertEqual(len(rows), 1)


if __name__ == "__main__":
    unittest.main()
