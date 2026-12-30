"""Portable trace and clean-PPO budget-calibration tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.telemetry.time_cost_trace import (  # noqa: E402
    TimeCostSample,
    TimeCostTraceWriter,
    percentile,
    read_time_cost_trace,
    write_calibration_report,
)


class TestTimeCostCalibration(unittest.TestCase):
    def _evaluation(self, root: Path, scenario: str, seed: int, values: list[float]) -> Path:
        directory = root / f"{scenario}-seed{seed}"
        directory.mkdir()
        (directory / "metadata.json").write_text(json.dumps({
            "scenario": scenario,
            "train_seed": seed,
            "reward_profile": "clean",
            "ppo_lagrangian": False,
            "training_action_projection": "off",
            "evaluation_action_projection": "off",
            "time_cost_contract": {"name": "transition_torque_load_v1"},
            "time_cost_config_sha256": "same-contract",
        }), encoding="utf-8")
        writer = TimeCostTraceWriter(directory)
        for index, value in enumerate(values, start=1):
            writer.record(TimeCostSample(
                env_id=0,
                episode_id=0,
                transition_id=index,
                time_s=index / 50,
                torque_load=value,
                torque_violation_fraction=0.25,
                torque_violation_severity=0.1,
            ))
        writer.close()
        return directory

    def test_trace_round_trip_percentiles_and_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = self._evaluation(root, "nominal", 0, [1.0, 2.0])
            second = self._evaluation(root, "aggressive", 1, [3.0, 4.0])
            rows = read_time_cost_trace(first)
            self.assertEqual(len(rows), 2)
            self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
            output = root / "calibration.json"
            report = write_calibration_report(
                [first, second], output, mean_multipliers=(0.5, 1.0)
            )
            self.assertEqual(report["aggregate"]["time_cost_transitions"], 4)
            self.assertEqual(report["aggregate"]["mean_time_cost_torque_load"], 2.5)
            self.assertEqual(
                [item["average_cost_budget"] for item in report["budget_candidates"]],
                [1.25, 2.5],
            )
            self.assertTrue(output.is_file())

    def test_rejects_projected_or_safe_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self._evaluation(Path(folder), "nominal", 0, [1.0])
            metadata = json.loads((run / "metadata.json").read_text())
            metadata["evaluation_action_projection"] = "position"
            (run / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "projection disabled"):
                write_calibration_report([run], Path(folder) / "bad.json", mean_multipliers=(1.0,))

    def test_collection_plan_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "training"
            run.mkdir()
            checkpoint = run / "model_9.pt"
            checkpoint.write_bytes(b"placeholder")
            (run / "metadata.json").write_text(json.dumps({
                "scenario": "nominal",
                "seed": 0,
                "reward_profile": "clean",
                "safe_rl": None,
                "action_projection": {"mode": "off"},
            }))
            output = root / "collection"
            result = subprocess.run([
                sys.executable,
                str(ROOT / "scripts" / "collect_time_cost_calibration.py"),
                "plan",
                "--checkpoints", str(checkpoint),
                "--output-root", str(output),
            ], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertIn("--no-physics-trace", result.stdout)
            self.assertIn("32 envs × 5 episodes", result.stdout)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
