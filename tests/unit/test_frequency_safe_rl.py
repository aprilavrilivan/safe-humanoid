"""Laptop tests for the causal HF cost and multi-constraint contract."""

from __future__ import annotations

import math
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper  # noqa: E402
from safe_humanoid.algorithms.lagrangian import (  # noqa: E402
    MultiLagrangeController,
    load_ppo_lagrangian_config,
)
from safe_humanoid.safety.costs import load_time_domain_cost_config  # noqa: E402
from safe_humanoid.safety.frequency_costs import (  # noqa: E402
    highpass_reference,
    load_frequency_domain_cost_config,
)
from safe_humanoid.telemetry.frequency_cost_trace import (  # noqa: E402
    FrequencyCostSample,
    FrequencyCostTraceWriter,
    write_frequency_calibration_report,
)


class _FrequencyBuffer:
    def __init__(self):
        self.ids = [0, 0]
        self.cfg = SimpleNamespace(
            physics_sample_rate_hz=200.0,
            policy_rate_hz=50.0,
            physics_samples_per_transition=4,
            soft_bound_fraction=0.8,
            high_frequency_enabled=True,
            high_pass_filter_order=2,
            high_pass_cutoff_hz=25.0,
        )

    def transition_components(self):
        return {
            "torque_load": [0.2, 0.3],
            "torque_violation_fraction": [0.0, 0.0],
            "torque_violation_severity": [0.0, 0.0],
            "torque_hf": [0.01, 0.02],
            "transition_id": list(self.ids),
        }

    def advance(self):
        self.ids = [value + 1 for value in self.ids]

    def cost_context(self):
        return None


class _Base:
    def __init__(self):
        self.num_envs = 2
        self.device = "cpu"
        self.max_episode_length = 100
        self.num_actions = 3
        self.buffer = _FrequencyBuffer()
        self.unwrapped = SimpleNamespace(
            safe_humanoid_time_cost_buffer=self.buffer,
            reset_terminated=[False, False],
            reset_time_outs=[False, False],
        )
        self.env = self.unwrapped
        self.cfg = object()
        self.observation_space = "obs"
        self.action_space = "actions"
        self.episode_length_buf = [0, 0]

    def step(self, actions):
        self.buffer.advance()
        return "obs", [1.0, 1.0], [False, False], {}

    def reset(self):
        return "obs", {}

    def get_observations(self):
        return "obs"


class TestFrequencySafeRL(unittest.TestCase):
    def test_filter_contract_is_causal_and_rejects_dc(self):
        config = load_frequency_domain_cost_config(
            ROOT / "configs" / "safety" / "frequency_domain_costs.yaml"
        )
        constant = highpass_reference([1.0] * 128, config.coefficients)
        self.assertEqual(constant, [0.0] * 128)
        alternating = highpass_reference([1.0, -1.0] * 64, config.coefficients)
        self.assertGreater(sum(value * value for value in alternating[16:]) / 112, 0.5)
        slow = highpass_reference(
            [math.sin(2 * math.pi * 2 * index / 200) for index in range(200)],
            config.coefficients,
        )
        self.assertLess(sum(value * value for value in slow[32:]) / 168, 0.001)

    def test_manipulation_hf_contract_matches_direct_environment_rates(self):
        frequency = load_frequency_domain_cost_config(
            ROOT / "configs" / "safety" / "manipulation_frequency_domain_costs.yaml"
        )
        safe = load_ppo_lagrangian_config(
            ROOT / "configs" / "experiments" / "manipulation_hf_safe_rl.yaml"
        )
        self.assertEqual(frequency.physics_sample_rate_hz, 120.0)
        self.assertEqual(frequency.policy_rate_hz, 15.0)
        self.assertEqual(frequency.physics_samples_per_transition, 8)
        self.assertEqual(safe.cost_keys, ("torque_hf",))
        self.assertTrue(safe.normalize_costs_by_budget)
        controller = MultiLagrangeController(safe)
        metrics = controller.update([0.02])
        self.assertAlmostEqual(metrics["hf/raw_constraint_gap"], 0.01)
        self.assertAlmostEqual(metrics["hf/constraint_gap"], 1.0)
        self.assertAlmostEqual(controller.values[0], 0.07)

    def test_two_constraints_have_independent_dual_updates(self):
        config = load_ppo_lagrangian_config(
            ROOT / "configs" / "experiments" / "velocity_load_hf_safe_rl.yaml"
        )
        self.assertEqual(config.cost_keys, ("torque_load", "torque_hf"))
        controller = MultiLagrangeController(config)
        metrics = controller.update([0.15, 0.0])
        self.assertAlmostEqual(controller.values[0], 0.005)
        self.assertEqual(controller.values[1], 0.0)
        self.assertAlmostEqual(metrics["load/constraint_gap"], 0.10)
        self.assertAlmostEqual(metrics["hf/constraint_gap"], -0.01)
        state = controller.state_dict()
        restored = MultiLagrangeController(config)
        restored.load_state_dict(state)
        self.assertEqual(restored.values, controller.values)

    def test_cmdp_adapter_returns_constraint_matrix_in_config_order(self):
        time_config = load_time_domain_cost_config(
            ROOT / "configs" / "safety" / "time_domain_costs.yaml"
        )
        frequency_config = load_frequency_domain_cost_config(
            ROOT / "configs" / "safety" / "frequency_domain_costs.yaml"
        )
        wrapper = RslRlCMDPVecEnvWrapper(
            None,
            time_config,
            frequency_cost_config=frequency_config,
            constraint_cost_keys=("torque_load", "torque_hf"),
            base_wrapper=_Base(),
            check_transition_ids=True,
        )
        _, _, costs, _, extras = wrapper.step("actions")
        self.assertEqual(costs, [[0.2, 0.01], [0.3, 0.02]])
        self.assertEqual(
            extras["cmdp"]["contract"]["constraint_cost_keys"],
            ["torque_load", "torque_hf"],
        )

    def test_frequency_trace_produces_balanced_budget_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "nominal"
            run.mkdir()
            (run / "metadata.json").write_text(json.dumps({
                "reward_profile": "clean",
                "ppo_lagrangian": False,
                "training_action_projection": "off",
                "evaluation_action_projection": "off",
                "frequency_cost_config_sha256": "abc",
                "scenario": "nominal",
                "train_seed": 0,
            }), encoding="utf-8")
            writer = FrequencyCostTraceWriter(run)
            writer.record(FrequencyCostSample(0, 0, 1, 0.0, 0.01))
            writer.record(FrequencyCostSample(0, 0, 2, 0.02, 0.03))
            summary = writer.close()
            self.assertAlmostEqual(summary["mean_frequency_cost_torque_hf"], 0.02)
            report = write_frequency_calibration_report(
                [run], Path(folder) / "report.json", mean_multipliers=(0.5, 1.0)
            )
            self.assertAlmostEqual(
                report["budget_candidates"][0]["average_cost_budget"], 0.01
            )


if __name__ == "__main__":
    unittest.main()
