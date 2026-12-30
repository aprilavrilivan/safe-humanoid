"""Laptop contract tests for the five-output CMDP environment adapter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.adapters.cmdp import (  # noqa: E402
    CMDPContract,
    validate_cost_snapshot,
)
from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper  # noqa: E402
from safe_humanoid.safety.costs import load_time_domain_cost_config  # noqa: E402

CONFIG = ROOT / "configs" / "safety" / "time_domain_costs.yaml"


class _FakeCostBuffer:
    def __init__(self):
        self.transition_id = [0, 0]
        self.cfg = SimpleNamespace(
            physics_sample_rate_hz=200.0,
            policy_rate_hz=50.0,
            physics_samples_per_transition=4,
            soft_bound_fraction=0.8,
        )

    def advance(self):
        self.transition_id = [value + 1 for value in self.transition_id]

    def transition_components(self):
        return {
            "torque_load": [0.25, 0.5],
            "torque_violation_fraction": [0.0, 0.125],
            "torque_violation_severity": [0.0, 0.0625],
            "transition_id": list(self.transition_id),
        }


class _FakeUnwrapped:
    def __init__(self, buffer):
        self.safe_humanoid_time_cost_buffer = buffer
        self.reset_terminated = [False, True]
        self.reset_time_outs = [False, False]


class _FakeBaseWrapper:
    def __init__(self):
        self.num_envs = 2
        self.device = "cpu"
        self.max_episode_length = 100
        self.num_actions = 3
        self.buffer = _FakeCostBuffer()
        self.unwrapped = _FakeUnwrapped(self.buffer)
        self.env = self.unwrapped
        self.cfg = object()
        self.observation_space = "observations"
        self.action_space = "actions"
        self.episode_length_buf = [0, 0]

    def step(self, actions):
        self.buffer.advance()
        self.last_extras = {"log": {"x": 1}}
        return "next_obs", [1.0, 2.0], [0, 1], self.last_extras

    def reset(self):
        return "reset_obs", {}

    def get_observations(self):
        return "current_obs"

    def seed(self, seed=-1):
        return seed

    def close(self):
        return "closed"


class TestCMDPAdapter(unittest.TestCase):
    def setUp(self):
        self.config = load_time_domain_cost_config(CONFIG)

    def test_contract_metadata(self):
        contract = CMDPContract.from_time_domain_config(self.config)
        self.assertEqual(contract.primary_cost_key, "torque_load")
        self.assertEqual(contract.physics_samples_per_transition, 4)
        self.assertFalse(contract.hardware_limit_claim_available)

    def test_step_keeps_reward_and_cost_separate(self):
        base = _FakeBaseWrapper()
        env = RslRlCMDPVecEnvWrapper(
            None, self.config, base_wrapper=base, check_transition_ids=True
        )
        observations, rewards, costs, dones, extras = env.step("raw_actions")
        self.assertEqual(observations, "next_obs")
        self.assertEqual(rewards, [1.0, 2.0])
        self.assertEqual(costs, [0.25, 0.5])
        self.assertEqual(dones, [0, 1])
        self.assertEqual(extras["cmdp"]["terminated"], [False, True])
        self.assertEqual(extras["cmdp"]["time_outs"], [False, False])
        self.assertEqual(extras["cmdp"]["transition_id"], [1, 1])
        self.assertEqual(
            extras["cmdp"]["cost_components"]["torque_violation_fraction"],
            [0.0, 0.125],
        )
        self.assertNotIn("cmdp", base.last_extras)

    def test_missing_or_stale_cost_is_rejected(self):
        base = _FakeBaseWrapper()
        del base.unwrapped.safe_humanoid_time_cost_buffer
        with self.assertRaisesRegex(ValueError, "no transition time-cost buffer"):
            RslRlCMDPVecEnvWrapper(None, self.config, base_wrapper=base)

        base = _FakeBaseWrapper()
        env = RslRlCMDPVecEnvWrapper(
            None, self.config, base_wrapper=base, check_transition_ids=True
        )
        base.buffer.advance = lambda: None
        with self.assertRaisesRegex(RuntimeError, "advance exactly once"):
            env.step("raw_actions")

    def test_runtime_recorder_must_match_config(self):
        base = _FakeBaseWrapper()
        base.buffer.cfg.soft_bound_fraction = 0.5
        with self.assertRaisesRegex(ValueError, "does not match"):
            RslRlCMDPVecEnvWrapper(None, self.config, base_wrapper=base)

    def test_snapshot_names_and_shapes_are_strict(self):
        valid = {
            "torque_load": [0.1, 0.2],
            "torque_violation_fraction": [0.0, 0.0],
            "torque_violation_severity": [0.0, 0.0],
            "transition_id": [1, 1],
        }
        validate_cost_snapshot(valid, 2)
        valid["extra"] = [0.0, 0.0]
        with self.assertRaisesRegex(ValueError, "component contract"):
            validate_cost_snapshot(valid, 2)
        valid.pop("extra")
        valid["torque_load"] = [0.1]
        with self.assertRaisesRegex(ValueError, "num_envs"):
            validate_cost_snapshot(valid, 2)


if __name__ == "__main__":
    unittest.main()
