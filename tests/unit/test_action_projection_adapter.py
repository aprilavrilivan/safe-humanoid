"""Laptop contract tests for the four/five-output projection wrapper."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "safe_humanoid"))

from safe_humanoid.adapters.rsl_rl_action_projection import (  # noqa: E402
    ACTION_PROJECTION_EXTRAS_KEY,
    RslRlActionProjectionVecEnvWrapper,
)
from safe_humanoid.safety.action_projection import (  # noqa: E402
    load_action_projection_config,
)

CONFIG = load_action_projection_config(
    ROOT / "configs" / "safety" / "action_projection.yaml"
)


class FakeBase:
    def __init__(self, *, five_outputs: bool = False, extras=None):
        self.num_envs = 2
        self.device = "cuda:0"
        self.max_episode_length = 100
        self.num_actions = 2
        self.env = "env"
        self.unwrapped = "raw-env"
        self.cfg = "cfg"
        self.observation_space = "observations"
        self.action_space = "actions"
        self.episode_length_buf = [0, 0]
        self.five_outputs = five_outputs
        self.extras = {} if extras is None else extras
        self.received_actions = None
        self.closed = False
        self.clip_actions = None

    def step(self, actions):
        self.received_actions = actions
        common = ("obs", "rewards")
        if self.five_outputs:
            return (*common, "costs", "dones", self.extras)
        return (*common, "dones", self.extras)

    def reset(self):
        return "reset-obs", {}

    def get_observations(self):
        return "current-obs"

    def seed(self, seed=-1):
        return seed

    def close(self):
        self.closed = True


class FakeRuntime:
    def __init__(self):
        self.reset_count = 0
        self.dones = None

    def project(self, actions):
        return SimpleNamespace(
            projected_action=f"projected:{actions}",
            diagnostics={"projection_fraction": [0.5, 1.0]},
            relaxation_masks={"predicted_torque_bound": [[False], [True]]},
        )

    def after_step(self, dones):
        self.dones = dones

    def reset(self):
        self.reset_count += 1

    def metadata(self):
        return {"name": "fake", "mode": "position"}


class TestActionProjectionAdapter(unittest.TestCase):
    def make_wrapper(self, base):
        runtime = FakeRuntime()
        wrapper = RslRlActionProjectionVecEnvWrapper(
            base, CONFIG, "position", runtime=runtime
        )
        return wrapper, runtime

    def test_four_output_step_projects_and_logs(self):
        base = FakeBase(extras={"log": {"existing": 3.0}})
        wrapper, runtime = self.make_wrapper(base)
        output = wrapper.step("raw")
        self.assertEqual(base.received_actions, "projected:raw")
        self.assertEqual(output[:3], ("obs", "rewards", "dones"))
        extras = output[3]
        self.assertEqual(extras["log"]["existing"], 3.0)
        self.assertEqual(
            extras["log"]["ActionProjection/projection_fraction"], [0.5, 1.0]
        )
        self.assertEqual(
            extras[ACTION_PROJECTION_EXTRAS_KEY]["contract"]["mode"], "position"
        )
        self.assertEqual(runtime.dones, "dones")

    def test_five_output_contract_and_episode_log_are_preserved(self):
        base = FakeBase(five_outputs=True, extras={"episode": {"return": 2.0}})
        wrapper, _ = self.make_wrapper(base)
        output = wrapper.step("raw")
        self.assertEqual(output[:4], ("obs", "rewards", "costs", "dones"))
        self.assertEqual(output[4]["episode"]["return"], 2.0)
        self.assertIn("ActionProjection/projection_fraction", output[4]["episode"])

    def test_reset_delegation_properties_and_reserved_keys(self):
        base = FakeBase()
        wrapper, runtime = self.make_wrapper(base)
        self.assertEqual(wrapper.reset(), ("reset-obs", {}))
        self.assertEqual(runtime.reset_count, 1)
        self.assertEqual(wrapper.get_observations(), "current-obs")
        self.assertEqual(wrapper.seed(7), 7)
        wrapper.episode_length_buf = [4, 5]
        self.assertEqual(base.episode_length_buf, [4, 5])
        wrapper.close()
        self.assertTrue(base.closed)

        collision = FakeBase(extras={ACTION_PROJECTION_EXTRAS_KEY: {}})
        wrapper, _ = self.make_wrapper(collision)
        with self.assertRaisesRegex(RuntimeError, "reserved key"):
            wrapper.step("raw")

    def test_invalid_mode_and_log_shape_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            RslRlActionProjectionVecEnvWrapper(
                FakeBase(), CONFIG, "off", runtime=FakeRuntime()
            )
        wrapper, _ = self.make_wrapper(FakeBase(extras={"log": 1.0}))
        with self.assertRaisesRegex(TypeError, "must be a mapping"):
            wrapper.step("raw")

        clipped = FakeBase()
        clipped.clip_actions = 1.0
        with self.assertRaisesRegex(ValueError, "clip to be disabled"):
            self.make_wrapper(clipped)


if __name__ == "__main__":
    unittest.main()
