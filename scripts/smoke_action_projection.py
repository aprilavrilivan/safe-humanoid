#!/usr/bin/env python3
"""Smoke-test the live G1 action-projection wrapper on a Linux GPU host."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
MODES = ("position", "position_target_rate", "position_target_rate_torque")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=MODES, default="position_target_rate_torque")
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.steps <= 0:
    parser.error("--num-envs and --steps must be positive")
args.headless = True
launcher = AppLauncher(args)
simulation_app = launcher.app

try:
    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg

    from safe_humanoid.adapters.rsl_rl_action_projection import (
        ACTION_PROJECTION_EXTRAS_KEY,
        RslRlActionProjectionVecEnvWrapper,
    )
    from safe_humanoid.safety.action_projection import load_action_projection_config
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID

    config = load_action_projection_config(
        ROOT / "configs" / "safety" / "action_projection.yaml"
    )
    env_cfg = parse_env_cfg(CLEAN_TASK_ID, device=args.device, num_envs=args.num_envs)
    env = gym.make(CLEAN_TASK_ID, cfg=env_cfg)
    try:
        base = RslRlVecEnvWrapper(env, clip_actions=None)
        wrapped = RslRlActionProjectionVecEnvWrapper(base, config, args.mode)
        actions = torch.full(
            (wrapped.num_envs, wrapped.num_actions),
            2.0,
            dtype=torch.float,
            device=wrapped.device,
        )
        saw_projection = False
        for _ in range(args.steps):
            observations, rewards, dones, extras = wrapped.step(actions)
            projection = extras[ACTION_PROJECTION_EXTRAS_KEY]
            diagnostics = projection["diagnostics"]
            for name, values in diagnostics.items():
                if tuple(values.shape) != (wrapped.num_envs,):
                    raise AssertionError(
                        f"projection diagnostic {name!r} has shape {tuple(values.shape)}"
                    )
                if not torch.isfinite(values).all():
                    raise AssertionError(f"projection diagnostic {name!r} is non-finite")
            if torch.any(diagnostics["projection_fraction"] > 0):
                saw_projection = True
            if torch.any(diagnostics["projected_position_violation_fraction"] > 0):
                raise AssertionError("projected actions violate the highest-priority position bound")
            if not torch.isfinite(rewards).all():
                raise AssertionError("environment rewards became non-finite")
            if not all(torch.isfinite(value).all() for value in observations.values()):
                raise AssertionError("environment observations became non-finite")
        if not saw_projection:
            raise AssertionError("extreme smoke actions did not trigger projection")
        print(
            f"[PASS] action projection mode={args.mode} "
            f"envs={args.num_envs} steps={args.steps}"
        )
    finally:
        env.close()
finally:
    simulation_app.close()
