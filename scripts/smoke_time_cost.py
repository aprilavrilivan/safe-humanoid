#!/usr/bin/env python3
"""Exercise load/HF transition-cost contracts on a Linux GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=16)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--profile", choices=("load", "hf", "load_hf"), default="load")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.steps <= 0:
    parser.error("--num-envs and --steps must be positive")
args.headless = True
simulation_app = AppLauncher(args).app

try:
    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.safety.frequency_costs import load_frequency_domain_cost_config
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID
    from safe_humanoid.tasks.manager_based.velocity.cost_runtime import (
        apply_safety_cost_contract,
    )

    config = load_time_domain_cost_config(
        ROOT / "configs" / "safety" / "time_domain_costs.yaml"
    )
    frequency_config = load_frequency_domain_cost_config(
        ROOT / "configs" / "safety" / "frequency_domain_costs.yaml"
    )
    constraint_cost_keys = {
        "load": ("torque_load",),
        "hf": ("torque_hf",),
        "load_hf": ("torque_load", "torque_hf"),
    }[args.profile]
    env_cfg = parse_env_cfg(CLEAN_TASK_ID, device=args.device, num_envs=args.num_envs)
    apply_safety_cost_contract(
        env_cfg,
        config,
        frequency_config if args.profile != "load" else None,
    )
    env_cfg.seed = args.seed
    env_cfg.terminations.base_contact = None
    env = gym.make(CLEAN_TASK_ID, cfg=env_cfg)
    wrapped = None
    try:
        wrapped = RslRlCMDPVecEnvWrapper(
            env,
            config,
            frequency_cost_config=(frequency_config if args.profile != "load" else None),
            constraint_cost_keys=constraint_cost_keys,
            check_transition_ids=True,
        )
        actions = torch.zeros(
            (args.num_envs, wrapped.num_actions), device=wrapped.device
        )
        previous_ids = torch.zeros(args.num_envs, dtype=torch.int64, device=env.unwrapped.device)
        for step in range(1, args.steps + 1):
            _, rewards, costs, dones, extras = wrapped.step(actions)
            components = extras["cmdp"]["cost_components"]
            components["transition_id"] = extras["cmdp"]["transition_id"]
            cost_values = (
                value for key, value in components.items() if key != "transition_id"
            )
            if not all(torch.isfinite(value).all() for value in cost_values):
                raise AssertionError("transition torque cost contains NaN or Inf")
            cost_values = (
                value for key, value in components.items() if key != "transition_id"
            )
            if any(torch.any(value < 0) for value in cost_values):
                raise AssertionError("transition torque cost contains a negative component")
            expected_costs = torch.stack(
                [components[name] for name in constraint_cost_keys], dim=1
            )
            if len(constraint_cost_keys) == 1:
                expected_costs = expected_costs[:, 0]
            if not torch.equal(costs, expected_costs):
                raise AssertionError("CMDP cost output does not match selected components")
            if rewards.shape != dones.shape or costs.shape[0] != rewards.shape[0]:
                raise AssertionError("CMDP reward, cost and done leading dimensions do not align")
            expected_ids = torch.full_like(previous_ids, step)
            if not torch.equal(components["transition_id"], expected_ids):
                raise AssertionError(
                    f"transition IDs {components['transition_id'].tolist()} "
                    f"do not match step {step}"
                )
            previous_ids = components["transition_id"].clone()
        bounds = env.unwrapped.safe_humanoid_time_cost_buffer.soft_torque_bounds
        if not torch.all(bounds > 0):
            raise AssertionError("resolved soft torque bounds are not positive")
        print(
            f"[PASS] CMDP transition torque cost: profile={args.profile} "
            f"envs={args.num_envs} steps={args.steps} "
            f"physics_samples_per_transition={config.physics_samples_per_transition}"
        )
    finally:
        (wrapped or env).close()
finally:
    simulation_app.close()
