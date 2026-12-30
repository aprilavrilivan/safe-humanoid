#!/usr/bin/env python3
"""Evaluate one manipulation PPO checkpoint under a shared metric contract."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import traceback
from dataclasses import replace
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
TASK_IDS = {
    "peg_insertion": "Isaac-Factory-PegInsert-Direct-v0",
    "gear_meshing": "Isaac-Factory-GearMesh-Direct-v0",
    "nut_threading": "Isaac-Factory-NutThread-Direct-v0",
    "open_drawer": "Isaac-Open-Drawer-Franka-v0",
    "stack_cube": "Isaac-Stack-Cube-Franka-v0",
}
MANAGER_TASKS = {"open_drawer", "stack_cube"}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-dir", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--episodes-per-env", type=int, default=2)
parser.add_argument("--eval-seed", type=int, default=10000)
parser.add_argument(
    "--stochastic-policy", action="store_true",
    help="sample Clean PPO actions for on-policy cost calibration",
)
parser.add_argument("--factory-asset-dir", type=Path)
parser.add_argument("--action-projection", action="store_true")
parser.add_argument(
    "--action-projection-config",
    type=Path,
    default=ROOT / "configs" / "safety" / "manipulation_action_projection.yaml",
)
parser.add_argument(
    "--frequency-cost-config",
    type=Path,
    default=ROOT / "configs" / "safety" / "manipulation_frequency_domain_costs.yaml",
)
parser.add_argument(
    "--load-safe-rl-config",
    type=Path,
    default=ROOT / "configs" / "experiments" / "manipulation_load_safe_rl.yaml",
)
parser.add_argument(
    "--safe-rl-config",
    type=Path,
    default=ROOT / "configs" / "experiments" / "manipulation_hf_safe_rl.yaml",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.episodes_per_env <= 0:
    parser.error("evaluation environment and episode counts must be positive")
args.headless = True
args.enable_cameras = False
cuda_bin = Path("/usr/local/cuda/bin")
if shutil.which("nvcc") is None and (cuda_bin / "nvcc").is_file():
    import os

    os.environ["PATH"] = f"{cuda_bin}:{os.environ.get('PATH', '')}"
launcher = AppLauncher(args)
simulation_app = launcher.app


def latest_checkpoint(run_dir: Path) -> Path:
    candidates = []
    for path in run_dir.glob("model_*.pt"):
        try:
            candidates.append((int(path.stem.split("_")[-1]), path))
        except ValueError:
            pass
    if not candidates:
        raise FileNotFoundError(f"no model checkpoint in {run_dir}")
    return max(candidates)[1]


def configure_agent(agent_cfg, metadata: dict) -> None:
    task = metadata["task"]
    manager = task in MANAGER_TASKS
    drawer = task == "open_drawer"
    stack = task == "stack_cube"
    hidden = [256, 128, 64] if manager else [512, 128, 64]
    steps = int(metadata["num_steps_per_env"])
    batch_size = int(metadata["num_envs"]) * steps
    target_minibatch = 4096 if manager else 512
    agent_cfg.seed = int(metadata["seed"])
    agent_cfg.device = args.device
    agent_cfg.num_steps_per_env = steps
    agent_cfg.max_iterations = int(metadata["max_iterations"])
    agent_cfg.logger = "tensorboard"
    agent_cfg.resume = False
    agent_cfg.policy.class_name = "ActorCritic"
    agent_cfg.policy.actor_hidden_dims = hidden
    agent_cfg.policy.critic_hidden_dims = hidden
    agent_cfg.policy.activation = "elu"
    agent_cfg.policy.actor_obs_normalization = not drawer
    agent_cfg.policy.critic_obs_normalization = not drawer
    agent_cfg.policy.init_noise_std = 1.0
    agent_cfg.algorithm.class_name = "PPO"
    agent_cfg.algorithm.learning_rate = 5.0e-4 if drawer else (3.0e-4 if stack else 1.0e-4)
    agent_cfg.algorithm.gamma = 0.99 if manager else 0.995
    agent_cfg.algorithm.lam = 0.95
    agent_cfg.algorithm.clip_param = 0.2
    agent_cfg.algorithm.entropy_coef = 1.0e-3 if manager else 0.0
    agent_cfg.algorithm.num_learning_epochs = 5 if manager else 4
    agent_cfg.algorithm.num_mini_batches = 4 if drawer else max(1, batch_size // target_minibatch)
    agent_cfg.algorithm.value_loss_coef = 1.0 if manager else 2.0
    agent_cfg.algorithm.use_clipped_value_loss = True
    agent_cfg.algorithm.max_grad_norm = 1.0
    agent_cfg.algorithm.schedule = "adaptive"
    agent_cfg.algorithm.desired_kl = 0.02 if manager else 0.008
    agent_cfg.algorithm.normalize_advantage_per_mini_batch = False
    agent_cfg.algorithm.rnd_cfg = None
    agent_cfg.algorithm.symmetry_cfg = None


try:
    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from rsl_rl.runners import OnPolicyRunner

    from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper
    from safe_humanoid.algorithms.lagrangian import load_ppo_lagrangian_config
    from safe_humanoid.algorithms.hybrid_runtime import HybridCMDPWrapper
    from safe_humanoid.manipulation.contact_stage import contact_stage_proxy
    from safe_humanoid.manipulation.hf_runtime import (
        DirectHFCMDPWrapper,
        DirectHFMonitorWrapper,
        DirectHFTorqueBuffer,
        ManagerHFMonitorWrapper,
        NormalizedActionProjectionWrapper,
    )
    from safe_humanoid.manipulation.manager_tasks import configure_manager_task
    from safe_humanoid.runners import SafeOnPolicyRunner
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.safety.frequency_costs import load_frequency_domain_cost_config
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID
    from safe_humanoid.tasks.manager_based.velocity.cost_runtime import apply_safety_cost_contract

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_smoke import configure_factory_asset_cache

    run_dir = args.run_dir.expanduser().resolve()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    task = metadata["task"]
    method = metadata["method"]
    supported_methods = {
        "clean", "td_reward", "fd_reward", "ppo_lagrangian_load", "ppo_lagrangian_hf",
        "ppo_lagrangian_peak_contact_hf_pid",
    }
    if task not in TASK_IDS or method not in supported_methods:
        raise ValueError("run metadata is not a supported formal manipulation run")
    if args.action_projection and method != "clean":
        raise ValueError("runtime action projection must evaluate a Clean-PPO checkpoint")
    checkpoint = (args.checkpoint or latest_checkpoint(run_dir)).expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    task_id = TASK_IDS[task]
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.seed = args.eval_seed
    manager_task = task in MANAGER_TASKS
    if task in {"peg_insertion", "gear_meshing", "nut_threading"}:
        configure_factory_asset_cache(env_cfg, task, args.factory_asset_dir)

    frequency_cfg = load_frequency_domain_cost_config(args.frequency_cost_config.resolve())
    time_cfg = None
    if manager_task:
        configure_manager_task(env_cfg, task, evaluation=True)
        physics_rate = 1.0 / float(env_cfg.sim.dt)
        samples = int(env_cfg.decimation)
        frequency_cfg = replace(
            frequency_cfg,
            physics_sample_rate_hz=physics_rate,
            policy_rate_hz=physics_rate / samples,
            physics_samples_per_transition=samples,
        )
        time_cfg = load_time_domain_cost_config(
            ROOT / "configs" / "safety" / "manipulation_time_domain_costs.yaml"
        )
        time_cfg = replace(
            time_cfg,
            physics_sample_rate_hz=physics_rate,
            policy_rate_hz=physics_rate / samples,
            physics_samples_per_transition=samples,
        )
        apply_safety_cost_contract(env_cfg, time_cfg, frequency_cfg)

    agent_source = task_id if task == "open_drawer" else CLEAN_TASK_ID
    agent_cfg = load_cfg_from_registry(agent_source, "rsl_rl_cfg_entry_point")
    configure_agent(agent_cfg, metadata)
    env = gym.make(task_id, cfg=env_cfg)
    raw = env.unwrapped
    base = RslRlVecEnvWrapper(env, clip_actions=1.0)
    safe_cfg = None
    if method in {"ppo_lagrangian_hf", "ppo_lagrangian_load"}:
        loaded = load_ppo_lagrangian_config(
            (args.safe_rl_config if method == "ppo_lagrangian_hf" else args.load_safe_rl_config).resolve()
        )
        budget = float(metadata["safe_rl"]["constraints"][0]["average_cost_budget"])
        safe_cfg = replace(
            loaded,
            constraints=(replace(loaded.constraints[0], average_cost_budget=budget),),
        )
    elif method == "ppo_lagrangian_peak_contact_hf_pid":
        safe_cfg = load_ppo_lagrangian_config(run_dir / "safe_rl_config.json")

    lagrangian = method in {"ppo_lagrangian_hf", "ppo_lagrangian_load", "ppo_lagrangian_peak_contact_hf_pid"}
    if manager_task and not lagrangian:
        wrapped = ManagerHFMonitorWrapper(base)
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        component_getter = lambda: raw.safe_humanoid_time_cost_buffer.transition_components()
        hf_getter = lambda: component_getter()["torque_hf"]
        load_getter = lambda: component_getter()["torque_load"]
        raw_torque_hf_getter = lambda: raw.safe_humanoid_time_cost_buffer.last_raw_torque_hf
        speed_hf_getter = lambda: raw.safe_humanoid_time_cost_buffer.last_speed_hf
    elif manager_task:
        if method == "ppo_lagrangian_peak_contact_hf_pid":
            wrapped = HybridCMDPWrapper(
                base, raw.safe_humanoid_time_cost_buffer,
                contact_stage_proxy(raw, task),
                contact_weight=float(metadata["contact_weight"]),
            )
        else:
            constraint_key = "torque_load" if method == "ppo_lagrangian_load" else "torque_hf"
            wrapped = RslRlCMDPVecEnvWrapper(
                None, time_cfg, frequency_cost_config=frequency_cfg,
                constraint_cost_keys=(constraint_key,), base_wrapper=base,
                check_transition_ids=True,
            )
        runner = SafeOnPolicyRunner(wrapped, agent_cfg.to_dict(), safe_cfg, log_dir=None, device=agent_cfg.device)
        component_getter = lambda: raw.safe_humanoid_time_cost_buffer.transition_components()
        hf_getter = lambda: component_getter()["torque_hf"]
        load_getter = lambda: component_getter()["torque_load"]
        raw_torque_hf_getter = lambda: raw.safe_humanoid_time_cost_buffer.last_raw_torque_hf
        speed_hf_getter = lambda: raw.safe_humanoid_time_cost_buffer.last_speed_hf
    else:
        direct_buffer = DirectHFTorqueBuffer(raw, frequency_cfg)
        if not lagrangian:
            wrapped = DirectHFMonitorWrapper(base, direct_buffer)
            runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            if method == "ppo_lagrangian_peak_contact_hf_pid":
                wrapped = HybridCMDPWrapper(
                    base, direct_buffer, contact_stage_proxy(raw, task),
                    contact_weight=float(metadata["contact_weight"]),
                )
            else:
                constraint_key = "torque_load" if method == "ppo_lagrangian_load" else "torque_hf"
                wrapped = DirectHFCMDPWrapper(
                    base, direct_buffer, constraint_cost_key=constraint_key
                )
            runner = SafeOnPolicyRunner(wrapped, agent_cfg.to_dict(), safe_cfg, log_dir=None, device=agent_cfg.device)
        hf_getter = lambda: direct_buffer.last_cost
        load_getter = lambda: direct_buffer.last_load_cost
        raw_torque_hf_getter = lambda: direct_buffer.last_raw_torque_hf
        speed_hf_getter = lambda: direct_buffer.last_speed_hf

    cost_buffer = raw.safe_humanoid_time_cost_buffer if manager_task else direct_buffer
    cost_buffer.peak_enabled = True
    cost_buffer.contact_stage_fn = contact_stage_proxy(raw, task)
    cost_buffer.contact_weight = float(metadata.get("contact_weight") or 2.0)

    projection_contract = None
    if args.action_projection:
        projection_payload = json.loads(args.action_projection_config.read_text(encoding="utf-8"))
        expected = {
            "schema_version", "name", "action_abs_bound",
            "max_action_delta_per_transition", "constraints",
            "hardware_limit_claim_available", "notes",
        }
        if set(projection_payload) != expected or projection_payload["schema_version"] != 1:
            raise ValueError("invalid manipulation action-projection config")
        wrapped = NormalizedActionProjectionWrapper(
            wrapped,
            action_abs_bound=float(projection_payload["action_abs_bound"]),
            max_action_delta=float(projection_payload["max_action_delta_per_transition"]),
        )
        projection_contract = projection_payload

    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.get_inference_policy(device=wrapped.device)
    observations = wrapped.get_observations()
    completed = torch.zeros(args.num_envs, dtype=torch.int64, device=wrapped.device)
    episode_return = torch.zeros(args.num_envs, device=wrapped.device)
    episode_peak = torch.zeros(args.num_envs, device=wrapped.device)
    episode_contact_hf = torch.zeros(args.num_envs, device=wrapped.device)
    episode_steps = torch.zeros(args.num_envs, device=wrapped.device)
    episode_rows = []
    hf_sum = load_sum = raw_torque_hf_sum = speed_hf_sum = 0.0
    peak_sum = contact_hf_sum = contact_stage_sum = 0.0
    torque_square_sum = power_sum = reward_sum = 0.0
    transition_samples = torque_elements = power_elements = 0
    successes = failures = timeouts = 0

    with torch.inference_mode():
        while simulation_app.is_running() and bool((completed < args.episodes_per_env).any()):
            active = completed < args.episodes_per_env
            actions = (
                runner.alg.policy.act(observations)
                if args.stochastic_policy else policy(observations)
            )
            result = wrapped.step(actions)
            if not lagrangian:
                observations, rewards, dones, extras = result
            else:
                observations, rewards, _, dones, extras = result
            cost = hf_getter()
            load_cost = load_getter()
            raw_torque_hf = raw_torque_hf_getter()
            speed_hf = speed_hf_getter()
            if manager_task:
                hybrid_components = cost_buffer.transition_components()
                peak = hybrid_components["torque_peak_excess"]
                contact_hf = hybrid_components["contact_torque_hf"]
                contact_stage = hybrid_components["contact_stage"]
            else:
                peak = cost_buffer.last_peak_excess
                contact_hf = cost_buffer.last_contact_hf
                contact_stage = cost_buffer.last_contact_stage
            robot = raw.scene["robot"] if manager_task else raw._robot
            torque = robot.data.applied_torque
            speed = robot.data.joint_vel
            mask = active[:, None]
            reward_sum += float(rewards[active].sum().item())
            hf_sum += float(cost[active].sum().item())
            load_sum += float(load_cost[active].sum().item())
            raw_torque_hf_sum += float(raw_torque_hf[active].sum().item())
            speed_hf_sum += float(speed_hf[active].sum().item())
            peak_sum += float(peak[active].sum().item())
            contact_hf_sum += float(contact_hf[active].sum().item())
            contact_stage_sum += float(contact_stage[active].sum().item())
            torque_square_sum += float(torque.square()[mask.expand_as(torque)].sum().item())
            power_sum += float((torque * speed).abs()[mask.expand_as(torque)].sum().item())
            transition_samples += int(active.sum().item())
            torque_elements += int(active.sum().item()) * torque.shape[1]
            power_elements += int(active.sum().item()) * torque.shape[1]
            episode_return[active] += rewards[active]
            episode_peak[active] += peak[active]
            episode_contact_hf[active] += contact_hf[active]
            episode_steps[active] += 1

            done_active = dones.bool() & active
            if bool(done_active.any()):
                if manager_task:
                    success_mask = raw.termination_manager.get_term("success").bool() & done_active
                    timeout_mask = raw.reset_time_outs.bool() & done_active
                    success_values = success_mask
                else:
                    timeout_mask = extras.get("time_outs", torch.zeros_like(dones)).bool() & done_active
                    success_values = raw.ep_succeeded.bool() & done_active
                failure_mask = done_active & ~success_values & ~timeout_mask
                successes += int(success_values.sum().item())
                failures += int(failure_mask.sum().item())
                timeouts += int((timeout_mask & ~success_values).sum().item())
                for env_id in done_active.nonzero(as_tuple=False).squeeze(-1).tolist():
                    episode_rows.append({
                        "env_id": env_id,
                        "episode_index": int(completed[env_id].item()),
                        "return": float(episode_return[env_id].item()),
                        "mean_peak_excess_cost": float((episode_peak[env_id] / episode_steps[env_id]).item()),
                        "mean_contact_hf_cost": float((episode_contact_hf[env_id] / episode_steps[env_id]).item()),
                        "success": int(success_values[env_id].item()),
                        "timeout": int(timeout_mask[env_id].item()),
                    })
                episode_return[done_active] = 0
                episode_peak[done_active] = 0
                episode_contact_hf[done_active] = 0
                episode_steps[done_active] = 0
                completed[done_active] += 1

    total_episodes = len(episode_rows)
    summary = {
        "schema_version": 1,
        "task": task,
        "method": "action_projection" if args.action_projection else method,
        "checkpoint_method": method,
        "train_seed": metadata["seed"],
        "eval_seed": args.eval_seed,
        "policy_action_mode": "stochastic" if args.stochastic_policy else "deterministic",
        "checkpoint": str(checkpoint),
        "num_envs": args.num_envs,
        "episodes_per_env": args.episodes_per_env,
        "episodes": total_episodes,
        "success_rate": successes / total_episodes if total_episodes else 0.0,
        "termination_rate": failures / total_episodes if total_episodes else 0.0,
        "timeout_rate": timeouts / total_episodes if total_episodes else 0.0,
        "mean_episode_return": (
            sum(row["return"] for row in episode_rows) / total_episodes if total_episodes else 0.0
        ),
        "mean_reward_per_transition": reward_sum / max(1, transition_samples),
        "mean_hf_cost": hf_sum / max(1, transition_samples),
        "mean_load_cost": load_sum / max(1, transition_samples),
        "mean_peak_excess_cost": peak_sum / max(1, transition_samples),
        "mean_contact_hf_cost": contact_hf_sum / max(1, transition_samples),
        "mean_contact_stage": contact_stage_sum / max(1, transition_samples),
        "successful_episodes": successes,
        "mean_success_peak_excess_cost": (
            sum(row["mean_peak_excess_cost"] for row in episode_rows if row["success"])
            / successes if successes else None
        ),
        "mean_success_contact_hf_cost": (
            sum(row["mean_contact_hf_cost"] for row in episode_rows if row["success"])
            / successes if successes else None
        ),
        "mean_torque_hf": raw_torque_hf_sum / max(1, transition_samples),
        "mean_speed_hf": speed_hf_sum / max(1, transition_samples),
        "torque_rms": math.sqrt(torque_square_sum / max(1, torque_elements)),
        "mean_absolute_power": power_sum / max(1, power_elements),
        "transitions": transition_samples,
        "frequency_cost": frequency_cfg.as_metadata(),
        "action_projection": projection_contract,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "env_id", "episode_index", "return", "success", "timeout",
            "mean_peak_excess_cost", "mean_contact_hf_cost",
        ))
        writer.writeheader()
        writer.writerows(episode_rows)
    print(json.dumps(summary, indent=2))
    wrapped.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
