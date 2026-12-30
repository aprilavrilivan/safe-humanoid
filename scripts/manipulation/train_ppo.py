#!/usr/bin/env python3
"""Train matched Clean PPO or PPO-Lagrangian HF on Isaac manipulation tasks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[2]
TASK_IDS = {
    "peg_insertion": "Isaac-Factory-PegInsert-Direct-v0",
    "gear_meshing": "Isaac-Factory-GearMesh-Direct-v0",
    "nut_threading": "Isaac-Factory-NutThread-Direct-v0",
    "open_drawer": "Isaac-Open-Drawer-Franka-v0",
    "stack_cube": "Isaac-Stack-Cube-Franka-v0",
    "automate_assembly": "Isaac-AutoMate-Assembly-Direct-v0",
}
MANAGER_TASKS = {"open_drawer", "stack_cube"}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", choices=tuple(TASK_IDS), required=True)
METHODS = (
    "clean",
    "td_reward",
    "fd_reward",
    "ppo_lagrangian_load",
    "ppo_lagrangian_hf",
    "ppo_lagrangian_peak_contact_hf_pid",
)
parser.add_argument("--method", choices=METHODS, required=True)
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-iterations", type=int, default=None)
parser.add_argument("--num-steps-per-env", type=int, default=None)
parser.add_argument("--run-dir", type=Path)
parser.add_argument("--hf-budget", type=float, default=0.01)
parser.add_argument("--load-budget", type=float, default=0.01)
parser.add_argument("--peak-budget", type=float, default=None)
parser.add_argument("--contact-hf-budget", type=float, default=None)
parser.add_argument("--contact-weight", type=float, default=2.0)
parser.add_argument("--warm-start-checkpoint", type=Path)
parser.add_argument("--reward-penalty-coefficient", type=float, default=0.1)
parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
parser.add_argument("--wandb-project", default="safe-humanoid")
parser.add_argument("--wandb-entity", default="ivanxu-uc-berkeley")
parser.add_argument(
    "--frequency-cost-config",
    type=Path,
    default=ROOT / "configs" / "safety" / "manipulation_frequency_domain_costs.yaml",
)
parser.add_argument(
    "--time-cost-config",
    type=Path,
    default=ROOT / "configs" / "safety" / "manipulation_time_domain_costs.yaml",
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
parser.add_argument(
    "--hybrid-safe-rl-config", type=Path,
    default=ROOT / "configs" / "experiments" / "manipulation_peak_contact_hf_pid.yaml",
)
parser.add_argument("--assembly-id", default="00015")
parser.add_argument("--assembly-metadata", type=Path)
parser.add_argument("--automate-data-dir", type=Path)
parser.add_argument("--factory-asset-dir", type=Path)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or (args.max_iterations is not None and args.max_iterations <= 0):
    parser.error("environment and iteration counts must be positive")
if args.num_steps_per_env is not None and args.num_steps_per_env <= 0:
    parser.error("num-steps-per-env must be positive")
if args.hf_budget < 0:
    parser.error("hf-budget must be nonnegative")
if args.load_budget < 0:
    parser.error("load-budget must be nonnegative")
if args.reward_penalty_coefficient <= 0:
    parser.error("reward-penalty-coefficient must be positive")
if args.contact_weight < 0 or (args.peak_budget is not None and args.peak_budget <= 0) or (args.contact_hf_budget is not None and args.contact_hf_budget <= 0):
    parser.error("hybrid contact weight must be nonnegative and budgets positive")
if args.method == "ppo_lagrangian_peak_contact_hf_pid" and (args.peak_budget is None or args.contact_hf_budget is None or args.warm_start_checkpoint is None):
    parser.error("hybrid training requires calibrated --peak-budget, --contact-hf-budget and --warm-start-checkpoint")
if args.task != "automate_assembly" and (
    args.assembly_id != "00015" or args.assembly_metadata or args.automate_data_dir
):
    parser.error("AutoMate options require --task automate_assembly")
if args.task == "automate_assembly" and args.factory_asset_dir:
    parser.error("factory-asset-dir is not an AutoMate option")
if args.task == "automate_assembly" and args.assembly_id != "00015" and not args.assembly_metadata:
    parser.error("non-default AutoMate IDs require verified assembly metadata")

args.headless = True
args.enable_cameras = False
# AutoMate uses Warp kernels and some server images omit CUDA's bin directory
# from PATH even though the toolkit is installed.
cuda_bin = Path("/usr/local/cuda/bin")
if shutil.which("nvcc") is None and (cuda_bin / "nvcc").is_file():
    os.environ["PATH"] = f"{cuda_bin}:{os.environ.get('PATH', '')}"
launcher = AppLauncher(args)
simulation_app = launcher.app


def configure_agent(agent_cfg, task: str, num_envs: int) -> None:
    """Build one feed-forward training contract shared by both methods."""

    automate = task == "automate_assembly"
    manager = task in MANAGER_TASKS
    drawer = task == "open_drawer"
    stack = task == "stack_cube"
    hidden = [256, 128, 64] if automate or manager else [512, 128, 64]
    default_steps = 32 if automate else (96 if manager else 128)
    target_minibatch = 4096 if automate or task == "stack_cube" else 512
    steps = args.num_steps_per_env or default_steps
    batch_size = num_envs * steps

    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent_cfg.num_steps_per_env = steps
    agent_cfg.max_iterations = args.max_iterations or (1500 if automate else (400 if manager else 200))
    agent_cfg.save_interval = max(1, min(100, agent_cfg.max_iterations // 5))
    agent_cfg.experiment_name = f"manipulation_{task}_{args.method}"
    agent_cfg.run_name = f"seed{args.seed}"
    agent_cfg.logger = args.logger
    agent_cfg.wandb_project = args.wandb_project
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
    agent_cfg.algorithm.gamma = 0.99 if automate or manager else 0.995
    agent_cfg.algorithm.lam = 0.95
    agent_cfg.algorithm.clip_param = 0.2
    agent_cfg.algorithm.entropy_coef = 1.0e-3 if manager else 0.0
    agent_cfg.algorithm.num_learning_epochs = 8 if automate else (5 if manager else 4)
    agent_cfg.algorithm.num_mini_batches = 4 if drawer else max(1, batch_size // target_minibatch)
    agent_cfg.algorithm.value_loss_coef = 1.0 if manager else 2.0
    agent_cfg.algorithm.use_clipped_value_loss = True
    agent_cfg.algorithm.max_grad_norm = 1.0
    agent_cfg.algorithm.schedule = "fixed" if automate else "adaptive"
    agent_cfg.algorithm.desired_kl = 0.02 if manager else (0.016 if automate else 0.008)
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

    from safe_humanoid.algorithms.lagrangian import load_ppo_lagrangian_config
    from safe_humanoid.algorithms.hybrid_runtime import HybridCMDPWrapper
    from safe_humanoid.manipulation.contact_stage import contact_stage_proxy
    from safe_humanoid.manipulation.hf_runtime import (
        DirectHFCMDPWrapper,
        DirectHFMonitorWrapper,
        DirectHFTorqueBuffer,
        ManagerHFMonitorWrapper,
        SafetyRewardPenaltyWrapper,
    )
    from safe_humanoid.manipulation.manager_tasks import configure_manager_task
    from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper
    from safe_humanoid.runners import SafeOnPolicyRunner
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.safety.frequency_costs import load_frequency_domain_cost_config
    from safe_humanoid.tasks.manager_based.velocity.cost_runtime import apply_safety_cost_contract
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from isaac_smoke import (  # noqa: E402
        configure_automate,
        configure_automate_data_cache,
        configure_factory_asset_cache,
    )

    torch.manual_seed(args.seed)
    task_id = TASK_IDS[args.task]
    env_cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.seed = args.seed
    if args.task == "automate_assembly":
        configure_automate(env_cfg, args.assembly_id, args.assembly_metadata)
        configure_automate_data_cache(env_cfg, args.assembly_id, args.automate_data_dir)
    else:
        if args.task in {"peg_insertion", "gear_meshing", "nut_threading"}:
            configure_factory_asset_cache(env_cfg, args.task, args.factory_asset_dir)

    frequency_cfg = load_frequency_domain_cost_config(args.frequency_cost_config.resolve())
    time_cfg = load_time_domain_cost_config(args.time_cost_config.resolve())
    manager_task = args.task in MANAGER_TASKS
    if manager_task:
        configure_manager_task(env_cfg, args.task)
        physics_rate = 1.0 / float(env_cfg.sim.dt)
        samples = int(env_cfg.decimation)
        policy_rate = physics_rate / samples
        frequency_cfg = replace(
            frequency_cfg,
            physics_sample_rate_hz=physics_rate,
            policy_rate_hz=policy_rate,
            physics_samples_per_transition=samples,
        )
        time_cfg = replace(
            time_cfg,
            physics_sample_rate_hz=physics_rate,
            policy_rate_hz=policy_rate,
            physics_samples_per_transition=samples,
        )
        apply_safety_cost_contract(env_cfg, time_cfg, frequency_cfg)

    agent_source = task_id if args.task == "open_drawer" else CLEAN_TASK_ID
    agent_cfg = load_cfg_from_registry(agent_source, "rsl_rl_cfg_entry_point")
    configure_agent(agent_cfg, args.task, args.num_envs)
    run_dir = (
        args.run_dir
        or ROOT
        / "logs"
        / "manipulation"
        / args.task
        / args.method
        / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_seed{args.seed}"
    ).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    safe_cfg = None
    if args.method in {"ppo_lagrangian_hf", "ppo_lagrangian_load"}:
        config_path = (
            args.safe_rl_config
            if args.method == "ppo_lagrangian_hf"
            else args.load_safe_rl_config
        )
        loaded = load_ppo_lagrangian_config(config_path.resolve())
        budget = args.hf_budget if args.method == "ppo_lagrangian_hf" else args.load_budget
        safe_cfg = replace(
            loaded,
            constraints=(replace(loaded.constraints[0], average_cost_budget=budget),),
        )
    elif args.method == "ppo_lagrangian_peak_contact_hf_pid":
        loaded = load_ppo_lagrangian_config(args.hybrid_safe_rl_config.resolve())
        safe_cfg = replace(loaded, constraints=(
            replace(loaded.constraints[0], average_cost_budget=args.peak_budget),
            replace(loaded.constraints[1], average_cost_budget=args.contact_hf_budget),
        ))

    metadata = {
        "schema_version": 1,
        "task": args.task,
        "task_id": task_id,
        "method": args.method,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "num_steps_per_env": agent_cfg.num_steps_per_env,
        "max_iterations": agent_cfg.max_iterations,
        "frequency_cost": frequency_cfg.as_metadata(),
        "time_cost": time_cfg.as_metadata() if time_cfg else None,
        "safe_rl": safe_cfg.as_metadata() if safe_cfg else None,
        "warm_start_checkpoint": str(args.warm_start_checkpoint.resolve()) if args.warm_start_checkpoint else None,
        "contact_weight": args.contact_weight if args.method == "ppo_lagrangian_peak_contact_hf_pid" else None,
        "reward_penalty": (
            {
                "cost_key": "torque_load" if args.method == "td_reward" else "torque_hf",
                "coefficient": args.reward_penalty_coefficient,
            }
            if args.method in {"td_reward", "fd_reward"}
            else None
        ),
        "policy_contract": "matched feed-forward RSL-RL ActorCritic for both methods",
        "task_contract_version": "manager_v2" if manager_task else "factory_v2",
        "status": "starting",
    }
    metadata_path = run_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.method == "ppo_lagrangian_peak_contact_hf_pid":
        effective = json.loads(args.hybrid_safe_rl_config.read_text(encoding="utf-8"))
        for item, budget in zip(effective["constraints"], (args.peak_budget, args.contact_hf_budget), strict=True):
            item["average_cost_budget"] = budget
        (run_dir / "safe_rl_config.json").write_text(
            json.dumps(effective, indent=2) + "\n", encoding="utf-8"
        )

    env = gym.make(task_id, cfg=env_cfg)
    raw = env.unwrapped
    base = RslRlVecEnvWrapper(env, clip_actions=1.0)
    if manager_task and args.method in {"clean", "td_reward", "fd_reward"}:
        monitor = ManagerHFMonitorWrapper(base)
        if args.method == "clean":
            wrapped = monitor
        else:
            cost_key = "torque_load" if args.method == "td_reward" else "torque_hf"
            wrapped = SafetyRewardPenaltyWrapper(
                monitor,
                lambda: raw.safe_humanoid_time_cost_buffer.transition_components()[cost_key],
                args.reward_penalty_coefficient,
                cost_key,
            )
        runner = OnPolicyRunner(
            wrapped,
            agent_cfg.to_dict(),
            log_dir=str(run_dir),
            device=agent_cfg.device,
        )
    elif manager_task and args.method == "ppo_lagrangian_peak_contact_hf_pid":
        wrapped = HybridCMDPWrapper(
            base, raw.safe_humanoid_time_cost_buffer,
            contact_stage_proxy(raw, args.task), contact_weight=args.contact_weight,
        )
        runner = SafeOnPolicyRunner(
            wrapped, agent_cfg.to_dict(), safe_cfg,
            log_dir=str(run_dir), device=agent_cfg.device,
        )
    elif manager_task:
        constraint_key = (
            "torque_load" if args.method == "ppo_lagrangian_load" else "torque_hf"
        )
        wrapped = RslRlCMDPVecEnvWrapper(
            None,
            time_cfg,
            frequency_cost_config=frequency_cfg,
            constraint_cost_keys=(constraint_key,),
            base_wrapper=base,
            check_transition_ids=True,
        )
        runner = SafeOnPolicyRunner(
            wrapped,
            agent_cfg.to_dict(),
            safe_cfg,
            log_dir=str(run_dir),
            device=agent_cfg.device,
        )
    else:
        hf_buffer = DirectHFTorqueBuffer(raw, frequency_cfg)
        if args.method in {"clean", "td_reward", "fd_reward"}:
            monitor = DirectHFMonitorWrapper(base, hf_buffer)
            if args.method == "clean":
                wrapped = monitor
            else:
                cost_key = "torque_load" if args.method == "td_reward" else "torque_hf"
                getter = (
                    (lambda: hf_buffer.last_load_cost)
                    if cost_key == "torque_load"
                    else (lambda: hf_buffer.last_cost)
                )
                wrapped = SafetyRewardPenaltyWrapper(
                    monitor,
                    getter,
                    args.reward_penalty_coefficient,
                    cost_key,
                )
            runner = OnPolicyRunner(
                wrapped,
                agent_cfg.to_dict(),
                log_dir=str(run_dir),
                device=agent_cfg.device,
            )
        else:
            if args.method == "ppo_lagrangian_peak_contact_hf_pid":
                wrapped = HybridCMDPWrapper(
                    base, hf_buffer, contact_stage_proxy(raw, args.task),
                    contact_weight=args.contact_weight,
                )
            else:
                constraint_key = (
                    "torque_load" if args.method == "ppo_lagrangian_load" else "torque_hf"
                )
                wrapped = DirectHFCMDPWrapper(
                    base, hf_buffer, constraint_cost_key=constraint_key
                )
            runner = SafeOnPolicyRunner(
                wrapped,
                agent_cfg.to_dict(),
                safe_cfg,
                log_dir=str(run_dir),
                device=agent_cfg.device,
            )

    if args.warm_start_checkpoint is not None:
        metadata["warm_start_optimizer"] = runner.warm_start_clean(
            str(args.warm_start_checkpoint.resolve())
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    started = time.perf_counter()
    failure = None
    try:
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations,
            # Upstream Factory/AutoMate reset code explicitly assumes that all
            # vectorized environments reset together. Random episode offsets
            # create unsupported partial reset batches.
            init_at_random_ep_len=False,
        )
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        raise
    finally:
        elapsed = time.perf_counter() - started
        completed_iterations = int(getattr(runner, "current_learning_iteration", 0))
        if failure is None:
            completed_iterations = agent_cfg.max_iterations
        transitions = completed_iterations * agent_cfg.num_steps_per_env * args.num_envs
        hf_summary = (
            wrapped.hf_summary()
            if hasattr(wrapped, "hf_summary")
            else {
                "hf_cost_samples": transitions,
                "mean_hf_cost": float(
                    raw.safe_humanoid_time_cost_buffer.transition_components()[
                        "torque_hf"
                    ].mean().item()
                ),
            }
        )
        metadata.update(
            {
                "status": "completed" if failure is None else "failed",
                "error": failure,
                "elapsed_seconds": elapsed,
                "completed_iterations": completed_iterations,
                "transitions": transitions,
                "transitions_per_second": transitions / max(elapsed, 1.0e-9),
                **hf_summary,
            }
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        wrapped.close()
    print(json.dumps(metadata, indent=2))
except BaseException:
    # SimulationApp.close() may terminate with status zero, so print the real
    # Python failure before cleanup for remote smoke-test diagnosis.
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
