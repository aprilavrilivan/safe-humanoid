#!/usr/bin/env python3
"""Train the clean G1 velocity task with Isaac Lab's RSL-RL PPO integration."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import netrc
import os
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
PROJECTION_MODES = ("off", "position", "position_target_rate", "position_target_rate_torque")
REWARD_PROFILES = ("clean", "time", "frequency", "transition_time")


def wandb_login_available() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        credentials = netrc.netrc().authenticators("api.wandb.ai")
    except (FileNotFoundError, netrc.NetrcParseError, OSError):
        return False
    return credentials is not None and bool(credentials[2])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scenario", default="nominal", choices=(
    "nominal", "aggressive", "abrupt", "push_recovery"
))
parser.add_argument("--num-envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-iterations", type=int, default=None)
parser.add_argument(
    "--run-dir", type=Path, default=None,
    help="explicit new directory for reproducible experiment batches",
)
parser.add_argument(
    "--resume-checkpoint", type=Path, default=None,
    help="resume an interrupted run from model_<iteration>.pt in --run-dir",
)
parser.add_argument("--reward-profile", choices=REWARD_PROFILES, default="clean")
parser.add_argument(
    "--transition-reward-config", type=Path,
    default=ROOT / "configs" / "experiments" / "velocity_transition_time_reward.yaml",
    help="fixed coefficient for transition_time; copied into every aligned reward run",
)
parser.add_argument(
    "--time-cost-config", type=Path,
    default=ROOT / "configs" / "safety" / "time_domain_costs.yaml",
    help="versioned cost shared by transition_time PPO and PPO-Lagrangian",
)
parser.add_argument(
    "--action-projection",
    choices=PROJECTION_MODES,
    default="off",
    help="project joint-position actions before simulation; off preserves prior experiments",
)
parser.add_argument(
    "--action-projection-config", type=Path,
    default=ROOT / "configs" / "safety" / "action_projection.yaml",
    help="versioned projection contract; copied into every projected run",
)
parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
parser.add_argument("--wandb-entity", default="ivanxu-uc-berkeley")
parser.add_argument("--wandb-project", default="safe-humanoid")
parser.add_argument(
    "--wandb-offline", action="store_true", help="write a local W&B run for later sync"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or (args.max_iterations is not None and args.max_iterations <= 0):
    parser.error("--num-envs and --max-iterations must be positive")
if args.wandb_offline and args.logger != "wandb":
    parser.error("--wandb-offline requires --logger wandb")
if args.logger == "wandb" and importlib.util.find_spec("wandb") is None:
    parser.error("wandb is not installed; rerun scripts/setup/bootstrap_linux.sh")
if args.logger == "wandb" and not args.wandb_offline and not wandb_login_available():
    parser.error("online W&B logging requires WANDB_API_KEY or `wandb login`")
if args.resume_checkpoint is not None:
    args.resume_checkpoint = args.resume_checkpoint.expanduser().resolve()
    if not args.resume_checkpoint.is_file():
        parser.error(f"resume checkpoint does not exist: {args.resume_checkpoint}")
    if (
        args.run_dir is not None
        and args.run_dir.expanduser().resolve() != args.resume_checkpoint.parent
    ):
        parser.error("--run-dir must be the resume checkpoint's parent directory")
if args.logger == "wandb":
    # RSL-RL 3.1.2 reads WANDB_USERNAME as the W&B entity/team.
    os.environ["WANDB_USERNAME"] = args.wandb_entity
    os.environ["WANDB_MODE"] = "offline" if args.wandb_offline else "online"
args.headless = True
launcher = AppLauncher(args)
simulation_app = launcher.app

try:
    import gymnasium as gym
    from rsl_rl.runners import OnPolicyRunner

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab.utils.io import dump_yaml
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    from safe_humanoid.adapters.rsl_rl_action_projection import (
        RslRlActionProjectionVecEnvWrapper,
    )
    from safe_humanoid.experiments import (
        checkpoint_iteration,
        experiment_method,
        load_metadata,
        validate_resume_metadata,
    )
    from safe_humanoid.safety.action_projection import load_action_projection_config
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.scenarios import load_scenario
    from safe_humanoid.reward_profiles import (
        load_reward_profile,
        load_transition_reward_profile,
    )
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID
    from safe_humanoid.tasks.manager_based.velocity.reward_runtime import apply_reward_profile
    from safe_humanoid.tasks.manager_based.velocity.scenario_runtime import apply_scenario

    scenario = load_scenario(args.scenario, ROOT / "configs" / "task" / "velocity")
    transition_profile = args.reward_profile == "transition_time"
    profile = (
        load_transition_reward_profile(args.transition_reward_config)
        if transition_profile
        else load_reward_profile(
            args.reward_profile,
            ROOT / "configs" / "experiments" / "velocity_reward_ppo.yaml",
        )
    )
    time_cost_config = (
        load_time_domain_cost_config(args.time_cost_config)
        if transition_profile else None
    )
    agent_cfg = load_cfg_from_registry(CLEAN_TASK_ID, "rsl_rl_cfg_entry_point")
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent_cfg.logger = args.logger
    if args.logger == "wandb":
        agent_cfg.wandb_project = args.wandb_project
    if args.max_iterations is not None:
        agent_cfg.max_iterations = args.max_iterations

    run_dir = (
        args.resume_checkpoint.parent
        if args.resume_checkpoint is not None and args.run_dir is None
        else args.run_dir
        or ROOT / "logs" / "rsl_rl" / agent_cfg.experiment_name / (
            datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            + f"_{scenario.name}_{profile.name}_projection-{args.action_projection}_seed{args.seed}"
        )
    )
    run_dir = run_dir.expanduser().resolve()
    resuming = args.resume_checkpoint is not None
    if resuming:
        if not run_dir.is_dir():
            raise ValueError(f"resume run directory does not exist: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    projection_snapshot = run_dir / "action_projection_config.json"
    projection_source = (
        projection_snapshot
        if resuming and projection_snapshot.is_file()
        else args.action_projection_config.expanduser().resolve()
    )
    projection_config = load_action_projection_config(projection_source)
    if not resuming and args.action_projection != "off":
        projection_snapshot.write_bytes(projection_config.source.read_bytes())
        projection_config = load_action_projection_config(projection_snapshot)

    if transition_profile:
        transition_reward_snapshot = run_dir / "transition_reward_config.json"
        time_cost_snapshot = run_dir / "time_domain_cost_config.json"
        if resuming:
            if not transition_reward_snapshot.is_file() or not time_cost_snapshot.is_file():
                raise ValueError(
                    "transition_time resume requires saved reward and cost config snapshots"
                )
        else:
            transition_reward_snapshot.write_bytes(
                args.transition_reward_config.expanduser().resolve().read_bytes()
            )
            time_cost_snapshot.write_bytes(
                args.time_cost_config.expanduser().resolve().read_bytes()
            )
        profile = load_transition_reward_profile(transition_reward_snapshot)
        time_cost_config = load_time_domain_cost_config(time_cost_snapshot)

    env_cfg = parse_env_cfg(CLEAN_TASK_ID, device=args.device, num_envs=args.num_envs)
    apply_scenario(env_cfg, scenario, evaluation=False)
    apply_reward_profile(env_cfg, profile, time_cost_config)
    env_cfg.seed = args.seed
    env_cfg.log_dir = str(run_dir)
    if not resuming:
        dump_yaml(str(run_dir / "env.yaml"), env_cfg)
        dump_yaml(str(run_dir / "agent.yaml"), agent_cfg)
    method = experiment_method(
        profile.name,
        ppo_lagrangian=False,
        action_projection=args.action_projection,
    )
    transition_metadata = (
        {
            "time_cost_contract": time_cost_config.as_metadata(),
            "time_cost_config_sha256": hashlib.sha256(
                time_cost_config.source.read_bytes()
            ).hexdigest(),
            "time_reward_penalty_coefficient": -profile.weight,
        }
        if transition_profile else {}
    )
    metadata_contract = {
        "task": CLEAN_TASK_ID,
        "scenario": scenario.name,
        "scenario_sha256": hashlib.sha256(scenario.source.read_bytes()).hexdigest(),
        "reward_profile": profile.name,
        "reward_profile_sha256": hashlib.sha256(profile.source.read_bytes()).hexdigest(),
        "experiment_method": method,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": agent_cfg.max_iterations,
        "logger": args.logger,
        "wandb_entity": args.wandb_entity if args.logger == "wandb" else None,
        "wandb_project": args.wandb_project if args.logger == "wandb" else None,
        **transition_metadata,
    }
    if resuming:
        metadata = load_metadata(run_dir)
        validate_resume_metadata(metadata, metadata_contract)
        existing_projection = metadata.get("action_projection") or {}
        if existing_projection.get("mode", "off") != args.action_projection:
            raise ValueError("resume action-projection mode does not match training metadata")
        if args.action_projection != "off" and existing_projection.get(
            "contract"
        ) != projection_config.as_metadata():
            raise ValueError("resume action-projection contract has changed")
        metadata.setdefault("resume_events", []).append({
            "checkpoint": str(args.resume_checkpoint),
            "checkpoint_iteration": checkpoint_iteration(args.resume_checkpoint),
        })
    else:
        metadata = {
            **metadata_contract,
            "scenario_file": str(scenario.source),
            "transition_reward_config_file": (
                str(profile.source) if transition_profile else None
            ),
            "time_cost_config_file": (
                str(time_cost_config.source) if transition_profile else None
            ),
            "action_projection": {
                "mode": args.action_projection,
                "contract": (
                    projection_config.as_metadata()
                    if args.action_projection != "off"
                    else None
                ),
            },
            "action_projection_config_file": (
                str(projection_config.source) if args.action_projection != "off" else None
            ),
            "action_projection_config_sha256": (
                hashlib.sha256(projection_config.source.read_bytes()).hexdigest()
                if args.action_projection != "off"
                else None
            ),
            "isaac_lab_ref": "v2.3.2",
            "resume_events": [],
        }
    if args.logger == "wandb":
        import wandb

        if resuming:
            if not metadata.get("wandb_run_id"):
                raise ValueError("cannot resume W&B run without wandb_run_id in metadata")
        else:
            metadata["wandb_run_id"] = wandb.util.generate_id()
        os.environ["WANDB_RUN_ID"] = metadata["wandb_run_id"]
        os.environ["WANDB_RESUME"] = "must" if resuming else "never"
    metadata_path = run_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.logger == "wandb":
        os.environ["WANDB_DIR"] = str(run_dir)

    env = gym.make(CLEAN_TASK_ID, cfg=env_cfg)
    try:
        wrapped = RslRlVecEnvWrapper(
            env,
            clip_actions=(
                agent_cfg.clip_actions if args.action_projection == "off" else None
            ),
        )
        if args.action_projection != "off":
            wrapped = RslRlActionProjectionVecEnvWrapper(
                wrapped, projection_config, args.action_projection
            )
            metadata["action_projection"]["runtime_contract"] = wrapped.contract
            metadata_path.write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
        runner = OnPolicyRunner(
            wrapped, agent_cfg.to_dict(), log_dir=str(run_dir), device=agent_cfg.device
        )
        completed_iterations = 0
        if resuming:
            runner.load(str(args.resume_checkpoint))
            completed_iterations = int(runner.current_learning_iteration) + 1
            if completed_iterations >= agent_cfg.max_iterations:
                raise ValueError(
                    f"checkpoint already reached iteration {completed_iterations - 1}; "
                    f"target is {agent_cfg.max_iterations - 1}"
                )
            runner.current_learning_iteration = completed_iterations
        runner.learn(
            num_learning_iterations=agent_cfg.max_iterations - completed_iterations,
            init_at_random_ep_len=not resuming,
        )
        if args.logger == "wandb":
            import wandb

            if wandb.run is None:
                raise RuntimeError("RSL-RL did not initialize a W&B run")
            metadata["wandb_run_id"] = wandb.run.id
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            wandb.config.update(metadata, allow_val_change=True)
            wandb.run.tags = tuple(dict.fromkeys((
                *(wandb.run.tags or ()), "ppo", f"scenario:{scenario.name}",
                f"reward:{profile.name}", f"projection:{args.action_projection}",
            )))
            wandb.save(str(metadata_path), base_path=str(run_dir))
    finally:
        env.close()
        if args.logger == "wandb":
            import wandb

            if wandb.run is not None:
                wandb.finish()
    print(f"[PASS] Training artifacts: {run_dir}")
finally:
    simulation_app.close()
