#!/usr/bin/env python3
"""Train PPO-Lagrangian with one or more transition-local safety costs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import netrc
import os
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
PROJECTION_MODES = ("off", "position", "position_target_rate", "position_target_rate_torque")


def wandb_login_available() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        credentials = netrc.netrc().authenticators("api.wandb.ai")
    except (FileNotFoundError, netrc.NetrcParseError, OSError):
        return False
    return credentials is not None and bool(credentials[2])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--scenario",
    default="nominal",
    choices=("nominal", "aggressive", "abrupt", "push_recovery"),
)
parser.add_argument("--num-envs", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-iterations", type=int, default=None)
parser.add_argument(
    "--cost-budget", type=float, default=None,
    help="legacy override for a single constraint",
)
parser.add_argument(
    "--constraint-budget", action="append", default=[], metavar="NAME=VALUE",
    help="override a named constraint budget; may be repeated",
)
parser.add_argument(
    "--action-projection",
    choices=PROJECTION_MODES,
    default="off",
    help="project joint-position actions before simulation; off preserves PPO-Lagrangian alone",
)
parser.add_argument(
    "--run-dir",
    type=Path,
    default=None,
    help="explicit new directory for reproducible experiment batches",
)
parser.add_argument(
    "--resume-checkpoint", type=Path, default=None,
    help="resume an interrupted run from model_<iteration>.pt in --run-dir",
)
parser.add_argument("--warm-start-checkpoint", type=Path, default=None,
                    help="matched Clean PPO checkpoint for a new constrained run")
parser.add_argument(
    "--safe-rl-config", type=Path,
    default=ROOT / "configs" / "experiments" / "velocity_time_safe_rl.yaml",
)
parser.add_argument(
    "--time-cost-config", type=Path,
    default=ROOT / "configs" / "safety" / "time_domain_costs.yaml",
)
parser.add_argument(
    "--frequency-cost-config", type=Path,
    default=ROOT / "configs" / "safety" / "frequency_domain_costs.yaml",
)
parser.add_argument(
    "--action-projection-config", type=Path,
    default=ROOT / "configs" / "safety" / "action_projection.yaml",
)
parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
parser.add_argument("--wandb-entity", default="ivanxu-uc-berkeley")
parser.add_argument("--wandb-project", default="safe-humanoid")
parser.add_argument(
    "--wandb-offline", action="store_true", help="write a local W&B run for later sync"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if (
    args.num_envs <= 0
    or (args.max_iterations is not None and args.max_iterations <= 0)
    or (
        args.cost_budget is not None
        and (not math.isfinite(args.cost_budget) or args.cost_budget < 0)
    )
):
    parser.error("environment/iteration counts must be positive and cost budget nonnegative")
if args.wandb_offline and args.logger != "wandb":
    parser.error("--wandb-offline requires --logger wandb")
if args.cost_budget is not None and args.constraint_budget:
    parser.error("use either --cost-budget or named --constraint-budget overrides, not both")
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
if args.warm_start_checkpoint is not None:
    args.warm_start_checkpoint = args.warm_start_checkpoint.expanduser().resolve()
    if not args.warm_start_checkpoint.is_file() or args.resume_checkpoint is not None:
        parser.error("warm start needs an existing Clean checkpoint and cannot resume simultaneously")
if args.logger == "wandb":
    os.environ["WANDB_USERNAME"] = args.wandb_entity
    os.environ["WANDB_MODE"] = "offline" if args.wandb_offline else "online"
args.headless = True
launcher = AppLauncher(args)
simulation_app = launcher.app

try:
    import gymnasium as gym

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab.utils.io import dump_yaml
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    import torch

    from safe_humanoid.adapters.rsl_rl_action_projection import (
        RslRlActionProjectionVecEnvWrapper,
    )
    from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper
    from safe_humanoid.algorithms.lagrangian import load_ppo_lagrangian_config
    from safe_humanoid.algorithms.hybrid_runtime import HybridCMDPWrapper
    from safe_humanoid.experiments import (
        checkpoint_iteration,
        experiment_method,
        load_metadata,
        validate_resume_metadata,
    )
    from safe_humanoid.runners import SafeOnPolicyRunner
    from safe_humanoid.safety.action_projection import load_action_projection_config
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.safety.frequency_costs import load_frequency_domain_cost_config
    from safe_humanoid.scenarios import load_scenario
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID
    from safe_humanoid.tasks.manager_based.velocity.cost_runtime import (
        apply_safety_cost_contract,
    )
    from safe_humanoid.tasks.manager_based.velocity.scenario_runtime import apply_scenario

    scenario = load_scenario(args.scenario, ROOT / "configs" / "task" / "velocity")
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
            + f"_{scenario.name}_ppo-lagrangian_projection-{args.action_projection}_seed{args.seed}"
        )
    )
    run_dir = run_dir.expanduser().resolve()
    resuming = args.resume_checkpoint is not None
    if resuming:
        if not run_dir.is_dir():
            raise ValueError(f"resume run directory does not exist: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    budget_overrides: dict[str, float] = {}
    for raw_override in args.constraint_budget:
        name, separator, raw_value = raw_override.partition("=")
        if not separator or not name:
            raise ValueError("constraint budget must have NAME=VALUE syntax")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0 or name in budget_overrides:
            raise ValueError("constraint budgets must be unique nonnegative finite values")
        budget_overrides[name] = value

    safe_snapshot = run_dir / "safe_rl_config.json"
    cost_snapshot = run_dir / "time_domain_cost_config.json"
    frequency_cost_snapshot = run_dir / "frequency_domain_cost_config.json"
    projection_snapshot = run_dir / "action_projection_config.json"
    if resuming:
        safe_source = safe_snapshot if safe_snapshot.is_file() else args.safe_rl_config
        cost_source = cost_snapshot if cost_snapshot.is_file() else args.time_cost_config
        frequency_cost_source = (
            frequency_cost_snapshot
            if frequency_cost_snapshot.is_file()
            else args.frequency_cost_config
        )
        projection_source = (
            projection_snapshot
            if projection_snapshot.is_file()
            else args.action_projection_config
        )
    else:
        safe_payload = json.loads(
            args.safe_rl_config.expanduser().resolve().read_text(encoding="utf-8")
        )
        if args.cost_budget is not None:
            constraints = (
                [safe_payload["constraint"]]
                if safe_payload.get("schema_version") == 1
                else safe_payload.get("constraints")
            )
            if not isinstance(constraints, list) or len(constraints) != 1:
                raise ValueError("--cost-budget requires exactly one constraint")
            constraints[0]["average_cost_budget"] = args.cost_budget
        if budget_overrides:
            if safe_payload.get("schema_version") == 1:
                constraints = [{"name": "load", **safe_payload["constraint"]}]
            else:
                constraints = safe_payload.get("constraints")
            if not isinstance(constraints, list):
                raise ValueError("safe RL config has no constraint list")
            available = {item.get("name") for item in constraints}
            if set(budget_overrides) - available:
                raise ValueError("constraint-budget name is absent from the safe RL config")
            for item in constraints:
                name = item.get("name")
                if name not in budget_overrides:
                    continue
                if safe_payload.get("schema_version") == 1:
                    safe_payload["constraint"]["average_cost_budget"] = budget_overrides[name]
                else:
                    item["average_cost_budget"] = budget_overrides[name]
        safe_snapshot.write_text(json.dumps(safe_payload, indent=2) + "\n", encoding="utf-8")
        cost_snapshot.write_bytes(args.time_cost_config.expanduser().resolve().read_bytes())
        frequency_cost_snapshot.write_bytes(
            args.frequency_cost_config.expanduser().resolve().read_bytes()
        )
        if args.action_projection != "off":
            projection_snapshot.write_bytes(
                args.action_projection_config.expanduser().resolve().read_bytes()
            )
        safe_source = safe_snapshot
        cost_source = cost_snapshot
        frequency_cost_source = frequency_cost_snapshot
        projection_source = (
            projection_snapshot
            if args.action_projection != "off"
            else args.action_projection_config
        )
    safe_config = load_ppo_lagrangian_config(safe_source)
    cost_config = load_time_domain_cost_config(cost_source)
    uses_frequency_cost = any(
        key in {"torque_hf", "contact_torque_hf"}
        for key in safe_config.cost_keys
    )
    frequency_cost_config = (
        load_frequency_domain_cost_config(frequency_cost_source)
        if uses_frequency_cost
        else None
    )
    projection_config = load_action_projection_config(projection_source)
    if args.cost_budget is not None and safe_config.average_cost_budget != args.cost_budget:
        raise ValueError("resume cost budget does not match the saved effective config")
    effective_budgets = {
        constraint.name: constraint.average_cost_budget
        for constraint in safe_config.constraints
    }
    if any(effective_budgets.get(name) != value for name, value in budget_overrides.items()):
        raise ValueError("requested constraint budget does not match the saved effective config")

    env_cfg = parse_env_cfg(CLEAN_TASK_ID, device=args.device, num_envs=args.num_envs)
    apply_scenario(env_cfg, scenario, evaluation=False)
    apply_safety_cost_contract(env_cfg, cost_config, frequency_cost_config)
    env_cfg.seed = args.seed
    env_cfg.log_dir = str(run_dir)
    if not resuming:
        dump_yaml(str(run_dir / "env.yaml"), env_cfg)
        dump_yaml(str(run_dir / "agent.yaml"), agent_cfg)
    safe_profile = {
        ("torque_load",): "ppo_lagrangian",
        ("torque_hf",): "ppo_lagrangian_hf",
        ("torque_load", "torque_hf"): "ppo_lagrangian_load_hf",
        ("torque_peak_excess", "contact_torque_hf"): "ppo_lagrangian_peak_contact_hf_pid",
    }.get(safe_config.cost_keys)
    if safe_profile is None:
        raise ValueError(f"unsupported constraint order: {safe_config.cost_keys}")
    method = experiment_method(
        "clean",
        ppo_lagrangian=True,
        action_projection=args.action_projection,
        safe_profile=safe_profile,
    )
    metadata_contract = {
        "task": CLEAN_TASK_ID,
        "scenario": scenario.name,
        "scenario_sha256": hashlib.sha256(scenario.source.read_bytes()).hexdigest(),
        "reward_profile": "clean",
        "experiment_method": method,
        "safe_rl": safe_config.as_metadata(),
        "safe_rl_config_sha256": hashlib.sha256(safe_config.source.read_bytes()).hexdigest(),
        "cost_config_sha256": hashlib.sha256(cost_config.source.read_bytes()).hexdigest(),
        "frequency_cost_config_sha256": (
            hashlib.sha256(frequency_cost_config.source.read_bytes()).hexdigest()
            if frequency_cost_config is not None
            else None
        ),
        "seed": args.seed,
        "num_envs": args.num_envs,
        "max_iterations": agent_cfg.max_iterations,
        "logger": args.logger,
        "wandb_entity": args.wandb_entity if args.logger == "wandb" else None,
        "wandb_project": args.wandb_project if args.logger == "wandb" else None,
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
            "warm_start_checkpoint": str(args.warm_start_checkpoint) if args.warm_start_checkpoint else None,
            "scenario_file": str(scenario.source),
            "safe_rl_config_file": str(safe_config.source),
            "cost_config_file": str(cost_config.source),
            "frequency_cost_config_file": (
                str(frequency_cost_config.source)
                if frequency_cost_config is not None
                else None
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
            "rsl_rl_version": "3.1.2",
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
        if safe_config.schema_version == 3:
            if args.action_projection != "off":
                raise ValueError("hybrid PID comparison requires projection off")
            base = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            wrapped = HybridCMDPWrapper(
                base, env.unwrapped.safe_humanoid_time_cost_buffer,
                lambda: torch.zeros(args.num_envs, device=base.device),
                contact_weight=0.0,
            )
        else:
            wrapped = RslRlCMDPVecEnvWrapper(
                env,
                cost_config,
                frequency_cost_config=frequency_cost_config,
                constraint_cost_keys=safe_config.cost_keys,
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
        runner = SafeOnPolicyRunner(
            wrapped,
            agent_cfg.to_dict(),
            safe_config,
            log_dir=str(run_dir),
            device=agent_cfg.device,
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
        elif args.warm_start_checkpoint is not None:
            metadata["warm_start_optimizer"] = runner.warm_start_clean(str(args.warm_start_checkpoint))
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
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
            wandb.run.tags = tuple(
                dict.fromkeys(
                    (
                        *(wandb.run.tags or ()),
                        "ppo-lagrangian",
                        "constraint:" + "+".join(safe_config.constraint_names),
                        f"scenario:{scenario.name}",
                        "reward:clean",
                        f"projection:{args.action_projection}",
                    )
                )
            )
            wandb.save(str(metadata_path), base_path=str(run_dir))
    finally:
        env.close()
        if args.logger == "wandb":
            import wandb

            if wandb.run is not None:
                wandb.finish()
    print(f"[PASS] PPO-Lagrangian training artifacts: {run_dir}")
finally:
    simulation_app.close()
