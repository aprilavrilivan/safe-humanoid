#!/usr/bin/env python3
"""Replay one RSL-RL checkpoint on a scripted G1 velocity scenario."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
PROJECTION_MODES = ("off", "position", "position_target_rate", "position_target_rate_torque")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--scenario", choices=("nominal", "aggressive", "abrupt", "push_recovery"), required=True
)
parser.add_argument("--num-envs", type=int, default=2)
parser.add_argument("--episodes", type=int, default=3, help="completed episodes per environment")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-dir", type=Path, default=None)
parser.add_argument("--no-physics-trace", action="store_true", help="omit 200 Hz safety trace")
parser.add_argument(
    "--stochastic-policy", action="store_true",
    help="sample Clean PPO actions for on-policy cost calibration",
)
parser.add_argument(
    "--abrupt-profile",
    choices=("original", "id_full", "ood_no_reversal", "id_no_reversal", "id_large_full"),
    default=None,
    help="controlled held-out command intervention; valid only for --scenario abrupt",
)
parser.add_argument(
    "--joint-diagnostics", action="store_true",
    help="save per-joint simulation effort caps alongside the 200 Hz physics trace",
)
parser.add_argument(
    "--record-initial-states", action="store_true",
    help="save each episode's initial root/joint state for matched-run checks",
)
parser.add_argument(
    "--video", action="store_true",
    help="record one bounded RGB video in the evaluation directory",
)
parser.add_argument(
    "--video-length", type=int, default=500,
    help="maximum recorded policy steps (500 is about 10 seconds at 50 Hz)",
)
parser.add_argument(
    "--action-projection",
    choices=("training", *PROJECTION_MODES),
    default="training",
    help="default reuses the training mode; explicit values enable evaluation ablations",
)
parser.add_argument(
    "--wandb", action="store_true",
    help="append evaluation scalars to the training W&B run",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs <= 0 or args.episodes <= 0 or args.video_length <= 0:
    parser.error("--num-envs, --episodes and --video-length must be positive")
if args.num_envs > 8 and not args.no_physics_trace:
    parser.error("physics tracing is capped at 8 environments; use --no-physics-trace")
if args.video and args.num_envs > 8:
    parser.error("video recording is capped at 8 environments")
if args.abrupt_profile is not None and args.scenario != "abrupt":
    parser.error("--abrupt-profile requires --scenario abrupt")
if args.joint_diagnostics and args.no_physics_trace:
    parser.error("--joint-diagnostics requires the 200 Hz physics trace")
checkpoint = args.checkpoint.expanduser().resolve()
if not checkpoint.is_file():
    parser.error(f"checkpoint does not exist: {checkpoint}")
train_metadata_path = checkpoint.parent / "metadata.json"
train_metadata = (
    json.loads(train_metadata_path.read_text(encoding="utf-8"))
    if train_metadata_path.is_file() else {}
)
train_projection = train_metadata.get("action_projection", {})
if train_projection is None:
    train_projection = {}
if not isinstance(train_projection, dict):
    parser.error("training metadata has an invalid action_projection record")
train_projection_mode = train_projection.get("mode", "off")
if train_projection_mode not in PROJECTION_MODES:
    parser.error(f"training metadata has unsupported projection mode: {train_projection_mode}")
projection_mode = (
    train_projection_mode
    if args.action_projection == "training"
    else args.action_projection
)
safe_rl_metadata = train_metadata.get("safe_rl")
is_ppo_lagrangian = (
    isinstance(safe_rl_metadata, dict)
    and safe_rl_metadata.get("method") == "ppo_lagrangian"
)
if args.wandb and not all(train_metadata.get(field) for field in (
    "wandb_run_id", "wandb_entity", "wandb_project"
)):
    parser.error("--wandb needs a checkpoint whose training metadata contains a W&B run ID")
if args.video:
    args.enable_cameras = True
args.headless = True
launcher = AppLauncher(args)
simulation_app = launcher.app

try:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    import isaaclab_tasks  # noqa: F401
    import safe_humanoid  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    from safe_humanoid.adapters.rsl_rl_action_projection import (
        ACTION_PROJECTION_EXTRAS_KEY,
        RslRlActionProjectionVecEnvWrapper,
    )
    from safe_humanoid.adapters.rsl_rl_cmdp import RslRlCMDPVecEnvWrapper
    from safe_humanoid.algorithms.hybrid_runtime import HybridCMDPWrapper
    from safe_humanoid.algorithms.lagrangian import load_ppo_lagrangian_config
    from safe_humanoid.runners import SafeOnPolicyRunner
    from safe_humanoid.safety.action_projection import load_action_projection_config
    from safe_humanoid.safety.analysis import analyze_run
    from safe_humanoid.safety.costs import load_time_domain_cost_config
    from safe_humanoid.safety.frequency_costs import load_frequency_domain_cost_config
    from safe_humanoid.safety.signals import velocity_sample
    from safe_humanoid.evaluation_profiles import (
        PROFILE_DESCRIPTIONS,
        abrupt_profile,
        schedule_payload,
        schedule_sha256,
    )
    from safe_humanoid.scenarios import load_scenario
    from safe_humanoid.tasks.manager_based.velocity.config.g1 import CLEAN_TASK_ID
    from safe_humanoid.tasks.manager_based.velocity.cost_runtime import (
        configure_time_domain_cost_recorder,
        configure_frequency_domain_cost_recorder,
    )
    from safe_humanoid.tasks.manager_based.velocity.scenario_runtime import apply_scenario
    from safe_humanoid.telemetry.evaluation_recorder import (
        CostOnlyEvaluationRecorderCfg,
        FullSafetyEvaluationRecorderCfg,
    )
    from safe_humanoid.telemetry.episode_writer import EvaluationWriter
    from safe_humanoid.telemetry.frequency_cost_trace import (
        FrequencyCostSample,
        FrequencyCostTraceWriter,
    )
    from safe_humanoid.telemetry.time_cost_trace import TimeCostSample, TimeCostTraceWriter

    scenario = load_scenario(args.scenario, ROOT / "configs" / "task" / "velocity")
    if args.abrupt_profile is not None:
        scenario = abrupt_profile(scenario, args.abrupt_profile)
    projection_snapshot = checkpoint.parent / "action_projection_config.json"
    projection_config = load_action_projection_config(
        projection_snapshot
        if args.action_projection == "training" and projection_snapshot.is_file()
        else ROOT / "configs" / "safety" / "action_projection.yaml"
    )
    cost_snapshot = checkpoint.parent / "time_domain_cost_config.json"
    cost_config = load_time_domain_cost_config(
        cost_snapshot
        if cost_snapshot.is_file()
        else ROOT / "configs" / "safety" / "time_domain_costs.yaml"
    )
    frequency_cost_snapshot = checkpoint.parent / "frequency_domain_cost_config.json"
    frequency_cost_config = load_frequency_domain_cost_config(
        frequency_cost_snapshot
        if frequency_cost_snapshot.is_file()
        else ROOT / "configs" / "safety" / "frequency_domain_costs.yaml"
    )
    if (
        projection_mode != "off"
        and args.action_projection == "training"
        and train_projection.get("contract") != projection_config.as_metadata()
    ):
        raise RuntimeError(
            "current action projection config differs from the checkpoint's training contract"
        )
    safe_config = (
        load_ppo_lagrangian_config(
            checkpoint.parent / "safe_rl_config.json"
            if (checkpoint.parent / "safe_rl_config.json").is_file()
            else ROOT / "configs" / "experiments" / "velocity_time_safe_rl.yaml"
        )
        if is_ppo_lagrangian
        else None
    )
    env_cfg = parse_env_cfg(CLEAN_TASK_ID, device=args.device, num_envs=args.num_envs)
    apply_scenario(env_cfg, scenario, evaluation=True)
    env_cfg.seed = args.seed
    agent_cfg = load_cfg_from_registry(CLEAN_TASK_ID, "rsl_rl_cfg_entry_point")
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    output_dir = args.output_dir or ROOT / "outputs" / "evaluation" / (
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") + f"_{scenario.name}"
    )
    env_cfg.recorders = (
        CostOnlyEvaluationRecorderCfg()
        if args.no_physics_trace
        else FullSafetyEvaluationRecorderCfg()
    )
    configure_time_domain_cost_recorder(env_cfg.recorders, cost_config)
    configure_frequency_domain_cost_recorder(env_cfg.recorders, frequency_cost_config)
    if not args.no_physics_trace:
        env_cfg.recorders.physics_trace.output_dir = str(output_dir)
        env_cfg.recorders.physics_trace.max_episodes_per_env = args.episodes
    metadata = {
        "task": CLEAN_TASK_ID,
        "scenario": scenario.name,
        "scenario_sha256": hashlib.sha256(scenario.source.read_bytes()).hexdigest(),
        "evaluation_profile": args.abrupt_profile,
        "evaluation_profile_description": (
            PROFILE_DESCRIPTIONS[args.abrupt_profile]
            if args.abrupt_profile is not None else None
        ),
        "evaluation_schedule": schedule_payload(scenario),
        "evaluation_schedule_sha256": schedule_sha256(scenario),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "policy_action_mode": "stochastic" if args.stochastic_policy else "deterministic",
        "seed": args.seed,
        "num_envs": args.num_envs,
        "episodes_per_env": args.episodes,
        "sample_timing": "state and command before step; reward and done from resulting transition",
        "push_semantics": "world-frame velocity increment in m/s, not a calibrated force",
        "isaac_lab_ref": "v2.3.2",
        "physics_trace_enabled": not args.no_physics_trace,
        "joint_diagnostics_enabled": args.joint_diagnostics,
        "initial_states_enabled": args.record_initial_states,
        "video_enabled": args.video,
        "video_length_steps": args.video_length if args.video else None,
        "train_scenario": train_metadata.get("scenario"),
        "train_seed": train_metadata.get("seed"),
        "experiment_method": train_metadata.get("experiment_method"),
        "reward_profile": train_metadata.get("reward_profile", "clean"),
        "training_action_projection": train_projection_mode,
        "evaluation_action_projection": projection_mode,
        "action_projection_source": (
            "training_metadata" if args.action_projection == "training" else "explicit_override"
        ),
        "action_projection_contract": (
            projection_config.as_metadata() if projection_mode != "off" else None
        ),
        "ppo_lagrangian": is_ppo_lagrangian,
        "time_cost_contract": cost_config.as_metadata(),
        "time_cost_config_sha256": hashlib.sha256(cost_config.source.read_bytes()).hexdigest(),
        "frequency_cost_contract": frequency_cost_config.as_metadata(),
        "frequency_cost_config_sha256": hashlib.sha256(
            frequency_cost_config.source.read_bytes()
        ).hexdigest(),
    }
    writer = EvaluationWriter(output_dir, metadata)
    initial_state_handle = (
        (output_dir / "initial_states.jsonl").open("x", encoding="utf-8")
        if args.record_initial_states else None
    )
    cost_writer = TimeCostTraceWriter(output_dir)
    frequency_cost_writer = FrequencyCostTraceWriter(output_dir)
    projection_sums: dict[str, float] = {}
    projection_samples = 0
    hybrid_peak_sum = hybrid_hf_sum = hybrid_samples = 0.0
    env = None
    try:
        make_kwargs = {"cfg": env_cfg}
        if args.video:
            make_kwargs["render_mode"] = "rgb_array"
        env = gym.make(CLEAN_TASK_ID, **make_kwargs)
        hybrid_buffer = env.unwrapped.safe_humanoid_time_cost_buffer
        hybrid_buffer.peak_enabled = True
        hybrid_buffer.contact_stage_fn = lambda: torch.zeros(args.num_envs, device=env.unwrapped.device)
        hybrid_buffer.contact_weight = 0.0
        if args.joint_diagnostics:
            robot = env.unwrapped.scene["robot"]
            effort_limits = robot.data.joint_effort_limits.detach()
            if (
                tuple(effort_limits.shape)
                != (args.num_envs, len(robot.data.joint_names))
                or not torch.isfinite(effort_limits).all()
                or torch.any(effort_limits <= 0)
            ):
                raise ValueError("joint diagnostics require positive finite aligned effort caps")
            (output_dir / "joint_effort_limits.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "joint_names": list(robot.data.joint_names),
                    "effort_limits_nm_by_env": effort_limits.cpu().tolist(),
                    "source": "isaaclab_articulation_joint_effort_limits",
                    "kind": "simulation_asset_cap_not_hardware_rating",
                    "trace_torque_semantics": (
                        "Isaac Lab applied_torque: pre-step approximate/clipped implicit-PD effort; "
                        "requested pre-clipping and measured motor torque are not recorded"
                    ),
                }, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        if args.video:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(output_dir / "videos"),
                step_trigger=lambda step: step == 0,
                video_length=args.video_length,
                disable_logger=True,
            )
        if is_ppo_lagrangian and safe_config.schema_version == 3:
            base = RslRlVecEnvWrapper(
                env, clip_actions=(agent_cfg.clip_actions if projection_mode == "off" else None)
            )
            wrapped = HybridCMDPWrapper(
                base, env.unwrapped.safe_humanoid_time_cost_buffer,
                lambda: torch.zeros(args.num_envs, device=base.device),
                contact_weight=0.0,
            )
        elif is_ppo_lagrangian:
            wrapped = RslRlCMDPVecEnvWrapper(
                env,
                cost_config,
                frequency_cost_config=frequency_cost_config,
                constraint_cost_keys=safe_config.cost_keys,
                clip_actions=(
                    agent_cfg.clip_actions if projection_mode == "off" else None
                ),
            )
        else:
            wrapped = RslRlVecEnvWrapper(
                env,
                clip_actions=(agent_cfg.clip_actions if projection_mode == "off" else None),
            )
        if projection_mode != "off":
            wrapped = RslRlActionProjectionVecEnvWrapper(
                wrapped, projection_config, projection_mode
            )
        if is_ppo_lagrangian:
            runner = SafeOnPolicyRunner(
                wrapped,
                agent_cfg.to_dict(),
                safe_config,
                log_dir=None,
                device=agent_cfg.device,
            )
        else:
            runner = OnPolicyRunner(
                wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device
            )
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)
        observations = wrapped.get_observations()
        push_term = (
            wrapped.unwrapped.event_manager.get_term_cfg("scripted_push").func
            if scenario.push is not None else None
        )
        completed = [0] * args.num_envs
        episode_peak = [0.0] * args.num_envs
        episode_contact_hf = [0.0] * args.num_envs
        episode_steps = [0] * args.num_envs
        successful_peak_means: list[float] = []
        successful_hf_means: list[float] = []
        initial_state_written: set[tuple[int, int]] = set()
        with torch.inference_mode():
            while simulation_app.is_running() and any(count < args.episodes for count in completed):
                active_mask = torch.tensor(
                    [count < args.episodes for count in completed],
                    dtype=torch.bool,
                    device=wrapped.device,
                )
                robot = wrapped.unwrapped.scene["robot"]
                command = (
                    wrapped.unwrapped.command_manager.get_command("base_velocity").cpu().tolist()
                )
                linear = robot.data.root_lin_vel_b.cpu().tolist()
                angular = robot.data.root_ang_vel_b.cpu().tolist()
                gravity = robot.data.projected_gravity_b.cpu().tolist()
                torque = robot.data.applied_torque.cpu().tolist()
                joint_speed = robot.data.joint_vel.cpu().tolist()
                elapsed = (
                    wrapped.unwrapped.episode_length_buf * wrapped.unwrapped.step_dt
                ).cpu().tolist()
                if initial_state_handle is not None:
                    pending = [
                        env_id for env_id in range(args.num_envs)
                        if completed[env_id] < args.episodes
                        and (env_id, completed[env_id]) not in initial_state_written
                    ]
                    if pending:
                        root_states = robot.data.root_state_w.detach().cpu().tolist()
                        joint_positions = robot.data.joint_pos.detach().cpu().tolist()
                        initial_joint_speeds = robot.data.joint_vel.detach().cpu().tolist()
                        for env_id in pending:
                            initial_state_handle.write(json.dumps({
                                "env_id": env_id,
                                "episode_id": completed[env_id],
                                "time_s": elapsed[env_id],
                                "root_state_w": root_states[env_id],
                                "joint_pos_rad": joint_positions[env_id],
                                "joint_vel_rad_s": initial_joint_speeds[env_id],
                                "command": command[env_id],
                            }, separators=(",", ":")) + "\n")
                            initial_state_written.add((env_id, completed[env_id]))
                push_before = push_term._fired.clone() if push_term is not None else None
                actions = (
                    runner.alg.policy.act(observations)
                    if args.stochastic_policy else policy(observations)
                )
                step_output = wrapped.step(actions)
                if len(step_output) == 5:
                    observations, rewards, _, dones, extras = step_output
                else:
                    observations, rewards, dones, extras = step_output
                cost_components = (
                    wrapped.unwrapped.safe_humanoid_time_cost_buffer.transition_components()
                )
                hybrid_peak_sum += float(cost_components["torque_peak_excess"][active_mask].sum().item())
                hybrid_hf_sum += float(cost_components["contact_torque_hf"][active_mask].sum().item())
                hybrid_samples += int(active_mask.sum().item())
                cost_values = {
                    name: value.detach().cpu().tolist()
                    for name, value in cost_components.items()
                }
                if projection_mode != "off":
                    diagnostics = extras[ACTION_PROJECTION_EXTRAS_KEY]["diagnostics"]
                    active_count = int(active_mask.sum().item())
                    projection_samples += active_count
                    for name, values in diagnostics.items():
                        projection_sums[name] = projection_sums.get(name, 0.0) + float(
                            values[active_mask].sum().item()
                        )
                push_fired = (
                    (push_term._fired & ~push_before).cpu().tolist()
                    if push_term is not None else [False] * args.num_envs
                )
                reward_values = rewards.cpu().tolist()
                terminated = wrapped.unwrapped.reset_terminated.cpu().tolist()
                truncated = wrapped.unwrapped.reset_time_outs.cpu().tolist()
                for env_id in range(args.num_envs):
                    if completed[env_id] >= args.episodes:
                        continue
                    metrics = velocity_sample(
                        command[env_id], linear[env_id], angular[env_id], gravity[env_id],
                        torque[env_id], joint_speed[env_id],
                    )
                    writer.record({
                        "env_id": env_id,
                        "episode_id": completed[env_id],
                        "time_s": elapsed[env_id],
                        "command_vx_m_s": command[env_id][0],
                        "command_vy_m_s": command[env_id][1],
                        "command_wz_rad_s": command[env_id][2],
                        **metrics,
                        "transition_reward": reward_values[env_id],
                        "terminated": terminated[env_id],
                        "truncated": truncated[env_id],
                        "push_fired": push_fired[env_id],
                    })
                    cost_writer.record(TimeCostSample(
                        env_id=env_id,
                        episode_id=completed[env_id],
                        transition_id=int(cost_values["transition_id"][env_id]),
                        time_s=float(elapsed[env_id]),
                        torque_load=float(cost_values["torque_load"][env_id]),
                        torque_violation_fraction=float(
                            cost_values["torque_violation_fraction"][env_id]
                        ),
                        torque_violation_severity=float(
                            cost_values["torque_violation_severity"][env_id]
                        ),
                    ))
                    frequency_cost_writer.record(FrequencyCostSample(
                        env_id=env_id,
                        episode_id=completed[env_id],
                        transition_id=int(cost_values["transition_id"][env_id]),
                        time_s=float(elapsed[env_id]),
                        torque_hf=float(cost_values["torque_hf"][env_id]),
                    ))
                    episode_peak[env_id] += float(cost_values["torque_peak_excess"][env_id])
                    episode_contact_hf[env_id] += float(cost_values["contact_torque_hf"][env_id])
                    episode_steps[env_id] += 1
                    if terminated[env_id] or truncated[env_id]:
                        if truncated[env_id] and not terminated[env_id]:
                            successful_peak_means.append(episode_peak[env_id] / episode_steps[env_id])
                            successful_hf_means.append(episode_contact_hf[env_id] / episode_steps[env_id])
                        episode_peak[env_id] = 0.0
                        episode_contact_hf[env_id] = 0.0
                        episode_steps[env_id] = 0
                        completed[env_id] += 1
                runner.alg.policy.reset(dones)
        if any(count < args.episodes for count in completed):
            raise RuntimeError(f"evaluation stopped before all episodes completed: {completed}")
    finally:
        if initial_state_handle is not None:
            initial_state_handle.close()
        if env is not None:
            env.close()
        projection_summary = {}
        if projection_mode != "off":
            projection_summary["projection_transitions"] = projection_samples
            projection_summary.update({
                "mean_projection_" + name.removeprefix("projection_"): (
                    total / projection_samples if projection_samples else None
                )
                for name, total in projection_sums.items()
            })
        time_cost_summary = cost_writer.close()
        frequency_cost_summary = frequency_cost_writer.close()
        summary = writer.close(
            projection_summary | time_cost_summary | frequency_cost_summary | {
                "mean_peak_excess_cost": hybrid_peak_sum / max(1, hybrid_samples),
                "mean_contact_hf_cost": hybrid_hf_sum / max(1, hybrid_samples),
                "successful_episodes": len(successful_peak_means),
                "mean_success_peak_excess_cost": (
                    sum(successful_peak_means) / len(successful_peak_means)
                    if successful_peak_means else None
                ),
                "mean_success_contact_hf_cost": (
                    sum(successful_hf_means) / len(successful_hf_means)
                    if successful_hf_means else None
                ),
            }
        )
    if not args.no_physics_trace:
        safety_summary = analyze_run(output_dir, ROOT / "configs" / "safety")
        print(
            "[INFO] Physics-rate safety analysis: "
            f"{safety_summary['temporal_aggregate']['physics_samples']} samples; "
            f"hardware limits {safety_summary['hardware_limit_status']}"
        )
    print(f"[PASS] Evaluation artifacts: {output_dir}; summary={summary}")
finally:
    simulation_app.close()

if args.wandb:
    import wandb

    with wandb.init(
        entity=train_metadata["wandb_entity"],
        project=train_metadata["wandb_project"],
        id=train_metadata["wandb_run_id"],
        resume="must",
        mode="online",
    ) as run:
        for key, value in summary.items():
            if isinstance(value, (int, float)):
                run.summary[f"eval/{scenario.name}/{key}"] = value
        if not args.no_physics_trace:
            for group in ("temporal_aggregate", "frequency_aggregate"):
                for key, value in safety_summary.get(group, {}).items():
                    if isinstance(value, (int, float)):
                        run.summary[f"eval/{scenario.name}/{group}/{key}"] = value
        for filename in (
            "metadata.json", "summary.json", "safety_summary.json",
            "time_cost_trace.csv", "frequency_cost_trace.csv"
        ):
            artifact = output_dir / filename
            if artifact.is_file():
                wandb.save(str(artifact), base_path=str(output_dir))
        if args.video:
            videos = sorted((output_dir / "videos").glob("*.mp4"))
            if videos:
                run.log({f"eval/{scenario.name}/video": wandb.Video(str(videos[0]))})
