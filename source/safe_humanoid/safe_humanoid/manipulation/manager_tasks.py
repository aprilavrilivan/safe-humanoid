"""Project-owned task definitions for manager-based manipulation experiments.

Open Drawer already provides a dense upstream reward.  We add an explicit
success termination so evaluation has an unambiguous task-success event.
Isaac Lab 2.3.2's Stack Cube environment is a demonstration/data-generation
scene and intentionally has no RL reward or RSL-RL configuration.  The dense
reward below is therefore part of this project's versioned task definition;
both Clean PPO and PPO-Lagrangian HF use the exact same definition.
"""

from __future__ import annotations

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import FrameTransformer
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.stack import mdp


STACK_HEIGHT = 0.0468


def drawer_opened(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "cabinet", joint_names=["drawer_top_joint"]
    ),
    threshold: float = 0.30,
) -> torch.Tensor:
    """Return true when the top drawer reaches the documented hard stage."""

    cabinet = env.scene[asset_cfg.name]
    return cabinet.data.joint_pos[:, asset_cfg.joint_ids[0]] > threshold


def _parallel_gripper_state(env, robot: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable open/closed predicates for the Franka parallel gripper."""

    cache_name = "_safe_humanoid_gripper_joint_ids"
    joint_ids = getattr(env, cache_name, None)
    if joint_ids is None:
        joint_ids, _ = robot.find_joints(env.cfg.gripper_joint_names)
        if len(joint_ids) != 2:
            raise ValueError("Stack Cube requires exactly two gripper joints")
        setattr(env, cache_name, joint_ids)
    positions = robot.data.joint_pos[:, joint_ids]
    distance_from_open = torch.abs(positions - float(env.cfg.gripper_open_val))
    gripper_open = torch.all(distance_from_open < 2.0 * float(env.cfg.gripper_threshold), dim=1)
    gripper_closed = torch.all(distance_from_open > float(env.cfg.gripper_threshold), dim=1)
    return gripper_open, gripper_closed


def _stack_state(env):
    robot: Articulation = env.scene["robot"]
    cube_1: RigidObject = env.scene["cube_1"]
    cube_2: RigidObject = env.scene["cube_2"]
    cube_3: RigidObject = env.scene["cube_3"]
    ee: FrameTransformer = env.scene["ee_frame"]

    p1 = cube_1.data.root_pos_w
    p2 = cube_2.data.root_pos_w
    p3 = cube_3.data.root_pos_w
    ee_pos = ee.data.target_pos_w[:, 0, :]
    gripper_open, gripper_closed = _parallel_gripper_state(env, robot)
    d12 = p2 - p1
    cube_2_placed = gripper_open & (torch.linalg.vector_norm(d12[:, :2], dim=1) < 0.045) & (
        torch.abs(d12[:, 2] - STACK_HEIGHT) < 0.012
    )
    active = torch.where(cube_2_placed[:, None], p3, p2)
    target = torch.where(cube_2_placed[:, None], p2, p1)
    reach_distance = torch.linalg.vector_norm(active - ee_pos, dim=1)
    grasped = gripper_closed & (reach_distance < 0.065)
    return robot, ee_pos, active, target, cube_2_placed, grasped


def stack_dense_progress(env) -> torch.Tensor:
    """Causal, dense two-stage reward for stacking cube 2 then cube 3.

    The reward is deliberately expressed only from the current simulator
    state.  It shapes reaching, lifting, horizontal alignment and target
    height, then adds a persistent first-stage bonus.  The upstream success
    termination remains the authoritative full-task success definition.
    """

    _, ee_pos, active, target, stage_two, grasped = _stack_state(env)
    reach_distance = torch.linalg.vector_norm(active - ee_pos, dim=1)
    table_height = env.scene.env_origins[:, 2] + 0.0203
    lift_progress = (active[:, 2] - table_height).clamp(0.0, 0.10) / 0.10
    target_position = target.clone()
    target_position[:, 2] += STACK_HEIGHT
    target_distance = torch.linalg.vector_norm(active - target_position, dim=1)

    reach = 1.0 - torch.tanh(10.0 * reach_distance)
    lift = grasped.to(dtype=active.dtype) * lift_progress
    place = (lift_progress > 0.20).to(dtype=active.dtype) * (
        1.0 - torch.tanh(10.0 * target_distance)
    )
    return (
        1.0 * reach
        + 3.0 * grasped.to(dtype=active.dtype)
        + 4.0 * lift
        + 4.0 * place
        + 10.0 * stage_two.to(dtype=active.dtype)
    )


def stack_success_bonus(env) -> torch.Tensor:
    """Use the upstream three-cube success predicate as a sparse bonus."""

    return mdp.cubes_stacked(env).to(dtype=torch.float32)


@configclass
class StackRewardsCfg:
    """Project v2 staged Stack Cube reward shared by every compared algorithm."""

    dense_progress = RewTerm(func=stack_dense_progress, weight=1.0)
    full_success = RewTerm(func=stack_success_bonus, weight=50.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-3)
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-5)


def configure_manager_task(env_cfg, task: str, *, evaluation: bool = False) -> None:
    """Apply the project's auditable manager-task contract in-place."""

    if task == "open_drawer":
        # Preserve the upstream training MDP.  The first version terminated
        # successful training episodes early even though the official task is
        # timeout-only, changing both reward returns and rollout statistics.
        # Add the hard success predicate only in the evaluation environment.
        if evaluation:
            env_cfg.terminations.success = DoneTerm(
                func=drawer_opened,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "cabinet", joint_names=["drawer_top_joint"]
                    )
                },
            )
        return
    if task == "stack_cube":
        env_cfg.observations.policy.concatenate_terms = True
        env_cfg.rewards = StackRewardsCfg()
        return
    raise ValueError(f"unsupported manager manipulation task: {task}")
