"""Causal, task-specific proxies for the stage where contact matters most.

These geometry/state proxies are *not* contact-force measurements.  They are
used only to weight the HF constraint; actual success remains the task's
independent evaluator.  Every proxy returns a value in [0, 1].
"""

from __future__ import annotations

from typing import Callable

import torch


def contact_stage_proxy(env, task: str) -> Callable[[], torch.Tensor]:
    if task in {"peg_insertion", "gear_meshing", "nut_threading"}:
        if not hasattr(env, "_held_asset") or not hasattr(env, "_fixed_asset"):
            raise ValueError("Factory contact-stage proxy needs held and fixed assets")
        from isaaclab_tasks.direct.factory import factory_utils

        def factory_stage():
            held_pos = env._held_asset.data.root_pos_w - env.scene.env_origins
            fixed_pos = env._fixed_asset.data.root_pos_w - env.scene.env_origins
            held_base, _ = factory_utils.get_held_base_pose(
                held_pos, env._held_asset.data.root_quat_w, env.cfg_task.name,
                env.cfg_task.fixed_asset_cfg, env.num_envs, env.device,
            )
            target_base, _ = factory_utils.get_target_held_base_pose(
                fixed_pos, env._fixed_asset.data.root_quat_w, env.cfg_task.name,
                env.cfg_task.fixed_asset_cfg, env.num_envs, env.device,
            )
            delta = held_base - target_base
            xy = torch.linalg.vector_norm(delta[:, :2], dim=1)
            z = delta[:, 2].abs()
            # Increase weight only near the alignment and insertion region.
            # Factory starts with the held object already within several cm
            # of its target, so a broad 8 cm gate is almost always active.
            # This remains a geometric proxy, not force sensing.
            return ((0.015 - xy) / 0.0125).clamp(0, 1) * ((0.030 - z) / 0.025).clamp(0, 1)

        return factory_stage

    if task == "open_drawer":
        cabinet = env.scene["cabinet"]
        joint_ids, _ = cabinet.find_joints("drawer_top_joint")
        if len(joint_ids) != 1:
            raise ValueError("Drawer contact-stage proxy needs one top drawer joint")
        index = joint_ids[0]
        return lambda: (cabinet.data.joint_pos[:, index] / 0.05).clamp(0, 1)

    if task == "stack_cube":
        from safe_humanoid.manipulation.manager_tasks import _stack_state

        return lambda: _stack_state(env)[-1].to(dtype=torch.float32)

    raise ValueError(f"unsupported manipulation contact-stage proxy: {task}")
