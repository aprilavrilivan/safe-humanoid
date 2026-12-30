"""PPO-Lagrangian implementation for RSL-RL 3.1.2."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from safe_humanoid.algorithms.lagrangian import MultiLagrangeController, PPOLagrangianConfig
from safe_humanoid.algorithms.rsl_rl.actor_critic_cost import ActorCriticCost
from safe_humanoid.algorithms.rsl_rl.rollout_storage import ConstrainedRolloutStorage


class PPOLagrangian(PPO):
    """Stock PPO surrogate with a learned cost critic and projected dual ascent."""

    policy: ActorCriticCost
    storage: ConstrainedRolloutStorage | None

    def __init__(
        self,
        policy: ActorCriticCost,
        safe_cfg: PPOLagrangianConfig,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("multi_gpu_cfg") is not None:
            raise ValueError("PPO-Lagrangian v1 does not yet support multi-GPU training")
        if kwargs.get("rnd_cfg") is not None:
            raise ValueError("PPO-Lagrangian v1 does not support RND")
        if kwargs.get("symmetry_cfg") is not None:
            raise ValueError("PPO-Lagrangian v1 does not support symmetry augmentation")
        super().__init__(policy, **kwargs)
        if self.policy.is_recurrent:
            raise ValueError("PPO-Lagrangian v1 supports feed-forward policies only")
        if self.normalize_advantage_per_mini_batch:
            raise ValueError(
                "PPO-Lagrangian requires one rollout-wide normalization after combining advantages"
            )
        self.safe_cfg = safe_cfg
        self.lagrange = MultiLagrangeController(safe_cfg)
        self.cost_scales = torch.tensor(
            [
                constraint.average_cost_budget
                if safe_cfg.normalize_costs_by_budget
                else 1.0
                for constraint in safe_cfg.constraints
            ],
            dtype=torch.float32,
            device=self.device,
        ).view(1, -1)
        self.cost_optimizer = optim.Adam(
            self.policy.cost_critic.parameters(), lr=safe_cfg.cost_critic_learning_rate
        )
        self.transition = ConstrainedRolloutStorage.Transition()
        self.latest_safe_metrics = safe_cfg.as_metadata()

    def init_storage(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
    ) -> None:
        self.storage = ConstrainedRolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            num_costs=len(self.safe_cfg.constraints),
            device=self.device,
        )

    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        self.transition.cost_values = self.policy.evaluate_cost(obs).detach()
        return actions

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        costs: torch.Tensor,
        dones: torch.Tensor,
        extras: dict[str, Any],
    ) -> None:
        if self.storage is None:
            raise RuntimeError("PPO-Lagrangian storage has not been initialized")
        self.policy.update_normalization(obs)
        self.transition.rewards = rewards.clone()
        if costs.ndim == 1:
            costs = costs.unsqueeze(-1)
        if costs.shape != (rewards.shape[0], len(self.safe_cfg.constraints)):
            raise ValueError("environment cost tensor does not match configured constraints")
        # HF costs can differ by four orders of magnitude between robots.  A
        # raw 1e-5 target makes both the cost critic and dual update effectively
        # inert.  Normalize by the Clean-calibrated budget so every constraint
        # has a dimensionless target of one while retaining raw-cost telemetry.
        self.transition.costs = costs.clone() / self.cost_scales
        self.transition.dones = dones
        self.transition.cost_timeout_bootstraps = torch.zeros_like(costs)

        if "time_outs" in extras:
            time_outs = extras["time_outs"].to(self.device)
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * time_outs.unsqueeze(1), 1
            )
            self.transition.cost_timeout_bootstraps += (
                self.safe_cfg.cost_gamma
                * self.transition.cost_values
                * time_outs.unsqueeze(1)
            )

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        if self.storage is None:
            raise RuntimeError("PPO-Lagrangian storage has not been initialized")
        last_reward_values = self.policy.evaluate(obs).detach()
        last_cost_values = self.policy.evaluate_cost(obs).detach()
        self.storage.compute_constrained_returns(
            last_reward_values,
            last_cost_values,
            self.gamma,
            self.lam,
            self.safe_cfg.cost_gamma,
            self.safe_cfg.cost_gae_lambda,
        )
        normalized_mean_costs = self.storage.costs.mean(dim=(0, 1))
        mean_costs = (normalized_mean_costs * self.cost_scales.squeeze(0)).tolist()
        self.latest_safe_metrics = self.lagrange.update(mean_costs)
        self.storage.set_policy_advantages(
            self.lagrange.values,
            normalize=self.safe_cfg.normalize_combined_advantage,
        )

    def _update_cost_critic(self) -> float:
        if self.storage is None:
            raise RuntimeError("PPO-Lagrangian storage has not been initialized")
        observations = self.storage.observations.flatten(0, 1)
        old_values = self.storage.cost_values.flatten(0, 1)
        returns = self.storage.cost_returns.flatten(0, 1)
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        mini_batch_size = batch_size // self.num_mini_batches
        indices = torch.randperm(
            self.num_mini_batches * mini_batch_size,
            requires_grad=False,
            device=self.device,
        )
        mean_loss = 0.0
        for _ in range(self.num_learning_epochs):
            for batch in range(self.num_mini_batches):
                start = batch * mini_batch_size
                stop = (batch + 1) * mini_batch_size
                batch_idx = indices[start:stop]
                value_batch = self.policy.evaluate_cost(observations[batch_idx])
                old_value_batch = old_values[batch_idx]
                return_batch = returns[batch_idx]
                if self.use_clipped_value_loss:
                    value_clipped = old_value_batch + (value_batch - old_value_batch).clamp(
                        -self.clip_param, self.clip_param
                    )
                    losses = (value_batch - return_batch).pow(2)
                    clipped_losses = (value_clipped - return_batch).pow(2)
                    cost_value_loss = torch.max(losses, clipped_losses).mean()
                else:
                    cost_value_loss = (return_batch - value_batch).pow(2).mean()

                self.cost_optimizer.zero_grad()
                (self.safe_cfg.cost_value_loss_coefficient * cost_value_loss).backward()
                nn.utils.clip_grad_norm_(self.policy.cost_critic.parameters(), self.max_grad_norm)
                self.cost_optimizer.step()
                mean_loss += cost_value_loss.item()
        return mean_loss / (self.num_learning_epochs * self.num_mini_batches)

    def update(self) -> dict[str, float]:
        cost_value_loss = self._update_cost_critic()
        losses = super().update()
        losses["cost_value_function"] = cost_value_loss
        return losses

    def safe_state_dict(self) -> dict[str, Any]:
        return {
            "config": self.safe_cfg.as_metadata(),
            "lagrange": self.lagrange.state_dict(),
            "cost_optimizer": self.cost_optimizer.state_dict(),
        }

    def load_safe_state_dict(self, state: dict[str, Any], *, load_optimizer: bool) -> None:
        if not isinstance(state, dict) or "lagrange" not in state:
            raise ValueError("checkpoint is missing PPO-Lagrangian state")
        if state.get("config") != self.safe_cfg.as_metadata():
            raise ValueError("checkpoint PPO-Lagrangian config does not match this run")
        self.lagrange.load_state_dict(state["lagrange"])
        if load_optimizer:
            if "cost_optimizer" not in state:
                raise ValueError("checkpoint is missing cost optimizer state")
            self.cost_optimizer.load_state_dict(state["cost_optimizer"])
