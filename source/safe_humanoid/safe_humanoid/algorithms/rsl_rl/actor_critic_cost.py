"""Feed-forward RSL-RL actor-critic with an independent cost critic."""

from __future__ import annotations

from typing import Any

import torch
from rsl_rl.modules import ActorCritic
from rsl_rl.networks import MLP
from tensordict import TensorDict


class ActorCriticCost(ActorCritic):
    """Keep the stock actor/reward critic and add one or more cost values.

    It consumes the normalized reward-critic observation and, for causal HF
    costs, the filter state exposed under ``cmdp_context``. The actor never
    consumes that context. This implementation deliberately supports only the
    feed-forward G1 policy used by the pinned task.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        num_costs: int = 1,
        cost_critic_hidden_dims: tuple[int, ...] | list[int] | None = None,
        **kwargs: dict[str, Any],
    ) -> None:
        critic_hidden_dims = kwargs.get("critic_hidden_dims", [256, 256, 256])
        activation = kwargs.get("activation", "elu")
        super().__init__(obs, obs_groups, num_actions, **kwargs)

        if num_costs < 1:
            raise ValueError("cost critic requires at least one output")
        self.cost_context_key = "cmdp_context" if "cmdp_context" in obs.keys() else None
        num_critic_obs = sum(obs[group].shape[-1] for group in obs_groups["critic"])
        if self.cost_context_key is not None:
            num_critic_obs += obs[self.cost_context_key].shape[-1]
        hidden_dims = cost_critic_hidden_dims or critic_hidden_dims
        self.cost_critic = MLP(num_critic_obs, num_costs, hidden_dims, activation)
        print(f"Cost critic MLP: {self.cost_critic}")

    def evaluate_cost(self, obs: TensorDict) -> Any:
        critic_obs = self.get_critic_obs(obs)
        critic_obs = self.critic_obs_normalizer(critic_obs)
        if self.cost_context_key is not None:
            critic_obs = torch.cat((critic_obs, obs[self.cost_context_key]), dim=-1)
        return self.cost_critic(critic_obs)
