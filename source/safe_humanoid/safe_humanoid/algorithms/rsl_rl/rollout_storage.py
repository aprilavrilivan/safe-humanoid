"""RSL-RL rollout storage extended with a separate CMDP cost stream."""

from __future__ import annotations

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict


class ConstrainedRolloutStorage(RolloutStorage):
    class Transition(RolloutStorage.Transition):
        def __init__(self) -> None:
            super().__init__()
            self.costs: torch.Tensor | None = None
            self.cost_values: torch.Tensor | None = None
            self.cost_timeout_bootstraps: torch.Tensor | None = None

    def __init__(
        self,
        training_type: str,
        num_envs: int,
        num_transitions_per_env: int,
        obs: TensorDict,
        actions_shape: tuple[int] | list[int],
        num_costs: int = 1,
        device: str = "cpu",
    ) -> None:
        if training_type != "rl":
            raise ValueError("constrained rollout storage supports reinforcement learning only")
        super().__init__(training_type, num_envs, num_transitions_per_env, obs, actions_shape, device)
        if num_costs < 1:
            raise ValueError("constrained storage requires at least one cost")
        self.num_costs = num_costs
        shape = (num_transitions_per_env, num_envs, num_costs)
        self.costs = torch.zeros(*shape, device=self.device)
        self.cost_values = torch.zeros(*shape, device=self.device)
        self.cost_returns = torch.zeros(*shape, device=self.device)
        self.cost_advantages = torch.zeros(*shape, device=self.device)
        # Reward advantages are scalar per transition even when the CMDP has
        # multiple cost constraints.  Giving this tensor ``num_costs`` channels
        # silently broadcast the scalar reward advantage across constraints and
        # later exposed a two-column policy advantage to stock PPO.
        self.reward_advantages = torch.zeros_like(self.advantages)
        self.cost_timeout_bootstraps = torch.zeros(*shape, device=self.device)

    def add_transitions(self, transition: Transition) -> None:
        if self.step >= self.num_transitions_per_env:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding transitions.")
        if transition.costs is None or transition.cost_values is None:
            raise ValueError("constrained transition is missing costs or cost values")
        self.costs[self.step].copy_(transition.costs.view(-1, self.num_costs))
        self.cost_values[self.step].copy_(
            transition.cost_values.view(-1, self.num_costs)
        )
        if transition.cost_timeout_bootstraps is not None:
            self.cost_timeout_bootstraps[self.step].copy_(
                transition.cost_timeout_bootstraps.view(-1, self.num_costs)
            )
        else:
            self.cost_timeout_bootstraps[self.step].zero_()
        super().add_transitions(transition)

    def compute_constrained_returns(
        self,
        last_reward_values: torch.Tensor,
        last_cost_values: torch.Tensor,
        reward_gamma: float,
        reward_gae_lambda: float,
        cost_gamma: float,
        cost_gae_lambda: float,
    ) -> None:
        """Compute unnormalized reward and cost GAE on the same rollout."""

        super().compute_returns(
            last_reward_values,
            reward_gamma,
            reward_gae_lambda,
            normalize_advantage=False,
        )
        self.reward_advantages.copy_(self.advantages)

        advantage = torch.zeros_like(last_cost_values)
        for step in reversed(range(self.num_transitions_per_env)):
            next_values = (
                last_cost_values
                if step == self.num_transitions_per_env - 1
                else self.cost_values[step + 1]
            )
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = (
                self.costs[step]
                + self.cost_timeout_bootstraps[step]
                + next_is_not_terminal * cost_gamma * next_values
                - self.cost_values[step]
            )
            advantage = (
                delta
                + next_is_not_terminal * cost_gamma * cost_gae_lambda * advantage
            )
            self.cost_returns[step] = advantage + self.cost_values[step]
        self.cost_advantages.copy_(self.cost_returns - self.cost_values)

    def set_policy_advantages(
        self, lagrange_multipliers: torch.Tensor | list[float] | tuple[float, ...], *, normalize: bool
    ) -> None:
        """Set :math:`A_r - lambda A_c` as the PPO surrogate advantage."""

        multipliers = torch.as_tensor(
            lagrange_multipliers,
            dtype=self.cost_advantages.dtype,
            device=self.cost_advantages.device,
        ).view(1, 1, self.num_costs)
        penalty_advantage = (multipliers * self.cost_advantages).sum(
            dim=-1, keepdim=True
        )
        combined = self.reward_advantages - penalty_advantage
        if normalize:
            combined = (combined - combined.mean()) / (combined.std() + 1.0e-8)
        self.advantages = combined
