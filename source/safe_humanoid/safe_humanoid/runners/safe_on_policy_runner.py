"""Five-output on-policy runner for the project's PPO-Lagrangian path."""

from __future__ import annotations

import os
import copy
import statistics
import time
import warnings
from collections import deque
from typing import Any

import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import store_code_state
from tensordict import TensorDict

from safe_humanoid.algorithms.lagrangian import PPOLagrangianConfig
from safe_humanoid.algorithms.rsl_rl import ActorCriticCost, PPOLagrangian


class SafeOnPolicyRunner(OnPolicyRunner):
    """Run constrained PPO on ``(obs, reward, cost, done, extras)`` steps."""

    alg: PPOLagrangian

    def __init__(
        self,
        env: Any,
        train_cfg: dict[str, Any],
        safe_cfg: PPOLagrangianConfig,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.safe_cfg = safe_cfg
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)

    def _construct_algorithm(self, obs: TensorDict) -> PPOLagrangian:
        policy_cfg = dict(self.policy_cfg)
        policy_class = policy_cfg.pop("class_name", None)
        if policy_class != "ActorCritic":
            raise ValueError("PPO-Lagrangian v1 requires RSL-RL's feed-forward ActorCritic")

        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "empirical_normalization is deprecated; use actor/critic observation normalization",
                DeprecationWarning,
            )
            if policy_cfg.get("actor_obs_normalization") is None:
                policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if policy_cfg.get("critic_obs_normalization") is None:
                policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        actor_critic = ActorCriticCost(
            obs,
            self.cfg["obs_groups"],
            self.env.num_actions,
            num_costs=len(self.safe_cfg.constraints),
            **policy_cfg,
        ).to(self.device)

        alg_cfg = dict(self.alg_cfg)
        algorithm_class = alg_cfg.pop("class_name", None)
        if algorithm_class != "PPO":
            raise ValueError("PPO-Lagrangian v1 requires the base PPO configuration")
        if alg_cfg.get("rnd_cfg") is not None or alg_cfg.get("symmetry_cfg") is not None:
            raise ValueError("PPO-Lagrangian v1 requires RND and symmetry to be disabled")

        algorithm = PPOLagrangian(
            actor_critic,
            safe_cfg=self.safe_cfg,
            device=self.device,
            multi_gpu_cfg=self.multi_gpu_cfg,
            **alg_cfg,
        )
        algorithm.init_storage(
            "rl",
            self.env.num_envs,
            self.num_steps_per_env,
            obs,
            [self.env.num_actions],
        )
        return algorithm

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        self._prepare_logging_writer()
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        self.train_mode()
        ep_infos: list[dict[str, Any]] = []
        rewbuffer: deque[float] = deque(maxlen=100)
        costbuffer: deque[float] = deque(maxlen=100)
        constraint_costbuffers = {
            name: deque(maxlen=100) for name in self.safe_cfg.constraint_names
        }
        lenbuffer: deque[float] = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_cost_sum = torch.zeros(
            self.env.num_envs,
            len(self.safe_cfg.constraints),
            dtype=torch.float,
            device=self.device,
        )
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs)
                    obs, rewards, costs, dones, extras = self.env.step(
                        actions.to(self.env.device)
                    )
                    obs = obs.to(self.device)
                    rewards = rewards.to(self.device)
                    costs = costs.to(self.device)
                    if costs.ndim == 1:
                        costs = costs.unsqueeze(-1)
                    dones = dones.to(self.device)
                    self.alg.process_env_step(obs, rewards, costs, dones, extras)

                    if self.log_dir is not None:
                        if "episode" in extras:
                            ep_infos.append(extras["episode"])
                        elif "log" in extras:
                            ep_infos.append(extras["log"])
                        cur_reward_sum += rewards
                        cur_cost_sum += costs
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        completed_costs = cur_cost_sum[new_ids[:, 0]]
                        costbuffer.extend(
                            completed_costs.sum(dim=1).cpu().numpy().tolist()
                        )
                        for index, name in enumerate(self.safe_cfg.constraint_names):
                            constraint_costbuffers[name].extend(
                                completed_costs[:, index].cpu().numpy().tolist()
                            )
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_cost_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                collection_time = time.time() - start
                start = time.time()
                self.alg.compute_returns(obs)

            loss_dict = self.alg.update()
            learn_time = time.time() - start
            self.current_learning_iteration = it

            if self.log_dir is not None and not self.disable_logs:
                self.log(locals())
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            ep_infos.clear()
            if it == start_iter and not self.disable_logs:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs: dict[str, Any], width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        for key, value in self.alg.latest_safe_metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"Safe/{key}", value, locs["it"])
        if locs["costbuffer"]:
            self.writer.add_scalar(
                "Safe/mean_episode_cost", statistics.mean(locs["costbuffer"]), locs["it"]
            )
        for name, values in locs["constraint_costbuffers"].items():
            if values:
                self.writer.add_scalar(
                    f"Safe/{name}/mean_episode_cost", statistics.mean(values), locs["it"]
                )

    def save(self, path: str, infos: dict | None = None) -> None:
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "ppo_lagrangian_state_dict": self.alg.safe_state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
        }
        torch.save(saved_dict, path)
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def warm_start_clean(self, path: str, *, learning_rate_cap: float = 1.0e-4) -> dict:
        """Transfer only the matched Clean PPO actor and reward critic.

        Cost critics and dual/PID state are initialized for the new CMDP.
        The shared actor/reward-critic Adam moments and the final Clean
        learning rate are retained; fine-tuning caps that rate conservatively.
        Architecture drift fails loudly instead of silently loading a subset.
        """

        checkpoint = torch.load(path, weights_only=False, map_location=self.device)
        # RSL-RL ActorCritic overrides load_state_dict to return a boolean
        # resume flag. Call nn.Module's implementation to inspect missing
        # keys while loading the shared actor and reward critic.
        missing, unexpected = torch.nn.Module.load_state_dict(
            self.alg.policy, checkpoint["model_state_dict"], strict=False
        )
        if unexpected or not missing or any(
            not key.startswith("cost_critic.") for key in missing
        ):
            raise ValueError(
                f"Clean PPO checkpoint is not architecture-compatible: missing={missing}, unexpected={unexpected}"
            )
        if learning_rate_cap <= 0:
            raise ValueError("warm-start learning-rate cap must be positive")
        clean_optimizer = checkpoint["optimizer_state_dict"]
        optimizer = self.alg.optimizer
        current_state = optimizer.state_dict()
        if len(clean_optimizer["param_groups"]) != 1 or len(current_state["param_groups"]) != 1:
            raise ValueError("warm start requires one Adam parameter group")
        clean_group = clean_optimizer["param_groups"][0]
        current_group = current_state["param_groups"][0]
        clean_ids = clean_group["params"]
        current_ids = current_group["params"]
        live_params = optimizer.param_groups[0]["params"]
        if len(clean_ids) >= len(current_ids):
            raise ValueError("hybrid optimizer has no additional cost-critic parameters")
        copied = 0
        for index, clean_id in enumerate(clean_ids):
            saved = clean_optimizer["state"].get(clean_id)
            if saved is None:
                continue
            for name in ("exp_avg", "exp_avg_sq"):
                if name not in saved or saved[name].shape != live_params[index].shape:
                    raise ValueError(f"Clean Adam state does not match shared parameter {index}")
            current_state["state"][current_ids[index]] = copy.deepcopy(saved)
            copied += 1
        clean_lr = float(clean_group["lr"])
        if not (0 < clean_lr < float("inf")):
            raise ValueError("Clean checkpoint has an invalid learning rate")
        fine_tune_lr = min(clean_lr, learning_rate_cap)
        current_group["lr"] = fine_tune_lr
        optimizer.load_state_dict(current_state)
        self.alg.learning_rate = fine_tune_lr
        return {
            "clean_learning_rate": clean_lr,
            "fine_tune_learning_rate": fine_tune_lr,
            "shared_adam_states_copied": copied,
        }

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        map_location: str | None = None,
    ) -> dict | None:
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        if load_optimizer and resumed_training:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        self.alg.load_safe_state_dict(
            loaded_dict["ppo_lagrangian_state_dict"],
            load_optimizer=load_optimizer and resumed_training,
        )
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]
