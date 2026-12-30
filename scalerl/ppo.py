"""Proximal Policy Optimization (PPO) agent for ScaleRL.

A clean-room PPO implementation in PyTorch only (no ``stable-baselines3`` or
``CleanRL`` dependency). It exposes the same ``get_action`` / ``learn`` /
``save`` / ``load`` interface as ``QLearningAgent`` and ``DQNAgent`` so it can
be dropped into the training and evaluation loop for a head-to-head comparison.

PPO is an on-policy actor-critic: it collects rollouts, then performs multiple
epochs of mini-batch updates over the collected data using a clipped surrogate
objective. This is generally more sample-efficient and stable than vanilla DQN
on discrete-action problems like ours.

Reference: Schulman et al., 2017, "Proximal Policy Optimization Algorithms".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scalerl.config import EnvConfig


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for the PPO agent."""

    action_size: int = 4
    obs_dim: int = 3
    hidden_sizes: tuple[int, ...] = (64, 64)
    gamma: float = 0.95
    gae_lambda: float = 0.95          # GAE discount for advantage estimation
    clip_eps: float = 0.2             # PPO clipping parameter
    learning_rate: float = 3e-4
    update_epochs: int = 4            # epochs per rollout update
    batch_size: int = 64              # mini-batch size
    rollout_steps: int = 2048         # steps per rollout before updating
    entropy_coef: float = 0.01        # entropy bonus coefficient
    vf_coef: float = 0.5              # value loss coefficient
    max_grad_norm: float = 0.5
    seed: int = 42


class ActorCritic(nn.Module):
    """Shared MLP backbone with separate actor (policy) and critic (value) heads."""

    def __init__(self, obs_dim: int, action_size: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.Tanh())
            prev = h
        self.backbone = nn.Sequential(*layers)

        self.actor_head = nn.Linear(prev, action_size)      # logits over actions
        self.critic_head = nn.Linear(prev, 1)               # state value

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(obs)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self, obs: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, entropy, value)."""
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


class RolloutBuffer:
    """Stores one PPO rollout (states, actions, rewards, dones, log_probs, values)."""

    def __init__(self):
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.log_probs: list[float] = []
        self.values: list[float] = []

    def __len__(self) -> int:
        return len(self.states)

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()


class PPOAgent:
    """PPO agent with the same interface as QLearningAgent / DQNAgent.

    ``learn`` stores a transition in the rollout buffer; once ``rollout_steps``
    transitions are collected, ``update`` is triggered automatically to perform
    multiple epochs of mini-batch PPO updates.
    """

    def __init__(
        self,
        config: PPOConfig | None = None,
        env_cfg: EnvConfig | None = None,
        rng: np.random.Generator | None = None,
        device: str | None = None,
    ):
        self.cfg = config or PPOConfig()
        self._rng = rng or np.random.default_rng(self.cfg.seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        env_cfg = env_cfg or EnvConfig()
        obs_dim = self.cfg.obs_dim
        action_size = self.cfg.action_size

        self.policy = ActorCritic(obs_dim, action_size, self.cfg.hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.cfg.learning_rate)

        self.rollout = RolloutBuffer()
        self._steps_in_rollout = 0
        self._pending: dict[str, float | int] | None = None

        # Running reward normalization (helps stability across env scales).
        self.returns_mean = 0.0
        self.returns_var = 1.0
        self.returns_count = 0

    # ------------------------------------------------------------------ #
    # Agent interface
    # ------------------------------------------------------------------ #
    def get_action(self, state: np.ndarray, explore: bool = True) -> int:
        obs = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.policy.forward(obs)
            dist = torch.distributions.Categorical(logits=logits)
            if explore:
                action = dist.sample()
            else:
                action = torch.argmax(logits, dim=-1)
            log_prob = dist.log_prob(action)
        # Store for the learn() call that follows.
        self._pending = {
            "action": int(action.item()),
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
        }
        return int(action.item())

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition; trigger a PPO update when the rollout is full."""
        pending = self._pending
        if pending is not None and int(pending.get("action", -1)) == int(action):
            log_prob = float(pending["log_prob"])
            value = float(pending["value"])
        else:
            obs = torch.as_tensor(
                np.asarray(state, dtype=np.float32), device=self.device
            ).unsqueeze(0)
            action_tensor = torch.as_tensor(
                [int(action)], dtype=torch.long, device=self.device
            )
            with torch.no_grad():
                _, log_prob_t, _, value_t = self.policy.get_action_and_value(
                    obs, action_tensor
                )
            log_prob = float(log_prob_t.item())
            value = float(value_t.item())
        self._pending = None

        self.rollout.states.append(np.asarray(state, dtype=np.float32))
        self.rollout.actions.append(int(action))
        self.rollout.rewards.append(float(reward))
        self.rollout.dones.append(bool(done))
        self.rollout.log_probs.append(log_prob)
        self.rollout.values.append(value)
        self._steps_in_rollout += 1

        if self._steps_in_rollout >= self.cfg.rollout_steps:
            self._update(bootstrap_value=self._bootstrap_value(next_state, done))
            self.rollout.clear()
            self._steps_in_rollout = 0

    def _bootstrap_value(self, next_state: np.ndarray, done: bool) -> float:
        if done:
            return 0.0
        obs = torch.as_tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, value = self.policy.forward(obs)
        return float(value.item())

    def decay_epsilon(self) -> None:
        """No-op for API compatibility (PPO has no epsilon)."""
        return None

    # ------------------------------------------------------------------ #
    # PPO update
    # ------------------------------------------------------------------ #
    def _update(self, bootstrap_value: float) -> None:
        # Convert to tensors.
        states = torch.as_tensor(np.asarray(self.rollout.states), device=self.device)
        actions = torch.as_tensor(self.rollout.actions, device=self.device).long()
        rewards = torch.as_tensor(self.rollout.rewards, device=self.device).float()
        dones = torch.as_tensor(self.rollout.dones, device=self.device).float()
        old_log_probs = torch.as_tensor(self.rollout.log_probs, device=self.device).float()
        old_values = torch.as_tensor(self.rollout.values, device=self.device).float()

        # Compute advantages via GAE.
        n = len(rewards)
        advantages = torch.zeros(n, device=self.device)
        returns = torch.zeros(n, device=self.device)
        gae = 0.0
        next_value = bootstrap_value
        for t in reversed(range(n)):
            delta = rewards[t] + self.cfg.gamma * next_value * (1.0 - dones[t]) - old_values[t]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
            next_value = old_values[t]
        returns = advantages + old_values

        # Normalize advantages.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Update returns running stats (for logging/diagnostics only).
        self._update_returns_stats(returns)

        # PPO epochs over mini-batches.
        n_samples = n
        for _ in range(self.cfg.update_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, self.cfg.batch_size):
                idx = perm[start : start + self.cfg.batch_size]
                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]

                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    mb_states, mb_actions
                )

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                surr1 = ratio * mb_advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps)
                    * mb_advantages
                )
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values, mb_returns)
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.cfg.vf_coef * value_loss
                    + self.cfg.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

    def _update_returns_stats(self, returns: torch.Tensor) -> None:
        batch_mean = float(returns.mean().item())
        batch_var = float(returns.var().item())
        batch_count = returns.numel()
        # Parallel variance update (Chan et al.).
        delta = batch_mean - self.returns_mean
        total_count = self.returns_count + batch_count
        if total_count > 0:
            self.returns_mean = (
                self.returns_mean * self.returns_count + batch_mean * batch_count
            ) / total_count
            self.returns_var = (
                (self.returns_var * self.returns_count)
                + (batch_var * batch_count)
                + delta**2 * self.returns_count * batch_count / total_count
            ) / total_count
            self.returns_count = total_count

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "config": self.cfg.__dict__,
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        path = Path(path)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["policy"])
        self.policy.eval()

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        config: PPOConfig | None = None,
        env_cfg: EnvConfig | None = None,
    ) -> PPOAgent:
        agent = cls(config=config, env_cfg=env_cfg)
        agent.load(path)
        return agent

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.policy.parameters())
