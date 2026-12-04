"""Tabular Q-learning agent for the real-trace cache environment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TraceAgentConfig:
    action_size: int = 4
    bins_per_dimension: int = 4
    gamma: float = 0.95
    alpha: float = 0.1
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995


@dataclass(frozen=True)
class TraceDQNConfig:
    action_size: int = 4
    obs_dim: int = 6
    hidden_sizes: tuple[int, ...] = (64, 64)
    gamma: float = 0.95
    learning_rate: float = 1e-3
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    buffer_size: int = 50_000
    batch_size: int = 64
    warmup_steps: int = 500
    train_every: int = 4
    target_sync_every: int = 500


class TraceQLearningAgent:
    def __init__(
        self,
        config: TraceAgentConfig | None = None,
        rng: np.random.Generator | None = None,
        obs_dim: int = 6,
    ):
        self.config = config or TraceAgentConfig()
        self.rng = rng or np.random.default_rng()
        self.epsilon = self.config.epsilon_start
        shape = (self.config.bins_per_dimension,) * obs_dim + (
            self.config.action_size,
        )
        self.q_table = np.zeros(shape, dtype=np.float64)

    def discretize(self, observation: np.ndarray) -> tuple[int, ...]:
        clipped = np.clip(
            np.asarray(observation, dtype=np.float64),
            0.0,
            1.0,
        )
        return tuple(
            min(
                self.config.bins_per_dimension - 1,
                int(value * self.config.bins_per_dimension),
            )
            for value in clipped
        )

    def get_action(self, observation: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.config.action_size))
        state = self.discretize(observation)
        return int(np.argmax(self.q_table[state]))

    def learn(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        state = self.discretize(observation)
        next_state = self.discretize(next_observation)
        target = reward
        if not done:
            target += self.config.gamma * float(np.max(self.q_table[next_state]))
        td_error = target - self.q_table[state][action]
        self.q_table[state][action] += self.config.alpha * td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.q_table)

    def load(self, path: str | Path) -> None:
        loaded = np.load(path)
        if loaded.shape != self.q_table.shape:
            raise ValueError(
                f"Trace Q-table shape mismatch: {loaded.shape} vs {self.q_table.shape}"
            )
        self.q_table = loaded
        self.epsilon = self.config.epsilon_min


class TraceDQNNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_size: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        previous = obs_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous, hidden_size))
            layers.append(nn.ReLU())
            previous = hidden_size
        layers.append(nn.Linear(previous, action_size))
        self.net = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class TraceDQNAgent:
    """Small DQN with replay and a target network for trace-cache control."""

    def __init__(
        self,
        config: TraceDQNConfig | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.config = config or TraceDQNConfig()
        self.rng = rng or np.random.default_rng()
        self.epsilon = self.config.epsilon_start
        self.device = torch.device("cpu")
        self.q_net = TraceDQNNetwork(
            self.config.obs_dim,
            self.config.action_size,
            self.config.hidden_sizes,
        ).to(self.device)
        self.target_net = TraceDQNNetwork(
            self.config.obs_dim,
            self.config.action_size,
            self.config.hidden_sizes,
        ).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(
            self.q_net.parameters(),
            lr=self.config.learning_rate,
        )
        self.replay: deque = deque(maxlen=self.config.buffer_size)
        self._env_steps = 0

    def get_action(self, observation: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.config.action_size))
        state = torch.as_tensor(
            np.asarray(observation, dtype=np.float32),
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(torch.argmax(self.q_net(state), dim=1).item())

    def learn(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        self.replay.append(
            (
                np.asarray(observation, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_observation, dtype=np.float32),
                float(done),
            )
        )
        self._env_steps += 1
        if len(self.replay) < max(self.config.warmup_steps, self.config.batch_size):
            return
        if self._env_steps % self.config.train_every == 0:
            self._optimize()
        if self._env_steps % self.config.target_sync_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def _optimize(self) -> None:
        indices = self.rng.integers(0, len(self.replay), size=self.config.batch_size)
        batch = [self.replay[int(index)] for index in indices]
        states, actions, rewards, next_states, dones = zip(*batch, strict=True)

        states_tensor = torch.as_tensor(np.asarray(states), device=self.device)
        actions_tensor = torch.as_tensor(actions, device=self.device).unsqueeze(1)
        rewards_tensor = torch.as_tensor(rewards, device=self.device).unsqueeze(1)
        next_states_tensor = torch.as_tensor(
            np.asarray(next_states),
            device=self.device,
        )
        dones_tensor = torch.as_tensor(dones, device=self.device).unsqueeze(1)

        q_values = self.q_net(states_tensor).gather(1, actions_tensor)
        with torch.no_grad():
            next_q = self.target_net(next_states_tensor).max(dim=1, keepdim=True)[0]
            targets = rewards_tensor + (
                1.0 - dones_tensor
            ) * self.config.gamma * next_q

        loss = F.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "config": self.config.__dict__,
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["q_net"])
        self.q_net.eval()
        self.epsilon = self.config.epsilon_min
