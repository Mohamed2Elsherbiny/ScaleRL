"""Safety constraints for ScaleRL controllers.

Wraps any policy agent with SLO-aware safeguards:

* Action masking - disables actions that would violate hard constraints
  (e.g., no IDLE_STANDBY when memory is above the critical threshold).
* Safe fallback - when the agent's confidence is low or latency spikes,
  fall back to a safe baseline (LRU / IDLE) instead of the learned action.
* Confidence estimation - for PPO, uses the entropy of the action
  distribution; for other agents, uses a Q-spread proxy.

This keeps the controller inside its operating envelope even during
distribution shift, which is what separates a research prototype from a
production-safe system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from scalerl.config import ACTION_NAMES


@dataclass(frozen=True)
class SafetyConfig:
    """Safety constraints for the wrapped controller."""

    memory_critical_threshold: float = 90.0
    latency_spike_threshold: float = 800.0
    confidence_min: float = 0.5
    fallback_action: int = 0
    mask_idle_above_memory: float = 85.0


class SafeController:
    """Wrap an agent with SLO constraints and a safe fallback policy."""

    def __init__(
        self,
        agent,
        config: SafetyConfig | None = None,
        safe_policy: Optional[Callable[[np.ndarray], int]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        self.agent = agent
        self.cfg = config or SafetyConfig()
        self._safe_policy = safe_policy or (lambda state: self.cfg.fallback_action)
        self._rng = rng or np.random.default_rng()
        self.fallback_count = 0
        self.masked_count = 0

    # ------------------------------------------------------------------ #
    # Confidence estimation
    # ------------------------------------------------------------------ #
    def _confidence(self, state: np.ndarray) -> float:
        """Return a normalized confidence in [0, 1] for the agent's next action."""
        ppo_policy = getattr(self.agent, "policy", None)
        if ppo_policy is not None:
            import torch

            device = ppo_policy.actor_head.weight.device
            obs = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = ppo_policy.forward(obs)
            probs = torch.softmax(logits, dim=-1)
            entropy = float(-(probs * torch.log(probs + 1e-8)).sum().item())
            max_entropy = np.log(probs.shape[-1])
            return float(max(0.0, 1.0 - entropy / max_entropy)) if max_entropy > 0 else 1.0

        q_net = getattr(self.agent, "q_net", None)
        if q_net is not None:
            import torch

            obs = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                q = q_net(obs)
            spread = float(q.max().item() - q.min().item())
            return float(min(1.0, spread / 10.0))

        q_table = getattr(self.agent, "q_table", None)
        if q_table is not None:
            try:
                idx = self.agent.discretize(state)
                row = q_table[idx]
                spread = float(row.max() - row.min())
                return float(min(1.0, spread / 10.0))
            except Exception:
                return 0.5

        return 0.5

    # ------------------------------------------------------------------ #
    # Action masking
    # ------------------------------------------------------------------ #
    def _allowed_actions(self, state: np.ndarray) -> set[int]:
        """Return the set of actions allowed by hard constraints."""
        _, memory, latency = float(state[0]), float(state[1]), float(state[2])
        allowed = set(range(len(ACTION_NAMES)))

        if memory >= self.cfg.mask_idle_above_memory:
            allowed.discard(0)  # IDLE_STANDBY

        return allowed

    # ------------------------------------------------------------------ #
    # Main interface
    # ------------------------------------------------------------------ #
    def get_action(self, state: np.ndarray, explore: bool = False) -> int:
        """Select an action, applying safety constraints and fallback."""
        state = np.asarray(state, dtype=float).ravel()
        latency = float(state[0])
        memory = float(state[1])

        if latency > self.cfg.latency_spike_threshold:
            self.fallback_count += 1
            return int(self._safe_policy(state))

        allowed = self._allowed_actions(state)
        agent_action = int(self.agent.get_action(state, explore=explore))

        if agent_action not in allowed:
            self.masked_count += 1
            if memory >= self.cfg.mask_idle_above_memory:
                for pref in (2, 1, 3):
                    if pref in allowed:
                        return pref
            return sorted(allowed)[0]

        confidence = self._confidence(state)
        if confidence < self.cfg.confidence_min:
            self.fallback_count += 1
            return int(self._safe_policy(state))

        return agent_action

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        if hasattr(self.agent, "learn"):
            self.agent.learn(state, action, reward, next_state, done)

    def decay_epsilon(self) -> None:
        if hasattr(self.agent, "decay_epsilon"):
            self.agent.decay_epsilon()

    def save(self, path: str) -> None:
        if hasattr(self.agent, "save"):
            self.agent.save(path)

    def load(self, path: str) -> None:
        if hasattr(self.agent, "load"):
            self.agent.load(path)

    @property
    def safety_stats(self) -> dict:
        return {
            "fallback_count": self.fallback_count,
            "masked_count": self.masked_count,
        }