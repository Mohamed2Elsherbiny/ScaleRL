"""Contextual bandit baselines for cache-eviction / traffic-routing decisions.

Many caching problems do not need the full machinery of RL: a contextual bandit
that maps the current state to an action is often sufficient and far simpler to
deploy safely. This module implements LinUCB (Li et al., 2010), a linear
upper-confidence-bound bandit, with the same ``get_action`` / ``learn``
interface as the RL agents so it can be dropped into the evaluation harness.

The context is the 3-D state ``[latency, memory_utilization, request_volume]``
normalized to [0, 1]. Each action maintains its own ridge-regression model;
action selection adds an exploration bonus proportional to posterior uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scalerl.config import ACTION_NAMES


@dataclass(frozen=True)
class LinUCBConfig:
    alpha: float = 1.0          # exploration coefficient (higher = more explore)
    lambda_reg: float = 1.0     # ridge regularization
    context_dim: int = 3        # [latency, memory, request_volume]
    action_size: int = 4        # IDLE / SOFT / AGGRESSIVE / REROUTE


class LinUCBBandit:
    """Linear contextual bandit with per-action ridge-regression models.

    For each action ``a`` we maintain ``A_a`` (context outer-product accumulator)
    and ``b_a`` (context-weighted reward accumulator). The estimated value is
    ``theta_a = A_a^{-1} b_a`` and the UCB bonus is
    ``alpha * sqrt(x^T A_a^{-1} x)``.
    """

    def __init__(
        self,
        config: LinUCBConfig | None = None,
        rng: np.random.Generator | None = None,
    ):
        self.cfg = config or LinUCBConfig()
        self.rng = rng or np.random.default_rng()
        self.action_size = self.cfg.action_size
        self.context_dim = self.cfg.context_dim
        self.alpha = self.cfg.alpha

        self.A = [
            self.cfg.lambda_reg * np.eye(self.cfg.context_dim)
            for _ in range(self.cfg.action_size)
        ]
        self.b = [
            np.zeros(self.cfg.context_dim) for _ in range(self.cfg.action_size)
        ]
        self._theta_cache: list[np.ndarray] | None = None
        self.total_selections = 0
        self.action_counts = np.zeros(self.cfg.action_size, dtype=int)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _context(self, state: np.ndarray) -> np.ndarray:
        x = np.asarray(state, dtype=float).ravel()
        if x.size != self.cfg.context_dim:
            raise ValueError(
                f"Expected context of dimension {self.cfg.context_dim}, got {x.size}"
            )
        return x

    def _ensure_theta(self) -> None:
        if self._theta_cache is None:
            self._theta_cache = [
                np.linalg.solve(self.A[a], self.b[a]) for a in range(self.action_size)
            ]

    def _invalidate_theta(self) -> None:
        self._theta_cache = None

    # ------------------------------------------------------------------ #
    # Agent interface
    # ------------------------------------------------------------------ #
    def get_action(self, state: np.ndarray, explore: bool = True) -> int:
        x = self._context(state)
        self._ensure_theta()
        assert self._theta_cache is not None
        values = np.empty(self.action_size, dtype=float)
        for a in range(self.action_size):
            theta = self._theta_cache[a]
            mean = float(theta @ x)
            # Posterior standard deviation: sqrt(x^T A^{-1} x)
            A_inv_x = np.linalg.solve(self.A[a], x)
            std = float(np.sqrt(x @ A_inv_x))
            bonus = self.alpha * std if explore else 0.0
            values[a] = mean + bonus
        best = int(np.argmax(values))
        self.total_selections += 1
        self.action_counts[best] += 1
        return best

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Update the ridge-regression model for the taken action."""
        if not 0 <= action < self.action_size:
            raise ValueError(f"Invalid action {action}; expected 0-{self.action_size - 1}")
        x = self._context(state)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self._invalidate_theta()

    def decay_epsilon(self) -> None:
        """No-op for API compatibility with the RL agents."""
        return None

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, np.ndarray] = {
            "total_selections": np.array([int(self.total_selections)]),
            "action_counts": self.action_counts,
        }
        for a in range(self.action_size):
            kwargs[f"A_{a}"] = self.A[a]
            kwargs[f"b_{a}"] = self.b[a]
        np.savez(path, **kwargs)

    def load(self, path: str | Path) -> None:
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        self.A = [
            data[f"A_{a}"] for a in range(self.action_size)
        ]
        self.b = [
            data[f"b_{a}"] for a in range(self.action_size)
        ]
        self.total_selections = int(data["total_selections"][0])
        self.action_counts = data["action_counts"]
        self._invalidate_theta()