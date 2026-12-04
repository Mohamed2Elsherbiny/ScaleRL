"""Learned non-RL baseline: LightGBM gradient-boosted cache-eviction policy.

Trains a gradient-boosted decision tree to imitate Belady's oracle (optimal
offline eviction) on logged trace transitions. This is the "LRB-style"
baseline referenced in the roadmap: if PPO can't beat a supervised model
trained on the optimal policy, the RL story is weak; if it does, the result is
compelling.

Uses the ``importorskip`` pattern so LightGBM is an optional dependency -- the
rest of ScaleRL works without it.

The model consumes the same 6-D observation used by TraceCacheEnv
([obj_size_ratio, cache_utilization, hit_rate, frequency, recency, progress])
and predicts one of the 4 eviction actions (LRU, LFU, FIFO, SIZE).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class LightGBMConfig:
    n_estimators: int = 200
    max_depth: int = 8
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42


class LightGBMBeladyImitator:
    """LightGBM classifier trained to imitate Belady's optimal eviction action.

    ``fit`` expects sequences of (observation, optimal_action) pairs collected
    from a trace where the optimal action was computed with future knowledge
    (Belady's algorithm). ``predict`` returns the greedy action for a new
    observation.
    """

    def __init__(self, config: LightGBMConfig | None = None):
        self.cfg = config or LightGBMConfig()
        self._model = None
        self._fitted = False

    # ------------------------------------------------------------------ #
    # Lazy import
    # ------------------------------------------------------------------ #
    def _import_lightgbm(self):
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "LightGBM is not installed. Install it with `pip install lightgbm` "
                "to use the learned non-RL baseline."
            ) from exc
        return lgb

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        valid_observations: Optional[np.ndarray] = None,
        valid_actions: Optional[np.ndarray] = None,
    ) -> "LightGBMBeladyImitator":
        lgb = self._import_lightgbm()

        X = np.asarray(observations, dtype=np.float32)
        y = np.asarray(actions, dtype=np.int32)

        train_data = lgb.Dataset(X, label=y)
        valid_sets = None
        if valid_observations is not None and valid_actions is not None:
            Xv = np.asarray(valid_observations, dtype=np.float32)
            yv = np.asarray(valid_actions, dtype=np.int32)
            valid_sets = [lgb.Dataset(Xv, label=yv, reference=train_data)]

        params = {
            "objective": "multiclass",
            "num_class": 4,
            "metric": "multi_logloss",
            "n_estimators": self.cfg.n_estimators,
            "max_depth": self.cfg.max_depth,
            "learning_rate": self.cfg.learning_rate,
            "num_leaves": self.cfg.num_leaves,
            "min_child_samples": self.cfg.min_child_samples,
            "subsample": self.cfg.subsample,
            "colsample_bytree": self.cfg.colsample_bytree,
            "random_state": self.cfg.random_state,
            "verbosity": -1,
        }

        self._model = lgb.train(
            params,
            train_data,
            valid_sets=valid_sets,
        )
        self._fitted = True
        return self

    # ------------------------------------------------------------------ #
    # Inference (agent-compatible interface)
    # ------------------------------------------------------------------ #
    def predict(self, observation: np.ndarray) -> int:
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        lgb = self._import_lightgbm()
        X = np.asarray(observation, dtype=np.float32).reshape(1, -1)
        pred = self._model.predict(X, num_iteration=self._model.best_iteration)
        return int(np.argmax(pred))

    def get_action(self, state: np.ndarray, explore: bool = False) -> int:
        """Agent-compatible action selection."""
        return self.predict(state)

    def learn(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """No-op: LightGBM is trained offline, not updated online."""
        return None

    def decay_epsilon(self) -> None:
        return None

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        if not self._fitted:
            raise RuntimeError("Nothing to save: model not fitted.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(path))

    def load(self, path: str | Path) -> None:
        lgb = self._import_lightgbm()
        self._model = lgb.Booster(model_file=str(path))
        self._fitted = True

    @classmethod
    def from_file(cls, path: str | Path) -> "LightGBMBeladyImitator":
        instance = cls()
        instance.load(path)
        return instance