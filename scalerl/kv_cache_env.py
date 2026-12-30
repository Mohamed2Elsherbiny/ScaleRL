"""Gymnasium environment for LLM KV-cache eviction / admission control.

Models a single vLLM/SGLang inference node's KV cache as an MDP. The agent
observes cache utilization, pending request count, estimated TTFT pressure, and
recent eviction/admission history, then chooses one of four actions:

    0: ADMIT       - admit the next waiting request (allocate KV blocks)
    1: EVICT_COLD  - evict least-recently-used KV blocks
    2: EVICT_HOT   - evict least-valuable (low hit-probability) KV blocks
    3: THROTTLE    - reject/delay the next request (backpressure)

Reward balances served throughput against p95 TTFT SLO violations and cache
thrashing. This environment is the foundation for the LLM-inference pivot:
train a policy here, then validate against a real vLLM/SGLang deployment.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _GYM_AVAILABLE = True
except ImportError:  # pragma: no cover
    gym = None
    spaces = None
    _GYM_AVAILABLE = False


_BASE = gym.Env if _GYM_AVAILABLE else object

ACTION_NAMES = ("ADMIT", "EVICT_COLD", "EVICT_HOT", "THROTTLE")


class KVCacheEnv(_BASE):
    """Single-node LLM KV-cache controller modeled as a Gymnasium env.

    State (continuous, Box, 6 dims):
        [0] kv_utilization     - fraction of KV cache blocks occupied [0,1]
        [1] queue_length       - normalized waiting requests [0,1]
        [2] ttft_pressure      - estimated time-to-first-token pressure [0,1]
        [3] recent_evictions   - evictions in last window, normalized [0,1]
        [4] recent_admits      - admissions in last window, normalized [0,1]
        [5] time_progress      - episode progress [0,1]

    Actions (Discrete, 4): ADMIT / EVICT_COLD / EVICT_HOT / THROTTLE
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        cache_blocks: int = 1024,
        blocks_per_request: int = 16,
        max_queue: int = 128,
        max_steps: int = 1000,
        ttft_slo_ms: float = 200.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.cache_blocks = cache_blocks
        self.blocks_per_request = blocks_per_request
        self.max_queue = max_queue
        self.max_steps = max_steps
        self.ttft_slo_ms = ttft_slo_ms

        self._rng = np.random.default_rng(seed)
        self.kv_used = 0
        self.queue_length = 0
        self.ttft_pressure = 0.0
        self.recent_evictions = 0
        self.recent_admits = 0
        self.step_count = 0
        self._eviction_window: list[int] = []
        self._admit_window: list[int] = []

        if _GYM_AVAILABLE:
            self.action_space = spaces.Discrete(len(ACTION_NAMES))
            self.observation_space = spaces.Box(
                low=np.zeros(6, dtype=np.float32),
                high=np.ones(6, dtype=np.float32),
                dtype=np.float32,
            )

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            if _GYM_AVAILABLE:
                super().reset(seed=seed)

        self.kv_used = int(self._rng.integers(0, self.cache_blocks // 2))
        self.queue_length = int(self._rng.integers(0, self.max_queue // 2))
        self.ttft_pressure = float(self._rng.uniform(0.0, 0.5))
        self.recent_evictions = 0
        self.recent_admits = 0
        self.step_count = 0
        self._eviction_window.clear()
        self._admit_window.clear()
        return self._observation(), self._info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if action not in range(len(ACTION_NAMES)):
            raise ValueError(f"Invalid action {action}; expected 0-{len(ACTION_NAMES)-1}")

        self.step_count += 1

        # Stochastic request arrival.
        arrivals = int(self._rng.poisson(lam=4.0))
        self.queue_length = min(self.max_queue, self.queue_length + arrivals)

        # TTFT pressure grows with queue and cache saturation.
        util = self.kv_used / self.cache_blocks
        queue_frac = self.queue_length / self.max_queue
        self.ttft_pressure = float(
            np.clip(
                0.5 * util + 0.3 * queue_frac + 0.2 * self._rng.normal(0, 0.1),
                0.0,
                1.0,
            )
        )

        reward = 0.0
        evicted = 0
        admitted = 0

        if action == 0:  # ADMIT
            # Admit as many waiting requests as blocks allow.
            free_blocks = self.cache_blocks - self.kv_used
            can_admit = min(self.queue_length, free_blocks // self.blocks_per_request)
            admitted = can_admit
            self.queue_length -= admitted
            self.kv_used += admitted * self.blocks_per_request
            reward += 1.0 * admitted  # throughput reward
            # Admitting under pressure raises TTFT.
            if self.ttft_pressure > 0.6:
                reward -= 2.0 * admitted

        elif action == 1:  # EVICT_COLD
            evicted = min(self.kv_used // 2, self.cache_blocks // 8)
            self.kv_used = max(0, self.kv_used - evicted)
            reward += 0.5 * evicted  # small relief reward
            reward -= 0.1 * evicted  # eviction cost

        elif action == 2:  # EVICT_HOT
            evicted = min(self.kv_used // 4, self.cache_blocks // 16)
            self.kv_used = max(0, self.kv_used - evicted)
            reward += 0.3 * evicted
            reward -= 0.3 * evicted  # higher cost (hot blocks more valuable)

        elif action == 3:  # THROTTLE
            # Reject new arrivals; small penalty for lost throughput.
            reward -= 0.5 * arrivals

        self.recent_evictions = evicted
        self.recent_admits = admitted
        self._eviction_window.append(evicted)
        self._admit_window.append(admitted)
        if len(self._eviction_window) > 50:
            self._eviction_window.pop(0)
        if len(self._admit_window) > 50:
            self._admit_window.pop(0)

        # SLO penalty: TTFT pressure above threshold.
        if self.ttft_pressure > 0.75:
            reward -= 5.0

        # Thrashing penalty: too many evictions in short window.
        if sum(self._eviction_window) > 40:
            reward -= 2.0

        terminated = bool(self.kv_used >= self.cache_blocks and self.queue_length > 0)
        truncated = bool(self.step_count >= self.max_steps)

        obs = self._observation()
        info = self._info()
        return obs, float(reward), terminated, truncated, info

    def _observation(self) -> np.ndarray:
        window = 50
        eviction_scale = max(1, self.cache_blocks // 8)
        admit_scale = max(1, self.max_queue)
        obs = np.array(
            [
                self.kv_used / max(1, self.cache_blocks),
                self.queue_length / max(1, self.max_queue),
                self.ttft_pressure,
                min(
                    1.0,
                    sum(self._eviction_window) / (window * eviction_scale),
                ),
                min(
                    1.0,
                    sum(self._admit_window) / (window * admit_scale),
                ),
                self.step_count / max(1, self.max_steps),
            ],
            dtype=np.float32,
        )
        return np.clip(obs, 0.0, 1.0)

    def _info(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "kv_utilization": self.kv_used / max(1, self.cache_blocks),
            "queue_length": self.queue_length,
            "ttft_pressure": self.ttft_pressure,
            "ttft_ms": self.ttft_pressure * self.ttft_slo_ms * 2.0,
            "recent_evictions": self.recent_evictions,
            "recent_admits": self.recent_admits,
        }
