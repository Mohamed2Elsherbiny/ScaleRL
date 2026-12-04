"""CPU-only routing policies for workload-aware inference serving."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class InferenceRequest:
    prompt_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 1:
            raise ValueError("prompt_tokens must be positive")


@dataclass(frozen=True)
class ReplicaState:
    replica_id: str
    queue_depth: int
    prefix_hit_tokens: int = 0
    healthy: bool = True

    def __post_init__(self) -> None:
        if not self.replica_id:
            raise ValueError("replica_id must not be empty")
        if self.queue_depth < 0:
            raise ValueError("queue_depth must be non-negative")
        if self.prefix_hit_tokens < 0:
            raise ValueError("prefix_hit_tokens must be non-negative")


class RoutingPolicy(Protocol):
    def select(
        self,
        request: InferenceRequest,
        replicas: list[ReplicaState],
    ) -> str: ...


def _healthy_replicas(replicas: list[ReplicaState]) -> list[ReplicaState]:
    healthy = [replica for replica in replicas if replica.healthy]
    if not healthy:
        raise RuntimeError("No healthy inference replicas are available")
    return healthy


class LeastQueuePolicy:
    """Baseline that sends each request to the healthy replica with the shortest queue."""

    def select(
        self,
        request: InferenceRequest,
        replicas: list[ReplicaState],
    ) -> str:
        del request
        return min(
            _healthy_replicas(replicas),
            key=lambda replica: (replica.queue_depth, replica.replica_id),
        ).replica_id


class RoundRobinPolicy:
    """Baseline that cycles through healthy replicas in stable input order."""

    def __init__(self) -> None:
        self._next_index = 0

    def select(
        self,
        request: InferenceRequest,
        replicas: list[ReplicaState],
    ) -> str:
        del request
        candidates = _healthy_replicas(replicas)
        replica_id = candidates[self._next_index % len(candidates)].replica_id
        self._next_index += 1
        return replica_id


class PrefixAwarePolicy:
    """Baseline that favors the replica with the most cached prompt tokens."""

    def select(
        self,
        request: InferenceRequest,
        replicas: list[ReplicaState],
    ) -> str:
        del request
        return min(
            _healthy_replicas(replicas),
            key=lambda replica: (
                -replica.prefix_hit_tokens,
                replica.queue_depth,
                replica.replica_id,
            ),
        ).replica_id


class OnlineTTFTRouter:
    """Learn per-replica TTFT from completions; use least-queue during warm-up."""

    def __init__(
        self,
        *,
        min_samples_per_replica: int = 20,
        exploration_rate: float = 0.05,
        history_size: int = 512,
        rng: np.random.Generator | None = None,
    ):
        if min_samples_per_replica < 1:
            raise ValueError("min_samples_per_replica must be positive")
        if not 0.0 <= exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be between 0 and 1")
        if history_size < min_samples_per_replica:
            raise ValueError("history_size must be at least min_samples_per_replica")
        self.min_samples_per_replica = min_samples_per_replica
        self.exploration_rate = exploration_rate
        self.history_size = history_size
        self.rng = rng if rng is not None else np.random.default_rng()
        self._observations: dict[str, deque[tuple[np.ndarray, float]]] = defaultdict(
            lambda: deque(maxlen=self.history_size)
        )
        self._fallback = LeastQueuePolicy()

    def select(
        self,
        request: InferenceRequest,
        replicas: list[ReplicaState],
    ) -> str:
        candidates = _healthy_replicas(replicas)
        for replica in candidates:
            self._features(request, replica)
        if self.rng.random() < self.exploration_rate:
            return candidates[int(self.rng.integers(len(candidates)))].replica_id

        if any(
            len(self._observations[replica.replica_id]) < self.min_samples_per_replica
            for replica in candidates
        ):
            return self._fallback.select(request, candidates)

        return min(
            candidates,
            key=lambda replica: (
                self._predict_log_ttft(request, replica),
                replica.replica_id,
            ),
        ).replica_id

    def observe(
        self,
        request: InferenceRequest,
        replica: ReplicaState,
        ttft_ms: float,
    ) -> None:
        if not np.isfinite(ttft_ms) or ttft_ms <= 0:
            raise ValueError("ttft_ms must be a finite positive value")
        self._observations[replica.replica_id].append(
            (self._features(request, replica), float(np.log(ttft_ms)))
        )

    @staticmethod
    def _features(request: InferenceRequest, replica: ReplicaState) -> np.ndarray:
        log_prompt_tokens = float(np.log1p(request.prompt_tokens))
        prefix_hit_fraction = min(
            1.0,
            replica.prefix_hit_tokens / request.prompt_tokens,
        )
        if replica.prefix_hit_tokens > request.prompt_tokens:
            raise ValueError("prefix_hit_tokens cannot exceed prompt_tokens")
        return np.array(
            [
                1.0,
                float(np.log1p(replica.queue_depth)),
                log_prompt_tokens,
                prefix_hit_fraction * log_prompt_tokens,
            ],
            dtype=np.float64,
        )

    def _predict_log_ttft(
        self,
        request: InferenceRequest,
        replica: ReplicaState,
    ) -> float:
        observations = self._observations[replica.replica_id]
        features = np.stack([row for row, _ in observations])
        targets = np.fromiter((target for _, target in observations), dtype=np.float64)
        coefficients, *_ = np.linalg.lstsq(features, targets, rcond=None)
        return float(self._features(request, replica) @ coefficients)
