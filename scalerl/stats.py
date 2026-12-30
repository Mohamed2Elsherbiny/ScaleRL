"""Statistical reporting for RL/cache-policy benchmarks.

Implements the rliable methodology (Agarwal et al., 2021) using only NumPy:
interquartile mean (IQM), bootstrap confidence intervals, and aggregate
performance profiles across seeds. This keeps the dependency surface small while
giving the same statistical rigor as the ``rliable`` package.

All functions are deterministic given a seed so results reproduce exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def iqm(values: Sequence[float]) -> float:
    """Interquartile mean: mean of the middle 50% of values.

    More robust to outliers than the arithmetic mean; the standard aggregate
    in the rliable evaluation methodology.
    """
    samples = np.asarray(list(values), dtype=float)
    if samples.size == 0:
        return 0.0
    q25, q75 = np.percentile(samples, [25, 75])
    middle = samples[(samples >= q25) & (samples <= q75)]
    if middle.size == 0:
        middle = samples
    return float(np.mean(middle))


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat_func=np.mean,
    n_bootstrap: int = 10_000,
    ci: float = 95.0,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for an arbitrary statistic.

    Returns ``(lower, upper)`` percentile bounds of the bootstrap sampling
    distribution of ``stat_func``.
    """
    samples = np.asarray(list(values), dtype=float)
    n = samples.size
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(stat_func(samples))
        return (v, v)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_bootstrap, n))
    bootstrap_stats = np.array(
        [stat_func(samples[row]) for row in draws], dtype=float
    )
    alpha = 100.0 - ci
    lower = float(np.percentile(bootstrap_stats, alpha / 2.0))
    upper = float(np.percentile(bootstrap_stats, 100.0 - alpha / 2.0))
    return (lower, upper)


@dataclass(frozen=True)
class PolicySummary:
    """Aggregated metrics for one policy across multiple seeds/runs."""

    name: str
    mean_latency_ms: float
    iqm_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    latency_ci95: tuple[float, float]
    mean_memory_pct: float
    memory_overflow_rate_pct: float
    outage_episodes: int
    mean_episode_reward: float
    reward_ci95: tuple[float, float]
    n_seeds: int

    def to_dict(self) -> dict:
        return {
            "policy": self.name,
            "n_seeds": self.n_seeds,
            "mean_latency_ms": round(self.mean_latency_ms, 4),
            "iqm_latency_ms": round(self.iqm_latency_ms, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 4),
            "p95_latency_ms": round(self.p95_latency_ms, 4),
            "p99_latency_ms": round(self.p99_latency_ms, 4),
            "latency_ci95_ms": list(self.latency_ci95),
            "mean_memory_pct": round(self.mean_memory_pct, 4),
            "memory_overflow_rate_pct": round(self.memory_overflow_rate_pct, 4),
            "outage_episodes": self.outage_episodes,
            "mean_episode_reward": round(self.mean_episode_reward, 4),
            "reward_ci95": list(self.reward_ci95),
        }


def aggregate_per_seed(
    policy_name: str,
    per_seed: Sequence[dict[str, float]],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> PolicySummary:
    """Aggregate per-seed metric dicts into a single :class:`PolicySummary`.

    Each element of ``per_seed`` is expected to contain at least the keys
    produced by :func:`evaluate.run_policy` (``mean_latency_ms``,
    ``p50_latency_ms``, ``p95_latency_ms``, ``p99_latency_ms``,
    ``mean_memory_pct``, ``memory_overflow_rate_pct``, ``outage_episodes``,
    ``mean_episode_reward``).
    """
    records = list(per_seed)
    n = len(records)
    if n == 0:
        return PolicySummary(
            name=policy_name,
            mean_latency_ms=0.0,
            iqm_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            latency_ci95=(0.0, 0.0),
            mean_memory_pct=0.0,
            memory_overflow_rate_pct=0.0,
            outage_episodes=0,
            mean_episode_reward=0.0,
            reward_ci95=(0.0, 0.0),
            n_seeds=0,
        )

    latencies = np.array([float(r["mean_latency_ms"]) for r in records])
    p50s = np.array([float(r["p50_latency_ms"]) for r in records])
    p95s = np.array([float(r["p95_latency_ms"]) for r in records])
    p99s = np.array([float(r["p99_latency_ms"]) for r in records])
    memories = np.array([float(r["mean_memory_pct"]) for r in records])
    overflows = np.array([float(r["memory_overflow_rate_pct"]) for r in records])
    outages = sum(int(r["outage_episodes"]) for r in records)
    rewards = np.array([float(r["mean_episode_reward"]) for r in records])

    return PolicySummary(
        name=policy_name,
        mean_latency_ms=float(np.mean(latencies)),
        iqm_latency_ms=iqm(latencies),
        p50_latency_ms=float(np.mean(p50s)),
        p95_latency_ms=float(np.mean(p95s)),
        p99_latency_ms=float(np.mean(p99s)),
        latency_ci95=bootstrap_ci(latencies, n_bootstrap=n_bootstrap, seed=seed),
        mean_memory_pct=float(np.mean(memories)),
        memory_overflow_rate_pct=float(np.mean(overflows)),
        outage_episodes=outages,
        mean_episode_reward=float(np.mean(rewards)),
        reward_ci95=bootstrap_ci(rewards, n_bootstrap=n_bootstrap, seed=seed),
        n_seeds=n,
    )


def relative_improvement(
    baseline: PolicySummary,
    candidate: PolicySummary,
    *,
    metric: str = "mean_latency_ms",
) -> float:
    """Percent reduction of ``candidate`` relative to ``baseline`` (positive = better)."""
    b = getattr(baseline, metric)
    c = getattr(candidate, metric)
    if abs(b) < 1e-12:
        return 0.0
    return round(float(100.0 * (b - c) / b), 4)


def performance_profile(
    policy_scores: dict[str, Sequence[float]],
    *,
    n_points: int = 101,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Reliable-style performance profile: fraction of runs above each threshold.

    ``policy_scores`` maps policy name -> sequence of per-seed scores. Returns
    a dict mapping policy name -> array of length ``n_points`` giving, for each
    threshold in [0, 1] (normalized score), the fraction of runs at or above it.
    """
    policies = list(policy_scores.keys())
    all_scores = np.array(
        [np.asarray(policy_scores[p], dtype=float) for p in policies], dtype=float
    )  # shape (P, S)
    # Normalize each seed independently to [0, 1] so scales are comparable.
    mins = all_scores.min(axis=1, keepdims=True)
    maxs = all_scores.max(axis=1, keepdims=True)
    spans = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    norm = (all_scores - mins) / spans  # (P, S), higher = better

    thresholds = np.linspace(0.0, 1.0, n_points)
    profiles: dict[str, np.ndarray] = {}
    for i, policy in enumerate(policies):
        profile = np.array(
            [float(np.mean(norm[i] >= t)) for t in thresholds], dtype=float
        )
        profiles[policy] = profile
    return {"thresholds": thresholds, **profiles}
