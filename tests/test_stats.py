"""Tests for the statistical reporting module (scalerl.stats)."""

import numpy as np
import pytest

from scalerl.stats import PolicySummary, aggregate_per_seed, bootstrap_ci, iqm


def test_iqm_middle_fifty():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    # Middle 50%: [3,4,5,6] -> mean = 4.5
    assert iqm(values) == pytest.approx(4.5)


def test_iqm_single_value():
    assert iqm([42.0]) == pytest.approx(42.0)


def test_iqm_empty():
    assert iqm([]) == 0.0


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    values = list(rng.normal(50.0, 10.0, size=100))
    lower, upper = bootstrap_ci(values, n_bootstrap=2000, seed=0)
    assert lower < np.mean(values) < upper


def test_bootstrap_ci_single_value():
    lower, upper = bootstrap_ci([7.0], n_bootstrap=100, seed=0)
    assert lower == pytest.approx(7.0)
    assert upper == pytest.approx(7.0)


def test_aggregate_per_seed_basic():
    per_seed = [
        {
            "mean_latency_ms": 100.0,
            "p50_latency_ms": 90.0,
            "p95_latency_ms": 110.0,
            "p99_latency_ms": 120.0,
            "mean_memory_pct": 50.0,
            "memory_overflow_rate_pct": 0.0,
            "outage_episodes": 0,
            "mean_episode_reward": 10.0,
        },
        {
            "mean_latency_ms": 110.0,
            "p50_latency_ms": 95.0,
            "p95_latency_ms": 115.0,
            "p99_latency_ms": 125.0,
            "mean_memory_pct": 55.0,
            "memory_overflow_rate_pct": 1.0,
            "outage_episodes": 1,
            "mean_episode_reward": 12.0,
        },
    ]
    summary = aggregate_per_seed("TestPolicy", per_seed, n_bootstrap=500, seed=0)
    assert summary.name == "TestPolicy"
    assert summary.n_seeds == 2
    assert summary.mean_latency_ms == pytest.approx(105.0)
    assert summary.mean_memory_pct == pytest.approx(52.5)
    assert summary.memory_overflow_rate_pct == pytest.approx(0.5)
    assert summary.outage_episodes == 1
    assert summary.mean_episode_reward == pytest.approx(11.0)
    assert summary.latency_ci95[0] <= summary.latency_ci95[1]


def test_aggregate_per_seed_empty():
    summary = aggregate_per_seed("Empty", [])
    assert summary.n_seeds == 0
    assert summary.mean_latency_ms == 0.0


def test_relative_improvement():
    from scalerl.stats import relative_improvement

    base = PolicySummary(
        name="Base",
        mean_latency_ms=100.0,
        iqm_latency_ms=100.0,
        p50_latency_ms=90.0,
        p95_latency_ms=110.0,
        p99_latency_ms=120.0,
        latency_ci95=(90.0, 110.0),
        mean_memory_pct=50.0,
        memory_overflow_rate_pct=0.0,
        outage_episodes=0,
        mean_episode_reward=10.0,
        reward_ci95=(0.0, 20.0),
        n_seeds=5,
    )
    cand = PolicySummary(
        name="Cand",
        mean_latency_ms=70.0,
        iqm_latency_ms=70.0,
        p50_latency_ms=60.0,
        p95_latency_ms=80.0,
        p99_latency_ms=90.0,
        latency_ci95=(60.0, 80.0),
        mean_memory_pct=40.0,
        memory_overflow_rate_pct=0.0,
        outage_episodes=0,
        mean_episode_reward=15.0,
        reward_ci95=(0.0, 25.0),
        n_seeds=5,
    )
    assert relative_improvement(base, cand, metric="mean_latency_ms") == pytest.approx(30.0)
