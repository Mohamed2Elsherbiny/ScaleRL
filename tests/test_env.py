"""Tests for the ScaleRLCacheEnv Gymnasium environment."""

import numpy as np
import pytest

from scalerl.config import EnvConfig, TraceEnvConfig
from scalerl.env import ScaleRLCacheEnv
from scalerl.trace_agent import (
    TraceAgentConfig,
    TraceDQNAgent,
    TraceDQNConfig,
    TraceQLearningAgent,
)
from scalerl.trace_env import ACTION_NAMES, TraceCacheEnv


def test_reset_returns_obs_and_info():
    env = ScaleRLCacheEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (3,)
    assert obs.dtype == np.float32
    assert set(info) >= {"latency", "memory", "requests", "step"}
    assert info["step"] == 0


def test_step_returns_five_tuple():
    env = ScaleRLCacheEnv()
    env.reset(seed=0)
    result = env.step(0)
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert obs.shape == (3,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_state_stays_within_bounds():
    cfg = EnvConfig()
    env = ScaleRLCacheEnv(cfg)
    env.reset(seed=1)
    for _ in range(cfg.max_steps):
        action = np.random.randint(4)
        obs, _, terminated, truncated, _ = env.step(action)
        assert cfg.latency_min <= obs[0] <= cfg.latency_max
        assert cfg.memory_min <= obs[1] <= cfg.memory_max
        assert cfg.request_min <= obs[2] <= cfg.request_max
        if terminated or truncated:
            break


def test_truncation_at_max_steps():
    cfg = EnvConfig(max_steps=10, outage_latency=10_000)  # avoid early termination
    env = ScaleRLCacheEnv(cfg)
    env.reset(seed=2)
    truncated = False
    for _ in range(cfg.max_steps):
        _, _, terminated, truncated, _ = env.step(1)  # soft evict keeps latency sane
        if terminated or truncated:
            break
    assert truncated is True


def test_invalid_action_raises():
    env = ScaleRLCacheEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(99)


def test_reset_is_deterministic_with_seed():
    env = ScaleRLCacheEnv()
    env.reset(seed=123)
    seq_a = [env.step(0)[1] for _ in range(20)]
    env.reset(seed=123)
    seq_b = [env.step(0)[1] for _ in range(20)]
    assert seq_a == seq_b


def test_aggressive_eviction_reduces_memory():
    env = ScaleRLCacheEnv()
    env.reset(seed=5)
    # Drive memory up by idling under load first.
    for _ in range(10):
        env.step(0)
    mem_before = env.memory_util
    env.step(2)  # aggressive evict
    assert env.memory_util < mem_before


def test_memory_overflow_incurs_penalty():
    cfg = EnvConfig()
    env = ScaleRLCacheEnv(cfg)
    env.reset(seed=0)
    env.memory_util = 95.0  # above critical threshold
    penalized = env._reward(action_cost=0.0)
    env.memory_util = 50.0  # safe
    safe = env._reward(action_cost=0.0)
    assert penalized < safe


def test_trace_cache_environment_replays_synthetic_requests():
    libcachesim = pytest.importorskip("libcachesim")
    reader = libcachesim.SyntheticReader(
        num_objects=20,
        num_of_req=100,
        obj_size=2,
        alpha=1.0,
        dist="zipf",
        seed=42,
    )
    cfg = TraceEnvConfig(
        cache_size_bytes=20,
        max_steps=40,
        warmup_steps=10,
    )
    env = TraceCacheEnv(reader, config=cfg)
    obs, info = env.reset(seed=7)

    assert obs.shape == (6,)
    assert obs.dtype == np.float32
    assert set(info) >= {"step", "hits", "cache_bytes", "cache_capacity_bytes"}
    assert len(ACTION_NAMES) == 4

    for action in range(4):
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (6,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert info["cache_bytes"] <= cfg.cache_size_bytes


def test_trace_cache_environment_truncates_and_rejects_actions():
    libcachesim = pytest.importorskip("libcachesim")
    reader = libcachesim.SyntheticReader(
        num_objects=10,
        num_of_req=30,
        obj_size=2,
        alpha=1.0,
        dist="zipf",
        seed=1,
    )
    env = TraceCacheEnv(
        reader,
        config=TraceEnvConfig(
            cache_size_bytes=20,
            max_steps=5,
            warmup_steps=0,
        ),
    )
    env.reset(seed=0)

    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            break
    assert truncated is True

    with pytest.raises(ValueError):
        env.step(99)


def test_trace_q_learning_agent_discretizes_bounds_and_learns():
    agent = TraceQLearningAgent(
        TraceAgentConfig(bins_per_dimension=4),
        rng=np.random.default_rng(42),
    )
    observation = np.ones(6, dtype=np.float32)
    next_observation = np.zeros(6, dtype=np.float32)

    state = agent.discretize(observation)
    assert state == (3, 3, 3, 3, 3, 3)

    action = agent.get_action(observation, explore=False)
    agent.learn(observation, action, reward=1.0, next_observation=next_observation, done=True)
    assert np.isfinite(agent.q_table[state][action])


def test_trace_q_learning_agent_decays_epsilon_per_training_step():
    agent = TraceQLearningAgent(
        TraceAgentConfig(
            epsilon_start=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.995,
        ),
        rng=np.random.default_rng(42),
    )
    agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.995)


def test_trace_dqn_agent_learns_and_persists(tmp_path):
    pytest.importorskip("torch")
    agent = TraceDQNAgent(
        TraceDQNConfig(batch_size=16, warmup_steps=16),
        rng=np.random.default_rng(42),
    )
    observation = np.ones(6, dtype=np.float32)
    next_observation = np.zeros(6, dtype=np.float32)

    for index in range(20):
        action = agent.get_action(observation, explore=True)
        agent.learn(
            observation,
            action,
            reward=1.0 if index % 2 == 0 else -0.05,
            next_observation=next_observation,
            done=index == 19,
        )
        agent.decay_epsilon()

    model_path = tmp_path / "trace_dqn.pt"
    agent.save(model_path)
    loaded = TraceDQNAgent(
        TraceDQNConfig(batch_size=16, warmup_steps=16),
        rng=np.random.default_rng(7),
    )
    loaded.load(model_path)
    action = loaded.get_action(observation, explore=False)

    assert action in range(4)


def test_fixed_trace_policy_evaluation():
    libcachesim = pytest.importorskip("libcachesim")
    reader = libcachesim.SyntheticReader(
        num_objects=20,
        num_of_req=100,
        obj_size=2,
        alpha=1.0,
        dist="zipf",
        seed=42,
    )
    env = TraceCacheEnv(
        reader,
        config=TraceEnvConfig(
            cache_size_bytes=20,
            max_steps=20,
            warmup_steps=5,
        ),
    )
    from train_trace import evaluate_policy

    result = evaluate_policy(env, "LRU", seed=42)

    assert result["requests"] == 20
    assert 0.0 <= result["hit_rate_pct"] <= 100.0
