"""Tests for the PPO agent (scalerl.ppo)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scalerl.config import EnvConfig
from scalerl.ppo import PPOAgent, PPOConfig


def test_ppo_returns_valid_action():
    agent = PPOAgent(PPOConfig())
    state = np.array([50.0, 40.0, 1000.0])
    action = agent.get_action(state, explore=False)
    assert 0 <= action < 4


def test_ppo_learn_triggers_update():
    cfg = PPOConfig(rollout_steps=8, batch_size=4, update_epochs=2)
    agent = PPOAgent(cfg)
    state = np.array([50.0, 40.0, 1000.0])
    # Feed enough transitions to trigger a PPO update
    for i in range(cfg.rollout_steps):
        next_state = np.array([50.0 + i, 40.0, 1000.0])
        agent.learn(state, action=i % 4, reward=float(i), next_state=next_state, done=False)
        state = next_state


def test_ppo_save_load_roundtrip(tmp_path):
    cfg = PPOConfig(rollout_steps=8, batch_size=4, update_epochs=2)
    agent = PPOAgent(cfg)
    state = np.array([50.0, 40.0, 1000.0])
    for _ in range(10):
        agent.learn(state, action=2, reward=1.0, next_state=state, done=False)

    path = tmp_path / "ppo.pt"
    agent.save(path)

    loaded = PPOAgent.from_file(path, config=cfg)
    # Same weights -> same greedy decision on fixed input
    assert loaded.get_action(state, explore=False) == agent.get_action(state, explore=False)


def test_ppo_num_parameters_positive():
    agent = PPOAgent(PPOConfig())
    assert agent.num_parameters > 0
