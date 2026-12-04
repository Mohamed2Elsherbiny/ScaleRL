"""Tests for the LinUCB contextual bandit baseline (scalerl.bandit)."""

import numpy as np
import pytest

from scalerl.bandit import LinUCBBandit, LinUCBConfig


def test_bandit_returns_valid_action():
    bandit = LinUCBBandit()
    state = np.array([50.0, 40.0, 1000.0])
    action = bandit.get_action(state, explore=False)
    assert 0 <= action < 4


def test_bandit_learn_changes_action():
    bandit = LinUCBBandit(LinUCBConfig(alpha=0.1))
    state = np.array([50.0, 40.0, 1000.0])
    # Give high reward to action 2 repeatedly
    for _ in range(20):
        bandit.learn(state, action=2, reward=10.0, next_state=state, done=False)
    # After learning, action 2 should be preferred (greedy)
    action = bandit.get_action(state, explore=False)
    assert action == 2


def test_bandit_save_load_roundtrip(tmp_path):
    bandit = LinUCBBandit(LinUCBConfig(alpha=0.5))
    state = np.array([50.0, 40.0, 1000.0])
    for _ in range(10):
        bandit.learn(state, action=1, reward=5.0, next_state=state, done=False)
    path = tmp_path / "bandit.npz"
    bandit.save(path)

    loaded = LinUCBBandit(LinUCBConfig(alpha=0.5))
    loaded.load(path)
    # Greedy actions should match
    assert loaded.get_action(state, explore=False) == bandit.get_action(state, explore=False)


def test_bandit_invalid_action_raises():
    bandit = LinUCBBandit()
    state = np.array([50.0, 40.0, 1000.0])
    with pytest.raises(ValueError):
        bandit.learn(state, action=99, reward=1.0, next_state=state, done=False)
