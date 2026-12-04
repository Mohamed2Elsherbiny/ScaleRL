"""Tests for the safety constraint wrapper (scalerl.safety)."""

import numpy as np
import pytest

from scalerl.safety import SafeController, SafetyConfig


class _DummyAgent:
    """Deterministic dummy agent that always returns action 0 (IDLE)."""

    def get_action(self, state, explore=False):
        return 0

    def learn(self, state, action, reward, next_state, done):
        pass

    def decay_epsilon(self):
        pass


def test_safety_falls_back_on_latency_spike():
    agent = _DummyAgent()
    ctrl = SafeController(
        agent,
        SafetyConfig(latency_spike_threshold=100.0, fallback_action=2),
    )
    # Latency above threshold -> forced to fallback action 2 (AGGRESSIVE_EVICTION)
    state = np.array([500.0, 30.0, 1000.0])
    action = ctrl.get_action(state, explore=False)
    assert action == 2
    assert ctrl.fallback_count == 1


def test_safety_masks_idle_when_memory_high():
    agent = _DummyAgent()
    ctrl = SafeController(agent, SafetyConfig(mask_idle_above_memory=80.0))
    # Agent wants IDLE (0) but memory is 90% -> should be masked to next allowed
    state = np.array([50.0, 90.0, 1000.0])
    action = ctrl.get_action(state, explore=False)
    assert action != 0  # IDLE should be masked
    assert ctrl.masked_count == 1


def test_safety_passes_through_when_safe():
    agent = _DummyAgent()
    ctrl = SafeController(
        agent,
        SafetyConfig(latency_spike_threshold=1000.0, mask_idle_above_memory=5.0),
    )
    state = np.array([50.0, 30.0, 1000.0])
    action = ctrl.get_action(state, explore=False)
    assert action == 0  # agent's choice passes through
    assert ctrl.fallback_count == 0
    assert ctrl.masked_count == 0


def test_safety_stats():
    agent = _DummyAgent()
    ctrl = SafeController(agent, SafetyConfig(latency_spike_threshold=100.0))
    ctrl.get_action(np.array([500.0, 30.0, 1000.0]), explore=False)
    stats = ctrl.safety_stats
    assert stats["fallback_count"] == 1
    assert stats["masked_count"] == 0


def test_safety_learn_forwards_to_agent():
    calls = []

    class _TrackingAgent:
        def get_action(self, state, explore=False):
            return 1

        def learn(self, state, action, reward, next_state, done):
            calls.append((state, action, reward, next_state, done))

    agent = _TrackingAgent()
    ctrl = SafeController(agent)
    state = np.array([50.0, 30.0, 1000.0])
    next_state = np.array([55.0, 35.0, 1100.0])
    ctrl.learn(state, 1, 5.0, next_state, False)
    assert len(calls) == 1
    assert calls[0][1] == 1
    assert calls[0][2] == 5.0


def test_safety_confidence_fallback_with_ppo_mock():
    """Test that low confidence triggers fallback using a mock agent with q_table."""
    class _MockTabular:
        def __init__(self):
            self.q_table = np.zeros((4, 4))  # uniform Q-values -> low confidence

        def get_action(self, state, explore=False):
            return 0

        def discretize(self, state):
            return (0, 0, 0)

        def learn(self, state, action, reward, next_state, done):
            pass

        def decay_epsilon(self):
            pass

    agent = _MockTabular()
    ctrl = SafeController(
        agent,
        SafetyConfig(confidence_min=0.9, fallback_action=3),
    )
    state = np.array([50.0, 30.0, 1000.0])
    # Uniform Q-table -> spread = 0 -> confidence = 0 -> fallback to action 3
    action = ctrl.get_action(state, explore=False)
    assert action == 3
    assert ctrl.fallback_count == 1
