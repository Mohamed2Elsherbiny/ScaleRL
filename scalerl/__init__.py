"""ScaleRL: RL-based cache eviction and traffic routing engine."""

from scalerl.agent import QLearningAgent
from scalerl.bandit import LinUCBBandit
from scalerl.baselines import IdlePolicy, LRUCacheSimulator, ThresholdHeuristicPolicy
from scalerl.baselines_lightgbm import LightGBMBeladyImitator, LightGBMConfig
from scalerl.config import AgentConfig, DQNConfig, EnvConfig, TraceEnvConfig, TrainConfig
from scalerl.dqn import DQNAgent
from scalerl.env import ScaleRLCacheEnv
from scalerl.ppo import PPOAgent, PPOConfig
from scalerl.safety import SafeController, SafetyConfig
from scalerl.stats import PolicySummary, aggregate_per_seed, bootstrap_ci, iqm
from scalerl.trace_agent import (
    TraceAgentConfig,
    TraceDQNAgent,
    TraceDQNConfig,
    TraceQLearningAgent,
)

__all__ = [
    "AgentConfig",
    "DQNConfig",
    "EnvConfig",
    "TraceEnvConfig",
    "TrainConfig",
    "ScaleRLCacheEnv",
    "TraceCacheEnv",
    "TraceAgentConfig",
    "TraceQLearningAgent",
    "TraceDQNConfig",
    "TraceDQNAgent",
    "TRACE_ACTION_NAMES",
    "QLearningAgent",
    "DQNAgent",
    "LinUCBBandit",
    "PPOAgent",
    "PPOConfig",
    "SafeController",
    "SafetyConfig",
    "LightGBMBeladyImitator",
    "LightGBMConfig",
    "PolicySummary",
    "aggregate_per_seed",
    "bootstrap_ci",
    "iqm",
    "LRUCacheSimulator",
    "ThresholdHeuristicPolicy",
    "IdlePolicy",
]

__version__ = "2.1.0"


def __getattr__(name: str):
    """Lazily load trace-replay exports so optional trace deps stay optional."""
    if name in {"TraceCacheEnv", "TRACE_ACTION_NAMES"}:
        from scalerl import trace_env

        value = (
            trace_env.TraceCacheEnv
            if name == "TraceCacheEnv"
            else trace_env.ACTION_NAMES
        )
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
