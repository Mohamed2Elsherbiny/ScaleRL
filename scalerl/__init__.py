"""ScaleRL: RL-based cache eviction and traffic routing engine."""

from scalerl.agent import QLearningAgent
from scalerl.bandit import LinUCBBandit
from scalerl.baselines import IdlePolicy, LRUCacheSimulator, ThresholdHeuristicPolicy
from scalerl.config import AgentConfig, DQNConfig, EnvConfig, TraceEnvConfig, TrainConfig
from scalerl.dqn import DQNAgent
from scalerl.env import ScaleRLCacheEnv
from scalerl.ppo import PPOAgent, PPOConfig
from scalerl.safety import SafeController, SafetyConfig
from scalerl.stats import PolicySummary, aggregate_per_seed, bootstrap_ci, iqm
from scalerl.baselines_lightgbm import LightGBMBeladyImitator, LightGBMConfig
from scalerl.trace_agent import (
    TraceAgentConfig,
    TraceDQNAgent,
    TraceDQNConfig,
    TraceQLearningAgent,
)
from scalerl.trace_env import ACTION_NAMES as TRACE_ACTION_NAMES
from scalerl.trace_env import TraceCacheEnv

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
