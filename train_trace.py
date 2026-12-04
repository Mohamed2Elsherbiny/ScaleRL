"""Train a small tabular agent on the development trace and evaluate it held out."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scalerl.config import TraceEnvConfig
from scalerl.trace_agent import (
    TraceAgentConfig,
    TraceDQNAgent,
    TraceDQNConfig,
    TraceQLearningAgent,
)
from scalerl.trace_env import TraceCacheEnv

MSR_URI = (
    "s3://cache-datasets/cache_dataset_oracleGeneral/"
    "2007_msr/msr_hm_0.oracleGeneral.zst"
)
HELDOUT_URI = (
    "s3://cache-datasets/cache_dataset_oracleGeneral/"
    "2015_cloudphysics/w105.oracleGeneral.bin.zst"
)


def evaluate(
    env: TraceCacheEnv,
    agent: TraceQLearningAgent | TraceDQNAgent,
    seed: int,
) -> dict[str, float | int]:
    observation, _ = env.reset(seed=seed)
    hits = 0
    requests = 0
    reward_sum = 0.0
    done = False
    while not done:
        action = agent.get_action(observation, explore=False)
        observation, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        requests = int(info["request_count"])
        hits = int(info["hits"])
        done = terminated or truncated
    return {
        "requests": requests,
        "hits": hits,
        "hit_rate_pct": 100.0 * hits / requests if requests else 0.0,
        "reward": reward_sum,
    }


def evaluate_policy(
    env: TraceCacheEnv,
    policy_name: str,
    seed: int,
) -> dict[str, float | int]:
    observation, _ = env.reset(seed=seed)
    policy_action = {
        "LRU": 0,
        "LFU": 1,
        "FIFO": 2,
        "SIZE": 3,
    }[policy_name]
    hits = 0
    requests = 0
    reward_sum = 0.0
    done = False
    while not done:
        observation, reward, terminated, truncated, info = env.step(policy_action)
        reward_sum += reward
        requests = int(info["request_count"])
        hits = int(info["hits"])
        done = terminated or truncated
    return {
        "requests": requests,
        "hits": hits,
        "hit_rate_pct": 100.0 * hits / requests if requests else 0.0,
        "reward": reward_sum,
    }


def train(
    *,
    train_steps: int,
    seed: int,
    cache_size_ratio: float,
    model_path: str,
    warmup_steps: int = 2500,
    max_steps: int = 25000,
    algo: str = "qlearning",
) -> dict:
    msr_working_set_bytes = 5627630592
    cloudphysics_working_set_bytes = 18557102080
    train_cache_size_bytes = int(cache_size_ratio * msr_working_set_bytes)
    heldout_cache_size_bytes = int(cache_size_ratio * cloudphysics_working_set_bytes)
    env_config = TraceEnvConfig(
        cache_size_bytes=train_cache_size_bytes,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
    )
    train_env = TraceCacheEnv(
        trace_uri=MSR_URI,
        trace_type="ORACLE_GENERAL_TRACE",
        config=env_config,
    )
    rng = np.random.default_rng(seed)
    if algo == "dqn":
        agent = TraceDQNAgent(TraceDQNConfig(), rng=rng)
    else:
        agent = TraceQLearningAgent(TraceAgentConfig(), rng=rng)

    observation, _ = train_env.reset(seed=seed)
    for step in range(train_steps):
        action = agent.get_action(observation, explore=True)
        next_observation, reward, terminated, truncated, _ = train_env.step(action)
        done = terminated or truncated
        agent.learn(observation, action, reward, next_observation, done)
        agent.decay_epsilon()
        observation = next_observation
        if done:
            observation, _ = train_env.reset(seed=seed + step + 1)

    agent.save(model_path)
    train_result = evaluate(train_env, agent, seed=seed)
    heldout_env = TraceCacheEnv(
        trace_uri=HELDOUT_URI,
        trace_type="ORACLE_GENERAL_TRACE",
        config=TraceEnvConfig(
            cache_size_bytes=heldout_cache_size_bytes,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
        ),
    )
    heldout_result = evaluate(heldout_env, agent, seed=seed)
    train_env = TraceCacheEnv(
        trace_uri=MSR_URI,
        trace_type="ORACLE_GENERAL_TRACE",
        config=env_config,
    )
    baseline_development = {
        name: evaluate_policy(train_env, name, seed)
        for name in ("LRU", "LFU", "FIFO", "SIZE")
    }
    heldout_env = TraceCacheEnv(
        trace_uri=HELDOUT_URI,
        trace_type="ORACLE_GENERAL_TRACE",
        config=TraceEnvConfig(
            cache_size_bytes=heldout_cache_size_bytes,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
        ),
    )
    baseline_heldout = {
        name: evaluate_policy(heldout_env, name, seed)
        for name in ("LRU", "LFU", "FIFO", "SIZE")
    }
    development_spread = (
        max(value["hit_rate_pct"] for value in baseline_development.values())
        - min(value["hit_rate_pct"] for value in baseline_development.values())
    )
    heldout_spread = (
        max(value["hit_rate_pct"] for value in baseline_heldout.values())
        - min(value["hit_rate_pct"] for value in baseline_heldout.values())
    )

    result = {
        "schema_version": 1,
        "algorithm": algo,
        "seed": seed,
        "train_steps": train_steps,
        "cache_size_ratio": cache_size_ratio,
        "warmup_steps": warmup_steps,
        "episode_steps": max_steps,
        "development_cache_size_bytes": train_cache_size_bytes,
        "heldout_cache_size_bytes": heldout_cache_size_bytes,
        "development": {
            "trace": "msr_hm_0",
            "role": "development",
            **train_result,
        },
        "heldout": {
            "trace": "cloudphysics_w105",
            "role": "heldout",
            **heldout_result,
        },
        "baseline_comparison": {
            "development": baseline_development,
            "heldout": baseline_heldout,
        },
        "comparison_diagnostics": {
            "development_baseline_spread_pct": development_spread,
            "heldout_baseline_spread_pct": heldout_spread,
            "sufficient_policy_separation": (
                development_spread >= 1.0 and heldout_spread >= 1.0
            ),
        },
        "model_path": str(model_path),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algo",
        choices=("qlearning", "dqn"),
        default="qlearning",
        help="Trace-trained eviction policy algorithm.",
    )
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache-size-ratio",
        type=float,
        default=0.10,
    )
    parser.add_argument("--model", default="artifacts/trace_q_table.npy")
    parser.add_argument(
        "--output",
        default="artifacts/trace_rl_results.json",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional multiple seeds; writes one JSON containing all runs.",
    )
    parser.add_argument("--warmup-steps", type=int, default=2500)
    parser.add_argument("--episode-steps", type=int, default=25000)
    args = parser.parse_args()
    if not 0 < args.cache_size_ratio < 1:
        parser.error("--cache-size-ratio must be between 0 and 1")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.episode_steps < 1:
        parser.error("--episode-steps must be positive")

    seeds = args.seeds or [args.seed]
    if len(seeds) == 1:
        result = train(
            train_steps=args.steps,
            seed=seeds[0],
            cache_size_ratio=args.cache_size_ratio,
            model_path=args.model,
            warmup_steps=args.warmup_steps,
            max_steps=args.episode_steps,
            algo=args.algo,
        )
    else:
        runs = []
        for seed in seeds:
            model_path = str(Path(args.model).with_name(
                f"{Path(args.model).stem}_seed{seed}{Path(args.model).suffix}"
            ))
            runs.append(
                train(
                    train_steps=args.steps,
                    seed=seed,
                    cache_size_ratio=args.cache_size_ratio,
                    model_path=model_path,
                    warmup_steps=args.warmup_steps,
                    max_steps=args.episode_steps,
                    algo=args.algo,
                )
            )
        result = {
            "schema_version": 1,
            "train_steps": args.steps,
            "cache_size_ratio": args.cache_size_ratio,
            "warmup_steps": args.warmup_steps,
            "episode_steps": args.episode_steps,
            "runs": runs,
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
