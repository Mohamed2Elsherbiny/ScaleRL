"""Measure streaming TTFT and throughput through a running ScaleRL router."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np

from scalerl.routing import (
    LeastQueuePolicy,
    OnlineTTFTRouter,
    PrefixAwarePolicy,
    RoundRobinPolicy,
)
from scalerl.vllm_proxy import _SSETokenDetector, create_vllm_proxy_app


async def run_benchmark(
    *,
    router_url: str,
    model: str,
    prompts: list[str],
    requests_count: int,
    concurrency: int,
    max_tokens: int,
    policy_label: str,
    api_key: str | None = None,
    prefix_hits: dict[str, int] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, object]:
    if not prompts:
        raise ValueError("At least one prompt is required")
    if requests_count < 1 or concurrency < 1 or max_tokens < 1:
        raise ValueError("requests_count, concurrency, and max_tokens must be positive")
    if prefix_hits is not None and any(
        not isinstance(replica_id, str)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 0
        for replica_id, count in prefix_hits.items()
    ):
        raise ValueError("prefix_hits must map replica IDs to non-negative integers")
    minimum_prompt_tokens = min(max(1, math.ceil(len(prompt) / 4)) for prompt in prompts)
    if prefix_hits and any(count > minimum_prompt_tokens for count in prefix_hits.values()):
        raise ValueError("Prefix-hit counts cannot exceed estimated prompt tokens")

    owned_client = client is None
    http_client = (
        client if client is not None else httpx.AsyncClient(timeout=600.0)
    )
    semaphore = asyncio.Semaphore(concurrency)
    results: list[dict[str, float | int | None]] = []
    prefix_hits = prefix_hits or {}

    async def send_request(index: int) -> dict[str, float | int | None]:
        prompt = prompts[index % len(prompts)]
        prompt_tokens = max(1, math.ceil(len(prompt) / 4))
        headers = {"X-ScaleRL-Prompt-Tokens": str(prompt_tokens)}
        if prefix_hits:
            headers["X-ScaleRL-Prefix-Hits"] = json.dumps(prefix_hits)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "stream": True,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }

        async with semaphore:
            started = time.perf_counter()
            ttft_ms: float | None = None
            try:
                async with http_client.stream(
                    "POST",
                    f"{router_url.rstrip('/')}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        await response.aread()
                        return {
                            "status_code": response.status_code,
                            "ttft_ms": None,
                            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                        }
                    detector = _SSETokenDetector()
                    async for chunk in response.aiter_bytes():
                        if ttft_ms is None and detector.feed(chunk):
                            ttft_ms = (time.perf_counter() - started) * 1000.0
                return {
                    "status_code": 200,
                    "ttft_ms": ttft_ms,
                    "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                }
            except httpx.RequestError:
                return {
                    "status_code": 0,
                    "ttft_ms": None,
                    "elapsed_ms": (time.perf_counter() - started) * 1000.0,
                }

    benchmark_started = time.perf_counter()
    try:
        results = await asyncio.gather(
            *(send_request(index) for index in range(requests_count))
        )
    finally:
        if owned_client:
            await http_client.aclose()
    wall_seconds = time.perf_counter() - benchmark_started
    ttft_samples = [
        float(result["ttft_ms"])
        for result in results
        if result["status_code"] == 200 and result["ttft_ms"] is not None
    ]
    status_counts: dict[str, int] = {}
    for result in results:
        status = str(result["status_code"])
        status_counts[status] = status_counts.get(status, 0) + 1

    percentiles = (
        np.percentile(ttft_samples, [50, 95, 99]).tolist()
        if ttft_samples
        else [None, None, None]
    )
    successful_count = len(ttft_samples)
    return {
        "schema_version": 1,
        "router_url": router_url,
        "model": model,
        "policy_label": policy_label,
        "requests": requests_count,
        "concurrency": concurrency,
        "prompt_count": len(prompts),
        "max_tokens": max_tokens,
        "wall_time_seconds": wall_seconds,
        "successful_streams_with_ttft": successful_count,
        "status_counts": status_counts,
        "ttft_ms": {
            "p50": percentiles[0],
            "p95": percentiles[1],
            "p99": percentiles[2],
        },
        "successful_request_throughput_rps": (
            successful_count / wall_seconds if wall_seconds else 0.0
        ),
    }


async def run_policy_comparison(
    *,
    replica_urls: dict[str, str],
    model: str,
    prompts: list[str],
    requests_count: int,
    concurrency: int,
    max_tokens: int,
    repeats: int,
    seed: int,
    api_key: str | None = None,
    prefix_hits: dict[str, int] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, object]:
    if not replica_urls:
        raise ValueError("At least one replica is required")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    owned_client = client is None
    backend_client = (
        client if client is not None else httpx.AsyncClient(timeout=600.0)
    )
    factories = {
        "least-queue": LeastQueuePolicy,
        "round-robin": RoundRobinPolicy,
        "prefix-aware": PrefixAwarePolicy,
    }
    policies = [*factories, "online"]
    rng = np.random.default_rng(seed)
    runs: list[dict[str, object]] = []
    try:
        for repeat in range(repeats):
            for order_index, policy_label in enumerate(rng.permutation(policies)):
                policy = (
                    OnlineTTFTRouter(rng=np.random.default_rng(seed + repeat))
                    if policy_label == "online"
                    else factories[str(policy_label)]()
                )
                app = create_vllm_proxy_app(
                    replica_urls,
                    policy=policy,
                    client=backend_client,
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://in-process-router",
                ) as router_client:
                    result = await run_benchmark(
                        router_url="http://in-process-router",
                        model=model,
                        prompts=prompts,
                        requests_count=requests_count,
                        concurrency=concurrency,
                        max_tokens=max_tokens,
                        policy_label=str(policy_label),
                        api_key=api_key,
                        prefix_hits=prefix_hits,
                        client=router_client,
                    )
                result["repeat"] = repeat + 1
                result["order_index"] = order_index + 1
                runs.append(result)
    finally:
        if owned_client:
            await backend_client.aclose()

    by_policy: dict[str, list[dict[str, object]]] = defaultdict(list)
    for run in runs:
        by_policy[str(run["policy_label"])].append(run)

    summary: dict[str, dict[str, object]] = {}
    for policy_label, policy_runs in by_policy.items():
        p95_samples = [
            float(run["ttft_ms"]["p95"])
            for run in policy_runs
            if run["ttft_ms"]["p95"] is not None
        ]
        throughput_samples = [
            float(run["successful_request_throughput_rps"])
            for run in policy_runs
        ]
        summary[policy_label] = {
            "runs": len(policy_runs),
            "mean_p95_ttft_ms": (
                float(np.mean(p95_samples)) if p95_samples else None
            ),
            "mean_successful_throughput_rps": (
                float(np.mean(throughput_samples)) if throughput_samples else 0.0
            ),
            "successful_streams_with_ttft": sum(
                int(run["successful_streams_with_ttft"]) for run in policy_runs
            ),
            "p95_ttft_ms_by_run": p95_samples,
        }

    return {
        "schema_version": 1,
        "mode": "in_process_proxy_to_configured_replicas",
        "seed": seed,
        "repeats": repeats,
        "policy_order_randomized_per_repeat": True,
        "runs": runs,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-url", default="http://127.0.0.1:8100")
    parser.add_argument(
        "--compare-replicas",
        help="Run all routing policies against these comma-separated replica-id=URL entries.",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--policy-label",
        default="unspecified",
        help="Policy selected when the proxy was started; used in the report.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prefix-hits",
        help='Optional per-replica JSON hint, e.g. \'{"replica-a": 20}\'.',
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    prompts = (
        [
            line.strip()
            for line in args.prompt_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.prompt_file
        else ["Explain in one short paragraph why request routing affects TTFT."]
    )
    try:
        prefix_hits = json.loads(args.prefix_hits) if args.prefix_hits else {}
    except json.JSONDecodeError as exc:
        parser.error(f"--prefix-hits must be a JSON object: {exc}")
    if not isinstance(prefix_hits, dict) or any(
        not isinstance(key, str)
        or isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        for key, value in prefix_hits.items()
    ):
        parser.error("--prefix-hits must map replica IDs to non-negative integers")

    if args.compare_replicas:
        from scalerl.vllm_proxy import parse_replica_urls

        result = asyncio.run(
            run_policy_comparison(
                replica_urls=parse_replica_urls(args.compare_replicas),
                model=args.model,
                prompts=prompts,
                requests_count=args.requests,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                repeats=args.repeats,
                seed=args.seed,
                api_key=os.environ.get("OPENAI_API_KEY"),
                prefix_hits=prefix_hits,
            )
        )
    else:
        result = asyncio.run(
            run_benchmark(
                router_url=args.router_url,
                model=args.model,
                prompts=prompts,
                requests_count=args.requests,
                concurrency=args.concurrency,
                max_tokens=args.max_tokens,
                policy_label=args.policy_label,
                api_key=os.environ.get("OPENAI_API_KEY"),
                prefix_hits=prefix_hits,
            )
        )
    output = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
