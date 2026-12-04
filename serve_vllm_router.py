"""Run the ScaleRL OpenAI-compatible proxy in front of existing vLLM replicas."""

from __future__ import annotations

import argparse

import uvicorn

from scalerl.routing import (
    LeastQueuePolicy,
    OnlineTTFTRouter,
    PrefixAwarePolicy,
    RoundRobinPolicy,
)
from scalerl.vllm_proxy import create_vllm_proxy_app, parse_replica_urls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicas",
        required=True,
        help="Comma-separated replica-id=URL entries, e.g. a=http://localhost:8001,b=http://localhost:8002",
    )
    parser.add_argument(
        "--policy",
        choices=("online", "least-queue", "round-robin", "prefix-aware"),
        default="online",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()

    policies = {
        "online": OnlineTTFTRouter,
        "least-queue": LeastQueuePolicy,
        "round-robin": RoundRobinPolicy,
        "prefix-aware": PrefixAwarePolicy,
    }
    app = create_vllm_proxy_app(
        parse_replica_urls(args.replicas),
        policy=policies[args.policy](),
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
