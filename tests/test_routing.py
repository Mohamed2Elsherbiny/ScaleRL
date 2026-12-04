import numpy as np
import pytest

from scalerl.routing import (
    InferenceRequest,
    LeastQueuePolicy,
    OnlineTTFTRouter,
    PrefixAwarePolicy,
    ReplicaState,
    RoundRobinPolicy,
)


def test_least_queue_policy_ignores_unhealthy_replicas():
    policy = LeastQueuePolicy()
    replicas = [
        ReplicaState("busy", queue_depth=4),
        ReplicaState("offline", queue_depth=0, healthy=False),
        ReplicaState("available", queue_depth=1),
    ]

    assert policy.select(InferenceRequest(100), replicas) == "available"


def test_round_robin_cycles_only_through_healthy_replicas():
    policy = RoundRobinPolicy()
    request = InferenceRequest(100)
    replicas = [
        ReplicaState("a", queue_depth=3),
        ReplicaState("offline", queue_depth=0, healthy=False),
        ReplicaState("b", queue_depth=1),
    ]

    assert [policy.select(request, replicas) for _ in range(4)] == ["a", "b", "a", "b"]


def test_prefix_aware_prefers_cached_tokens_then_shorter_queue():
    policy = PrefixAwarePolicy()
    request = InferenceRequest(100)
    replicas = [
        ReplicaState("a", queue_depth=0, prefix_hit_tokens=20),
        ReplicaState("b", queue_depth=3, prefix_hit_tokens=80),
        ReplicaState("c", queue_depth=1, prefix_hit_tokens=80),
    ]

    assert policy.select(request, replicas) == "c"


def test_policies_raise_when_all_replicas_are_unhealthy():
    policy = OnlineTTFTRouter(exploration_rate=0)

    with pytest.raises(RuntimeError, match="No healthy inference replicas"):
        policy.select(
            InferenceRequest(100),
            [ReplicaState("offline", queue_depth=0, healthy=False)],
        )


def test_online_router_uses_least_queue_until_each_replica_is_observed():
    router = OnlineTTFTRouter(
        min_samples_per_replica=2,
        exploration_rate=0,
        rng=np.random.default_rng(42),
    )
    request = InferenceRequest(256)
    replicas = [
        ReplicaState("a", queue_depth=2),
        ReplicaState("b", queue_depth=1),
    ]

    assert router.select(request, replicas) == "b"

    observed_replicas = [
        ReplicaState("a", queue_depth=0),
        ReplicaState("b", queue_depth=0),
    ]
    router.observe(request, observed_replicas[0], ttft_ms=80)
    router.observe(request, observed_replicas[0], ttft_ms=82)
    router.observe(request, observed_replicas[1], ttft_ms=30)
    assert router.select(request, replicas) == "b"
    router.observe(request, observed_replicas[1], ttft_ms=32)

    replicas[0] = ReplicaState("a", queue_depth=1)
    replicas[1] = ReplicaState("b", queue_depth=1)
    assert router.select(request, replicas) == "b"


def test_router_rejects_invalid_ttft_observations():
    router = OnlineTTFTRouter(exploration_rate=0)

    with pytest.raises(ValueError, match="finite positive"):
        router.observe(
            InferenceRequest(16),
            ReplicaState("replica", queue_depth=0),
            ttft_ms=0,
        )


def test_online_router_uses_prefix_cache_state_in_ttft_prediction():
    router = OnlineTTFTRouter(
        min_samples_per_replica=4,
        exploration_rate=0,
    )
    request = InferenceRequest(256)
    for replica_id in ("a", "b"):
        for _ in range(2):
            router.observe(
                request,
                ReplicaState(replica_id, queue_depth=1),
                ttft_ms=80,
            )
            router.observe(
                request,
                ReplicaState(replica_id, queue_depth=1, prefix_hit_tokens=256),
                ttft_ms=20,
            )

    replicas = [
        ReplicaState("a", queue_depth=1),
        ReplicaState("b", queue_depth=1, prefix_hit_tokens=256),
    ]
    assert router.select(request, replicas) == "b"


def test_request_and_replica_state_validate_inputs():
    with pytest.raises(ValueError, match="prompt_tokens must be positive"):
        InferenceRequest(0)
    with pytest.raises(ValueError, match="queue_depth must be non-negative"):
        ReplicaState("replica", queue_depth=-1)


def test_router_rejects_prefix_hits_larger_than_prompt():
    router = OnlineTTFTRouter(exploration_rate=0)

    with pytest.raises(ValueError, match="cannot exceed prompt_tokens"):
        router.select(
            InferenceRequest(16),
            [ReplicaState("replica", queue_depth=0, prefix_hit_tokens=17)],
        )
