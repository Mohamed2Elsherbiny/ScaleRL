"""Tests for baseline policies and the LRU cache simulator."""

import numpy as np
import pytest

from scalerl.baselines import IdlePolicy, LRUCacheSimulator, ThresholdHeuristicPolicy
from scalerl.trace_benchmark import (
    _add_policy_gaps,
    _build_policy_summaries,
    _count_trace_requests,
    _load_manifest,
    benchmark,
    run_policy,
)


def test_idle_policy_always_zero():
    p = IdlePolicy()
    assert p.get_action(np.array([500.0, 95.0, 9000.0])) == 0


def test_threshold_heuristic_actions():
    p = ThresholdHeuristicPolicy(
        soft_evict_memory=75.0, aggressive_evict_memory=88.0, reroute_requests=6000.0
    )
    assert p.get_action(np.array([20.0, 30.0, 1000.0])) == 0   # idle
    assert p.get_action(np.array([20.0, 80.0, 1000.0])) == 1   # soft evict
    assert p.get_action(np.array([20.0, 90.0, 1000.0])) == 2   # aggressive
    assert p.get_action(np.array([20.0, 40.0, 7000.0])) == 3   # reroute


def test_lru_hit_and_eviction():
    cache = LRUCacheSimulator(capacity=2)
    assert cache.access(1) is False  # miss
    assert cache.access(2) is False  # miss
    assert cache.access(1) is True   # hit, 1 now most-recent
    cache.access(3)                  # cache now {1, 3}; evicts 2 (LRU), keeps 1
    assert cache.access(3) is True   # 3 survived
    assert cache.access(2) is False  # 2 was evicted -> miss


def test_lru_hit_rate():
    cache = LRUCacheSimulator(capacity=10)
    for _ in range(2):
        for item in range(5):
            cache.access(item)
    # 5 misses first pass, 5 hits second pass -> 50%.
    assert cache.hit_rate == 50.0


def test_lru_reset():
    cache = LRUCacheSimulator(capacity=3)
    cache.access(1)
    cache.reset()
    assert cache.hits == 0 and cache.misses == 0
    assert len(cache.cache) == 0


def test_trace_benchmark_rejects_belady_on_non_oracle_traces(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        """
        {
          "traces": [{"name": "trace", "uri": "trace.csv", "trace_type": "CSV_TRACE"}],
          "cache_size_ratios": [0.1],
          "algorithms": ["BeladySize"]
        }
        """,
        encoding="utf-8",
    )
    (tmp_path / "trace.csv").write_text("unused", encoding="utf-8")

    with pytest.raises(ValueError, match="requires an oracle trace type"):
        _load_manifest(manifest)


def test_trace_benchmark_replays_libcachesim_baseline():
    libcachesim = pytest.importorskip("libcachesim")
    reader = libcachesim.SyntheticReader(
        num_objects=100, num_of_req=500, obj_size=2, alpha=1.0, dist="zipf", seed=42
    )

    working_set_bytes = reader.get_working_set_size()[1]
    for algorithm in ("LRU", "LeCaR"):
        request_hit_rate, byte_hit_rate = run_policy(
            reader, algorithm, 0.3, working_set_bytes=working_set_bytes
        )

        assert 0.0 <= request_hit_rate <= 1.0
        assert 0.0 <= byte_hit_rate <= 1.0


def test_trace_benchmark_counts_readable_requests_not_metadata():
    class ReaderWithIncorrectMetadata:
        def __len__(self):
            return 500

        def __iter__(self):
            return iter(range(3))

    assert _count_trace_requests(ReaderWithIncorrectMetadata()) == 3


def test_trace_benchmark_adds_policy_gap_metrics():
    results = [
        {
            "trace": "fixture",
            "cache_size_ratio": 0.1,
            "algorithm": "LRU",
            "request_hit_rate_pct": 40.0,
            "byte_hit_rate_pct": 30.0,
        },
        {
            "trace": "fixture",
            "cache_size_ratio": 0.1,
            "algorithm": "ARC",
            "request_hit_rate_pct": 45.0,
            "byte_hit_rate_pct": 32.0,
        },
        {
            "trace": "fixture",
            "cache_size_ratio": 0.1,
            "algorithm": "BeladySize",
            "request_hit_rate_pct": 60.0,
            "byte_hit_rate_pct": 50.0,
        },
    ]

    _add_policy_gaps(results)

    assert results[0]["gap_from_lru_request_hit_pct"] == 0.0
    assert results[1]["gap_from_lru_request_hit_pct"] == 5.0
    assert results[1]["request_oracle_gap_closed_pct"] == 25.0
    assert results[1]["byte_oracle_gap_closed_pct"] == 10.0


def test_trace_benchmark_builds_per_trace_capacity_summaries():
    results = [
        {
            "trace": "fixture",
            "role": "heldout",
            "workload": "test",
            "cache_size_ratio": 0.1,
            "cache_size_bytes": 100,
            "algorithm": "LRU",
            "request_hit_rate_pct": 40.0,
            "byte_hit_rate_pct": 30.0,
        },
        {
            "trace": "fixture",
            "role": "heldout",
            "workload": "test",
            "cache_size_ratio": 0.1,
            "cache_size_bytes": 100,
            "algorithm": "GDSF",
            "request_hit_rate_pct": 55.0,
            "byte_hit_rate_pct": 35.0,
        },
    ]

    summaries = _build_policy_summaries(results)

    assert len(summaries) == 1
    assert summaries[0]["best_request_policy"] == "GDSF"
    assert summaries[0]["best_request_hit_rate_pct"] == 55.0
    assert summaries[0]["best_byte_policy"] == "GDSF"


def test_trace_benchmark_records_replay_provenance(tmp_path, monkeypatch):
    libcachesim = pytest.importorskip("libcachesim")
    trace_path = tmp_path / "trace.csv"
    trace_path.write_text("local fixture", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        """
        {
          "traces": [{
            "name": "fixture",
            "uri": "trace.csv",
            "trace_type": "CSV_TRACE",
            "workload": "test"
          }],
          "cache_size_ratios": [0.3],
          "algorithms": ["LRU"],
          "window_size_requests": 100,
          "window_warmup_requests": 10,
          "max_windows": 5,
          "bootstrap_samples": 100,
          "bootstrap_seed": 7
        }
        """,
        encoding="utf-8",
    )
    monkeypatch.setattr(
        libcachesim,
        "TraceReader",
        lambda **_: libcachesim.SyntheticReader(
            num_objects=100, num_of_req=500, obj_size=2, alpha=1.0, dist="zipf", seed=42
        ),
    )

    result = benchmark(manifest_path)

    assert result["traces"][0]["name"] == "fixture"
    assert len(result["traces"][0]["sha256"]) == 64
    assert result["results"][0]["algorithm"] == "LRU"
    assert result["results"][0]["cache_size_bytes"] == int(
        0.3 * result["traces"][0]["working_set_bytes"]
    )
    stats = result["results"][0]["window_statistics"]["request_hit_rate_pct"]
    assert stats["windows"] == 5
    assert stats["window_mean_ci95_pct"] is not None
