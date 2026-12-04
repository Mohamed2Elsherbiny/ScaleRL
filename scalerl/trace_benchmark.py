"""Reproducible trace-driven cache benchmarks using libCacheSim."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import libcachesim as lcs
import numpy as np
import zstandard

_SUPPORTED_ALGORITHMS = (
    "LRU",
    "LFU",
    "ARC",
    "LIRS",
    "S3FIFO",
    "GDSF",
    "LeCaR",
    "BeladySize",
)
_ORACLE_TRACE_TYPES = {"ORACLE_GENERAL_TRACE", "LCS_TRACE"}
_DEFAULTS = {
    "window_size_requests": 25_000,
    "window_warmup_requests": 2_500,
    "max_windows": 20,
    "bootstrap_samples": 2_000,
    "bootstrap_seed": 42,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as trace_file:
        for chunk in iter(lambda: trace_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON manifest: {path}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("The manifest must be a JSON object.")

    traces = manifest.get("traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("The manifest must define at least one trace.")

    cache_size_ratios = manifest.get("cache_size_ratios")
    if (
        not isinstance(cache_size_ratios, list)
        or not cache_size_ratios
        or any(
            not isinstance(ratio, (int, float)) or not 0 < ratio < 1
            for ratio in cache_size_ratios
        )
    ):
        raise ValueError("cache_size_ratios must contain values between 0 and 1.")

    algorithms = manifest.get("algorithms")
    if not isinstance(algorithms, list) or not algorithms:
        raise ValueError("The manifest must define at least one algorithm.")
    if any(not isinstance(algorithm, str) for algorithm in algorithms):
        raise ValueError("Algorithm names must be strings.")
    if len(set(algorithms)) != len(algorithms):
        raise ValueError("Algorithm names must be unique.")
    unsupported = sorted(set(algorithms) - set(_SUPPORTED_ALGORITHMS))
    if unsupported:
        raise ValueError(f"Unsupported algorithms: {unsupported}")

    manifest = dict(manifest)
    for key, default in _DEFAULTS.items():
        manifest.setdefault(key, default)
    window_size = manifest["window_size_requests"]
    warmup_size = manifest["window_warmup_requests"]
    max_windows = manifest["max_windows"]
    bootstrap_samples = manifest["bootstrap_samples"]
    bootstrap_seed = manifest["bootstrap_seed"]
    if not isinstance(window_size, int) or window_size < 2:
        raise ValueError("window_size_requests must be an integer greater than 1.")
    if not isinstance(warmup_size, int) or not 0 <= warmup_size < window_size:
        raise ValueError("window_warmup_requests must be non-negative and smaller than the window.")
    if not isinstance(max_windows, int) or max_windows < 2:
        raise ValueError("max_windows must be an integer of at least 2.")
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer.")
    if not isinstance(bootstrap_seed, int):
        raise ValueError("bootstrap_seed must be an integer.")

    names: set[str] = set()
    resolved_traces: list[dict[str, Any]] = []
    for trace in traces:
        if not isinstance(trace, dict):
            raise ValueError("Each trace entry must be a JSON object.")
        name, uri, trace_type = (
            trace.get("name"),
            trace.get("uri"),
            trace.get("trace_type"),
        )
        if not all(isinstance(value, str) and value for value in (name, uri, trace_type)):
            raise ValueError("Each trace requires non-empty name, uri, and trace_type strings.")
        if name in names:
            raise ValueError(f"Trace names must be unique: {name}")
        names.add(name)
        if trace_type not in lcs.TraceType.__members__ or trace_type == "UNKNOWN_TRACE":
            raise ValueError(f"Unsupported or unspecified trace type: {trace_type}")
        if "BeladySize" in algorithms and trace_type not in _ORACLE_TRACE_TYPES:
            raise ValueError(
                f"BeladySize requires an oracle trace type; {name} uses {trace_type}."
            )

        item = dict(trace)
        if "://" not in uri:
            local_path = (path.parent / uri).resolve()
            if not local_path.is_file():
                raise FileNotFoundError(f"Trace file does not exist: {local_path}")
            item["uri"] = str(local_path)
            item["sha256"] = _sha256(local_path)
        else:
            item["sha256"] = None
        resolved_traces.append(item)

    return manifest, resolved_traces


def run_policy(
    reader: Any,
    algorithm: str,
    cache_size_ratio: float,
    working_set_bytes: int | None = None,
) -> tuple[float, float]:
    """Replay one policy and return request and byte hit rates as fractions."""
    if working_set_bytes is None:
        working_set_bytes = reader.get_working_set_size()[1]
    cache_size = int(cache_size_ratio * working_set_bytes)
    if cache_size < 1:
        raise ValueError("The cache-size ratio rounds down to less than one byte.")
    if algorithm == "S3FIFO" and cache_size * 0.1 < 1:
        raise ValueError(
            "S3FIFO requires a cache of at least 10 bytes at its default small-queue ratio."
        )

    cache = getattr(lcs, algorithm)(cache_size=cache_size, reader=reader)
    reader.reset()
    request_miss_ratio, byte_miss_ratio = cache.process_trace(reader)
    hit_rates = (1.0 - float(request_miss_ratio), 1.0 - float(byte_miss_ratio))
    if any(not 0 <= rate <= 1 for rate in hit_rates):
        raise RuntimeError(f"{algorithm} returned invalid hit rates: {hit_rates}")
    return hit_rates


def _window_starts(
    request_count: int, window_size: int, max_windows: int
) -> tuple[int, list[int]]:
    effective_size = min(request_count, window_size)
    starts = list(range(0, request_count - effective_size + 1, effective_size))
    if len(starts) > max_windows:
        selected = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[index] for index in selected]
    return effective_size, starts


def _count_trace_requests(reader: Any) -> int:
    """Count readable records instead of trusting trace metadata estimates."""
    return sum(1 for _ in reader)


def _run_window(
    reader: Any,
    algorithm: str,
    cache_size_ratio: float,
    working_set_bytes: int,
    start_request: int,
    window_size: int,
    warmup_size: int,
) -> dict[str, float | int]:
    cache_size = int(cache_size_ratio * working_set_bytes)
    if cache_size < 1:
        raise ValueError("The cache-size ratio rounds down to less than one byte.")
    if algorithm == "S3FIFO" and cache_size * 0.1 < 1:
        raise ValueError(
            "S3FIFO requires a cache of at least 10 bytes at its default small-queue ratio."
        )

    cache = getattr(lcs, algorithm)(cache_size=cache_size, reader=reader)
    measured_size = window_size - warmup_size
    if warmup_size:
        reader.reset()
        cache.process_trace(reader, start_req=start_request, max_req=warmup_size)
    reader.reset()
    request_miss_ratio, byte_miss_ratio = cache.process_trace(
        reader,
        start_req=start_request + warmup_size,
        max_req=measured_size,
    )
    request_hit_rate = 1.0 - float(request_miss_ratio)
    byte_hit_rate = 1.0 - float(byte_miss_ratio)
    if not 0 <= request_hit_rate <= 1 or not 0 <= byte_hit_rate <= 1:
        raise RuntimeError(
            f"{algorithm} returned invalid window hit rates: "
            f"{request_hit_rate}, {byte_hit_rate}"
        )
    return {
        "start_request": start_request,
        "measured_requests": measured_size,
        "request_hit_rate_pct": 100.0 * request_hit_rate,
        "byte_hit_rate_pct": 100.0 * byte_hit_rate,
    }


def _summarize_windows(
    values: list[float], bootstrap_indices: np.ndarray
) -> dict[str, float | int | list[float] | None]:
    samples = np.asarray(values, dtype=float)
    quartiles = np.percentile(samples, [25, 50, 75])
    if len(samples) < 2:
        interval = None
    else:
        bootstrap_means = samples[bootstrap_indices].mean(axis=1)
        interval = [
            float(value)
            for value in np.percentile(bootstrap_means, [2.5, 97.5])
        ]
    return {
        "window_mean_pct": float(np.mean(samples)),
        "window_median_pct": float(quartiles[1]),
        "window_iqr_pct": [float(quartiles[0]), float(quartiles[2])],
        "window_mean_ci95_pct": interval,
        "windows": len(samples),
    }


def _add_policy_gaps(results: list[dict[str, Any]]) -> None:
    """Add LRU-relative and Belady oracle-gap metrics to replay rows."""
    baselines: dict[tuple[str, float], dict[str, float]] = {}
    for result in results:
        key = (str(result["trace"]), float(result["cache_size_ratio"]))
        if result["algorithm"] in {"LRU", "BeladySize"}:
            baselines.setdefault(key, {})[result["algorithm"]] = {
                "request": float(result["request_hit_rate_pct"]),
                "byte": float(result["byte_hit_rate_pct"]),
            }

    for result in results:
        key = (str(result["trace"]), float(result["cache_size_ratio"]))
        policy_baselines = baselines.get(key, {})
        lru = policy_baselines.get("LRU")
        belady = policy_baselines.get("BeladySize")

        if lru is None:
            result["gap_from_lru_request_hit_pct"] = None
            result["gap_from_lru_byte_hit_pct"] = None
        else:
            result["gap_from_lru_request_hit_pct"] = (
                float(result["request_hit_rate_pct"]) - lru["request"]
            )
            result["gap_from_lru_byte_hit_pct"] = (
                float(result["byte_hit_rate_pct"]) - lru["byte"]
            )

        if lru is None or belady is None:
            result["request_oracle_gap_closed_pct"] = None
            result["byte_oracle_gap_closed_pct"] = None
        else:
            request_gap = belady["request"] - lru["request"]
            byte_gap = belady["byte"] - lru["byte"]
            result["request_oracle_gap_closed_pct"] = (
                None
                if abs(request_gap) < 1e-12
                else 100.0
                * (float(result["request_hit_rate_pct"]) - lru["request"])
                / request_gap
            )
            result["byte_oracle_gap_closed_pct"] = (
                None
                if abs(byte_gap) < 1e-12
                else 100.0
                * (float(result["byte_hit_rate_pct"]) - lru["byte"])
                / byte_gap
            )


def _build_policy_summaries(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build readable best-policy summaries for each trace and cache size."""
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for result in results:
        key = (str(result["trace"]), float(result["cache_size_ratio"]))
        grouped.setdefault(key, []).append(result)

    summaries: list[dict[str, Any]] = []
    for (trace, ratio), rows in grouped.items():
        best_request = max(rows, key=lambda row: float(row["request_hit_rate_pct"]))
        best_byte = max(rows, key=lambda row: float(row["byte_hit_rate_pct"]))
        lru = next((row for row in rows if row["algorithm"] == "LRU"), None)
        summaries.append(
            {
                "trace": trace,
                "role": rows[0].get("role"),
                "workload": rows[0].get("workload"),
                "cache_size_ratio": ratio,
                "cache_size_bytes": rows[0]["cache_size_bytes"],
                "best_request_policy": best_request["algorithm"],
                "best_request_hit_rate_pct": best_request["request_hit_rate_pct"],
                "best_byte_policy": best_byte["algorithm"],
                "best_byte_hit_rate_pct": best_byte["byte_hit_rate_pct"],
                "lru_request_hit_rate_pct": (
                    lru["request_hit_rate_pct"] if lru is not None else None
                ),
                "lru_byte_hit_rate_pct": (
                    lru["byte_hit_rate_pct"] if lru is not None else None
                ),
            }
        )
    return summaries


def benchmark(manifest_path: str | Path) -> dict[str, Any]:
    """Run every configured policy against each trace and cache-size ratio."""
    manifest_path = Path(manifest_path).resolve()
    manifest, traces = _load_manifest(manifest_path)
    results: list[dict[str, Any]] = []
    trace_metadata: list[dict[str, Any]] = []

    for trace in traces:
        trace_type = getattr(lcs.TraceType, trace["trace_type"])
        source_reader = lcs.TraceReader(
            trace=trace["uri"],
            trace_type=trace_type,
            reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
        )
        source_path = Path(getattr(source_reader, "trace_path", trace["uri"]))
        source_sha256 = trace["sha256"] or (
            _sha256(source_path) if source_path.is_file() else None
        )
        temporary_directory: TemporaryDirectory[str] | None = None
        if getattr(source_reader, "is_zstd_file", False):
            temporary_directory = TemporaryDirectory(prefix="scalerl-trace-")
            decompressed_path = Path(temporary_directory.name) / "trace.bin"
            with source_path.open("rb") as compressed, decompressed_path.open("wb") as raw:
                zstandard.ZstdDecompressor().copy_stream(compressed, raw)
            reader = lcs.TraceReader(
                trace=str(decompressed_path),
                trace_type=trace_type,
                reader_init_params=lcs.ReaderInitParam(ignore_obj_size=False),
            )
        else:
            reader = source_reader

        try:
            working_set_objects, working_set_bytes = reader.get_working_set_size()
            request_count = _count_trace_requests(reader)
            if request_count < 1:
                raise ValueError(f"Trace contains no requests: {trace['name']}")
            effective_window_size, starts = _window_starts(
                request_count,
                manifest["window_size_requests"],
                manifest["max_windows"],
            )
            warmup_size = min(
                manifest["window_warmup_requests"], effective_window_size - 1
            )
            trace_seed = (
                manifest["bootstrap_seed"]
                + int.from_bytes(
                    hashlib.sha256(trace["name"].encode()).digest()[:4], "little"
                )
            ) % (2**32)
            rng = np.random.default_rng(trace_seed)
            bootstrap_indices = (
                rng.integers(
                    0,
                    len(starts),
                    size=(manifest["bootstrap_samples"], len(starts)),
                )
                if len(starts) >= 2
                else np.empty((0, len(starts)), dtype=int)
            )
            for cache_size_ratio in manifest["cache_size_ratios"]:
                for algorithm in manifest["algorithms"]:
                    reader.reset()
                    request_hit_rate, byte_hit_rate = run_policy(
                        reader,
                        algorithm,
                        float(cache_size_ratio),
                        working_set_bytes=int(working_set_bytes),
                    )
                    windows = [
                        _run_window(
                            reader,
                            algorithm,
                            float(cache_size_ratio),
                            int(working_set_bytes),
                            start,
                            effective_window_size,
                            warmup_size,
                        )
                        for start in starts
                    ]
                    results.append(
                        {
                            "trace": trace["name"],
                            "role": trace.get("role"),
                            "workload": trace.get("workload"),
                            "algorithm": algorithm,
                            "cache_size_ratio": float(cache_size_ratio),
                            "cache_size_bytes": int(cache_size_ratio * working_set_bytes),
                            "request_count": request_count,
                            "working_set_objects": int(working_set_objects),
                            "working_set_bytes": int(working_set_bytes),
                            "request_hit_rate_pct": 100.0 * request_hit_rate,
                            "byte_hit_rate_pct": 100.0 * byte_hit_rate,
                            "window_size_requests": effective_window_size,
                            "window_warmup_requests": warmup_size,
                            "window_statistics": {
                                "request_hit_rate_pct": _summarize_windows(
                                    [
                                        float(window["request_hit_rate_pct"])
                                        for window in windows
                                    ],
                                    bootstrap_indices,
                                ),
                                "byte_hit_rate_pct": _summarize_windows(
                                    [
                                        float(window["byte_hit_rate_pct"])
                                        for window in windows
                                    ],
                                    bootstrap_indices,
                                ),
                            },
                            "windows": windows,
                        }
                    )

            trace_metadata.append(
                {
                    "name": trace["name"],
                    "role": trace.get("role"),
                    "workload": trace.get("workload"),
                    "uri": trace["uri"],
                    "trace_type": trace["trace_type"],
                    "sha256": source_sha256,
                    "request_count": request_count,
                    "working_set_objects": int(working_set_objects),
                    "working_set_bytes": int(working_set_bytes),
                }
            )
        finally:
            if temporary_directory is not None:
                temporary_directory.cleanup()

    _add_policy_gaps(results)
    policy_summaries = _build_policy_summaries(results)

    return {
        "schema_version": 2,
        "manifest_sha256": _sha256(manifest_path),
        "libcachesim_version": getattr(lcs, "__version__", "unknown"),
        "traces": trace_metadata,
        "cache_size_ratios": manifest["cache_size_ratios"],
        "algorithms": manifest["algorithms"],
        "policy_summaries": policy_summaries,
        "statistics": {
            "method": "percentile bootstrap over non-overlapping temporal windows",
            "window_size_requests": manifest["window_size_requests"],
            "window_warmup_requests": manifest["window_warmup_requests"],
            "max_windows_per_trace": manifest["max_windows"],
            "bootstrap_samples": manifest["bootstrap_samples"],
            "bootstrap_seed": manifest["bootstrap_seed"],
        },
        "results": results,
    }
