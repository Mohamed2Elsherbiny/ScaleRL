"""Run cache-policy benchmarks against real traces with libCacheSim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scalerl.trace_benchmark import benchmark


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON trace benchmark manifest")
    parser.add_argument(
        "--output",
        default="artifacts/trace_benchmark_results.json",
        help="Path for machine-readable results",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results = benchmark(args.manifest)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {output_path}")
    for summary in results["policy_summaries"]:
        print(
            f"SUMMARY {summary['trace']} cache={summary['cache_size_ratio']:>6.1%} "
            f"best-request={summary['best_request_policy']} "
            f"({summary['best_request_hit_rate_pct']:.2f}%) "
            f"best-byte={summary['best_byte_policy']} "
            f"({summary['best_byte_hit_rate_pct']:.2f}%)"
        )
    for result in results["results"]:
        request_stats = result["window_statistics"]["request_hit_rate_pct"]
        confidence_interval = request_stats["window_mean_ci95_pct"]
        ci_text = (
            "n/a"
            if confidence_interval is None
            else f"[{confidence_interval[0]:.2f}, {confidence_interval[1]:.2f}]"
        )
        lru_gap = result["gap_from_lru_request_hit_pct"]
        lru_gap_text = "n/a" if lru_gap is None else f"{lru_gap:+6.2f}"
        print(
            f"{result['trace']:>30} {result['algorithm']:>10} "
            f"cache={result['cache_size_ratio']:>6.1%} "
            f"request-hit={result['request_hit_rate_pct']:>7.2f}% "
            f"byte-hit={result['byte_hit_rate_pct']:>7.2f}% "
            f"vs-LRU={lru_gap_text}pp "
            f"window-mean-95%CI={ci_text}"
        )


if __name__ == "__main__":
    main()
