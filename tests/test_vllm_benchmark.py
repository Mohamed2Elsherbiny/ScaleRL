import asyncio

import httpx

from benchmark_vllm import run_benchmark, run_policy_comparison


def test_vllm_benchmark_reports_streaming_ttft_and_throughput():
    async def run_test():
        requests_seen = 0

        async def backend(request):
            nonlocal requests_seen
            requests_seen += 1
            assert request.url.path == "/v1/chat/completions"
            assert request.headers["x-scalerl-prompt-tokens"]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        result = await run_benchmark(
            router_url="http://router",
            model="local-model",
            prompts=["A prompt long enough to estimate several prompt tokens."],
            requests_count=3,
            concurrency=2,
            max_tokens=8,
            policy_label="least-queue",
            client=client,
        )
        await client.aclose()

        assert requests_seen == 3
        assert result["successful_streams_with_ttft"] == 3
        assert result["status_counts"] == {"200": 3}
        assert result["ttft_ms"]["p95"] > 0
        assert result["successful_request_throughput_rps"] > 0

    asyncio.run(run_test())


def test_vllm_benchmark_counts_http_failures_without_fake_ttft():
    async def run_test():
        async def backend(_request):
            return httpx.Response(503)

        client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        result = await run_benchmark(
            router_url="http://router",
            model="local-model",
            prompts=["A prompt long enough to estimate several prompt tokens."],
            requests_count=2,
            concurrency=1,
            max_tokens=8,
            policy_label="round-robin",
            client=client,
        )
        await client.aclose()

        assert result["successful_streams_with_ttft"] == 0
        assert result["status_counts"] == {"503": 2}
        assert result["ttft_ms"] == {"p50": None, "p95": None, "p99": None}

    asyncio.run(run_test())


def test_policy_comparison_runs_all_policies_against_same_mock_backends():
    async def run_test():
        seen_hosts = []

        async def backend(request):
            seen_hosts.append(request.url.host)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        result = await run_policy_comparison(
            replica_urls={
                "a": "http://replica-a",
                "b": "http://replica-b",
            },
            model="local-model",
            prompts=["A prompt long enough to estimate several prompt tokens."],
            requests_count=2,
            concurrency=1,
            max_tokens=8,
            repeats=2,
            seed=42,
            client=client,
        )
        await client.aclose()

        assert len(result["runs"]) == 8
        assert set(result["summary"]) == {
            "least-queue",
            "round-robin",
            "prefix-aware",
            "online",
        }
        assert all(summary["runs"] == 2 for summary in result["summary"].values())
        assert len(seen_hosts) == 16

    asyncio.run(run_test())
