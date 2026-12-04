import asyncio
import math

import httpx

from scalerl.routing import OnlineTTFTRouter, PrefixAwarePolicy
from scalerl.vllm_proxy import (
    _SSETokenDetector,
    create_vllm_proxy_app,
    parse_replica_urls,
)


def test_proxy_routes_to_prefix_hit_replica_and_forwards_request():
    async def run_test():
        forwarded = []

        async def backend(request):
            forwarded.append(request)
            return httpx.Response(
                200,
                json={"id": "response", "choices": []},
            )

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        app = create_vllm_proxy_app(
            {"a": "http://replica-a", "b": "http://replica-b"},
            policy=PrefixAwarePolicy(),
            client=backend_client,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://router",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={
                    "X-ScaleRL-Prompt-Tokens": "10",
                    "X-ScaleRL-Prefix-Hits": '{"a": 2, "b": 8}',
                    "Authorization": "Bearer test-token",
                },
                json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
            )
        await backend_client.aclose()

        assert response.status_code == 200
        assert response.json()["id"] == "response"
        assert str(forwarded[0].url) == "http://replica-b/v1/chat/completions"
        assert forwarded[0].headers["authorization"] == "Bearer test-token"

    asyncio.run(run_test())


def test_proxy_observes_one_streaming_ttft_sample():
    async def run_test():
        router = OnlineTTFTRouter(
            min_samples_per_replica=1,
            exploration_rate=0,
        )

        async def backend(_request):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
                    b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        app = create_vllm_proxy_app(
            {"a": "http://replica-a"},
            policy=router,
            client=backend_client,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://router",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "test",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        await backend_client.aclose()

        assert response.status_code == 200
        assert b'"content":"hello"' in response.content
        assert len(router._observations["a"]) == 1
        assert math.isfinite(router._observations["a"][0][1])
        assert math.exp(router._observations["a"][0][1]) > 0

    asyncio.run(run_test())


def test_proxy_rejects_bad_prefix_telemetry_before_forwarding():
    async def run_test():
        async def backend(_request):
            raise AssertionError("invalid hints must not reach a replica")

        backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        app = create_vllm_proxy_app(
            {"a": "http://replica-a"},
            policy=PrefixAwarePolicy(),
            client=backend_client,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://router",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={
                    "X-ScaleRL-Prompt-Tokens": "4",
                    "X-ScaleRL-Prefix-Hits": '{"a": 5}',
                },
                json={"model": "test", "messages": []},
            )
        await backend_client.aclose()

        assert response.status_code == 400
        assert "cannot exceed prompt token count" in response.json()["detail"]

    asyncio.run(run_test())


def test_parse_replica_urls_validates_entries():
    assert parse_replica_urls("a=http://localhost:8001/, b=http://localhost:8002") == {
        "a": "http://localhost:8001",
        "b": "http://localhost:8002",
    }


def test_sse_detector_handles_utf8_split_across_chunks():
    detector = _SSETokenDetector()
    assert not detector.feed(b'data: {"choices":[{"delta":{"content":"caf\xc3')
    assert detector.feed(b'\xa9"}}]}\n\n')
    assert not detector.feed(b'data: [DONE]\n\n')
