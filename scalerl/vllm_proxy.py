"""Small OpenAI-compatible chat-completions proxy for vLLM replicas."""

from __future__ import annotations

import codecs
import json
import math
import time
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from scalerl.routing import (
    InferenceRequest,
    OnlineTTFTRouter,
    ReplicaState,
    RoutingPolicy,
)

_REQUEST_HEADERS = {
    "accept",
    "authorization",
    "content-type",
    "openai-organization",
    "openai-project",
    "user-agent",
    "x-request-id",
}
_RESPONSE_HEADERS = {"cache-control", "content-type", "x-request-id"}


def _prompt_text(body: Mapping[str, object]) -> str:
    parts: list[str] = []
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        parts.append(prompt)
    elif isinstance(prompt, list):
        parts.extend(item for item in prompt if isinstance(item, str))
    return "\n".join(parts)


def _prompt_token_count(body: Mapping[str, object], header_value: str | None) -> int:
    if header_value is not None:
        try:
            prompt_tokens = int(header_value)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="X-ScaleRL-Prompt-Tokens must be a positive integer",
            ) from exc
        if prompt_tokens < 1:
            raise HTTPException(
                status_code=400,
                detail="X-ScaleRL-Prompt-Tokens must be a positive integer",
            )
        return prompt_tokens
    return max(1, math.ceil(len(_prompt_text(body)) / 4))


def _prefix_hits(
    header_value: str | None,
    replica_ids: set[str],
    prompt_tokens: int,
) -> dict[str, int]:
    if header_value is None:
        return {}
    try:
        raw_hits = json.loads(header_value)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="X-ScaleRL-Prefix-Hits must be a JSON object of replica ID to token count",
        ) from exc
    if not isinstance(raw_hits, dict):
        raise HTTPException(
            status_code=400,
            detail="X-ScaleRL-Prefix-Hits must be a JSON object of replica ID to token count",
        )
    hits: dict[str, int] = {}
    for replica_id, count in raw_hits.items():
        if replica_id not in replica_ids:
            raise HTTPException(status_code=400, detail="Unknown replica in prefix hints")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise HTTPException(
                status_code=400,
                detail="Prefix-hit token counts must be non-negative integers",
            )
        if count > prompt_tokens:
            raise HTTPException(
                status_code=400,
                detail="Prefix-hit token count cannot exceed prompt token count",
            )
        hits[replica_id] = count
    return hits


def _contains_generated_token(event_data: str) -> bool:
    if event_data == "[DONE]":
        return False
    try:
        event = json.loads(event_data)
    except json.JSONDecodeError:
        return False
    if not isinstance(event, dict):
        return False
    choices = event.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if any(delta.get(key) for key in ("content", "tool_calls", "function_call")):
            return True
    return False


class _SSETokenDetector:
    def __init__(self) -> None:
        self._pending = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self.found_token = False

    def feed(self, chunk: bytes) -> bool:
        if self.found_token:
            return False
        self._pending += self._decoder.decode(chunk)
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            line = line.rstrip("\r")
            if line.startswith("data:") and _contains_generated_token(line[5:].strip()):
                self.found_token = True
                return True
        return False


def create_vllm_proxy_app(
    replica_urls: Mapping[str, str],
    *,
    policy: RoutingPolicy | None = None,
    client: httpx.AsyncClient | None = None,
    request_timeout_seconds: float = 600.0,
) -> FastAPI:
    """Create a proxy app; injected clients remain owned by the caller."""
    if not replica_urls or any(not replica_id or not url for replica_id, url in replica_urls.items()):
        raise ValueError("At least one replica ID and URL are required")
    if request_timeout_seconds <= 0:
        raise ValueError("request_timeout_seconds must be positive")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        if app.state.client is None:
            app.state.client = httpx.AsyncClient(timeout=request_timeout_seconds)
        try:
            yield
        finally:
            if app.state.owns_client and app.state.client is not None:
                await app.state.client.aclose()

    app = FastAPI(title="ScaleRL vLLM Router", lifespan=lifespan)
    app.state.replica_urls = dict(replica_urls)
    app.state.in_flight = {replica_id: 0 for replica_id in replica_urls}
    app.state.policy = policy if policy is not None else OnlineTTFTRouter()
    app.state.client = client
    app.state.owns_client = client is None

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "replicas": {
                replica_id: {"in_flight": count}
                for replica_id, count in app.state.in_flight.items()
            },
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise HTTPException(status_code=400, detail="stream must be a boolean")

        prompt_tokens = _prompt_token_count(
            body,
            request.headers.get("x-scalerl-prompt-tokens"),
        )
        prefix_hits = _prefix_hits(
            request.headers.get("x-scalerl-prefix-hits"),
            set(app.state.replica_urls),
            prompt_tokens,
        )
        states = [
            ReplicaState(
                replica_id=replica_id,
                queue_depth=app.state.in_flight[replica_id],
                prefix_hit_tokens=prefix_hits.get(replica_id, 0),
            )
            for replica_id in app.state.replica_urls
        ]
        inference_request = InferenceRequest(prompt_tokens=prompt_tokens)
        replica_id = app.state.policy.select(inference_request, states)
        replica_state = next(state for state in states if state.replica_id == replica_id)
        app.state.in_flight[replica_id] += 1
        request_started = time.perf_counter()

        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() in _REQUEST_HEADERS
        }
        upstream_request = app.state.client.build_request(
            "POST",
            f"{app.state.replica_urls[replica_id].rstrip('/')}/v1/chat/completions",
            headers=headers,
            json=body,
        )
        try:
            upstream = await app.state.client.send(
                upstream_request,
                stream=stream,
            )
        except httpx.RequestError as exc:
            app.state.in_flight[replica_id] -= 1
            raise HTTPException(
                status_code=502,
                detail=f"Could not reach inference replica {replica_id}",
            ) from exc

        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() in _RESPONSE_HEADERS
        }
        if upstream.status_code >= 400:
            try:
                content = await upstream.aread()
            finally:
                await upstream.aclose()
                app.state.in_flight[replica_id] -= 1
            return Response(
                content=content,
                status_code=upstream.status_code,
                headers=response_headers,
            )

        if not stream:
            try:
                content = await upstream.aread()
            finally:
                await upstream.aclose()
                app.state.in_flight[replica_id] -= 1
            return Response(
                content=content,
                status_code=upstream.status_code,
                headers=response_headers,
            )

        detector = _SSETokenDetector()

        async def stream_body() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    if detector.feed(chunk) and isinstance(
                        app.state.policy,
                        OnlineTTFTRouter,
                    ):
                        app.state.policy.observe(
                            inference_request,
                            replica_state,
                            (time.perf_counter() - request_started) * 1000.0,
                        )
                    yield chunk
            finally:
                await upstream.aclose()
                app.state.in_flight[replica_id] -= 1

        return StreamingResponse(
            stream_body(),
            status_code=upstream.status_code,
            headers=response_headers,
        )

    return app


def parse_replica_urls(value: str) -> dict[str, str]:
    """Parse comma-separated ``replica-id=http://host:port`` entries."""
    replicas: dict[str, str] = {}
    for entry in value.split(","):
        replica_id, separator, url = entry.strip().partition("=")
        if not separator or not replica_id or not url:
            raise ValueError("Replicas must be comma-separated replica-id=URL entries")
        if replica_id in replicas:
            raise ValueError(f"Duplicate replica ID: {replica_id}")
        replicas[replica_id] = url.rstrip("/")
    if not replicas:
        raise ValueError("At least one replica URL is required")
    return replicas
