"""OpenAI-compatible LLM backend (supports llama-server, vLLM, OpenAI, and Gemini compat)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from privoid_gateway.backends.base import (
    RETRYABLE_STATUS_CODES,
    CircuitBreaker,
    LLMBackend,
    backoff_sleep,
)
from privoid_gateway.schemas.internal import BackendUnavailableError, PrivoidError
from privoid_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from privoid_gateway.telemetry.logging import get_logger

logger = get_logger(__name__)


class OpenAICompatBackend(LLMBackend):
    """Async client for any OpenAI `/v1/chat/completions`-compatible inference backend."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        http_client: httpx.AsyncClient,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        enable_retries: bool = True,
        cache_prompt: bool = False,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_reset_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = http_client
        self._timeout = timeout_seconds
        self._max_retries = max_retries if enable_retries else 0
        self._cache_prompt = cache_prompt
        self._breaker = CircuitBreaker(
            name=name,
            failure_threshold=circuit_breaker_threshold,
            reset_timeout_seconds=circuit_breaker_reset_seconds,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _serialize_request(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["stream"] = stream
        if self._cache_prompt:
            payload.setdefault("cache_prompt", True)
        return payload

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self._breaker.ensure_closed()
        url = f"{self._base_url}/chat/completions"
        payload = self._serialize_request(request, stream=False)

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self._timeout,
                )
                if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                    await backoff_sleep(attempt)
                    continue
                if resp.status_code >= 500 or resp.status_code == 429:
                    self._breaker.record_failure()
                    raise BackendUnavailableError(
                        message=(
                            f"Upstream backend '{self.name}' returned HTTP {resp.status_code}."
                        ),
                        code=f"upstream_http_{resp.status_code}",
                    )
                if resp.status_code >= 400:
                    raise PrivoidError(
                        message=(
                            f"Upstream backend '{self.name}' rejected request "
                            f"(HTTP {resp.status_code})."
                        ),
                        status_code=resp.status_code,
                        error_type="upstream_request_error",
                        code=f"upstream_http_{resp.status_code}",
                    )

                self._breaker.record_success()
                return ChatCompletionResponse.model_validate(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await backoff_sleep(attempt)
                    continue
                self._breaker.record_failure()
                logger.error(
                    "openai_compat_backend_transport_error",
                    backend=self.name,
                    error_type=type(exc).__name__,
                )
                raise BackendUnavailableError(
                    message=f"Upstream backend '{self.name}' timed out or is unreachable.",
                    code="upstream_unreachable",
                ) from exc

        self._breaker.record_failure()
        raise BackendUnavailableError(
            message=f"Upstream backend '{self.name}' failed after retries.",
            code="upstream_retries_exhausted",
        ) from last_exc

    async def stream_complete(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        self._breaker.ensure_closed()
        url = f"{self._base_url}/chat/completions"
        payload = self._serialize_request(request, stream=True)

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._client.stream(
                    "POST",
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self._timeout,
                ) as resp:
                    if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                        await resp.aread()
                        await backoff_sleep(attempt)
                        continue
                    if resp.status_code >= 500 or resp.status_code == 429:
                        await resp.aread()
                        self._breaker.record_failure()
                        raise BackendUnavailableError(
                            message=(
                                f"Upstream backend '{self.name}' returned HTTP {resp.status_code}."
                            ),
                            code=f"upstream_http_{resp.status_code}",
                        )
                    if resp.status_code >= 400:
                        await resp.aread()
                        raise PrivoidError(
                            message=(
                                f"Upstream backend '{self.name}' rejected stream request "
                                f"(HTTP {resp.status_code})."
                            ),
                            status_code=resp.status_code,
                            error_type="upstream_request_error",
                            code=f"upstream_http_{resp.status_code}",
                        )

                    self._breaker.record_success()
                    async for line in resp.aiter_lines():
                        stripped = line.strip()
                        if not stripped:
                            continue
                        if stripped.startswith("data:"):
                            yield f"{stripped}\n\n"
                    return
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await backoff_sleep(attempt)
                    continue
                self._breaker.record_failure()
                raise BackendUnavailableError(
                    message=f"Streaming backend '{self.name}' timed out or disconnected.",
                    code="upstream_stream_unreachable",
                ) from exc

        self._breaker.record_failure()
        raise BackendUnavailableError(
            message=f"Streaming backend '{self.name}' failed after retries.",
            code="upstream_retries_exhausted",
        ) from last_exc

    async def health_check(self) -> bool:
        root_base = self._base_url.removesuffix("/v1")
        try:
            health_resp = await self._client.get(f"{root_base}/health", timeout=1.5)
            if health_resp.status_code == 200:
                return True
            models_resp = await self._client.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=1.5,
            )
            return models_resp.status_code == 200
        except httpx.HTTPError:
            return False
