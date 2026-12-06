"""Abstract LLM backend interface and resilience primitives (circuit breaker & backoff)."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from privoid_gateway.schemas.internal import BackendUnavailableError
from privoid_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504, 529})


class CircuitBreaker:
    """Lightweight async-compatible circuit breaker for upstream LLM backends."""

    def __init__(
        self,
        *,
        name: str,
        failure_threshold: int = 5,
        reset_timeout_seconds: float = 30.0,
    ) -> None:
        self.name = name
        self._failure_threshold = max(1, failure_threshold)
        self._reset_timeout = max(1.0, reset_timeout_seconds)
        self._failure_count = 0
        self._opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        return (time.monotonic() - self._opened_at) < self._reset_timeout

    def ensure_closed(self) -> None:
        if self.is_open:
            raise BackendUnavailableError(
                message=f"Circuit breaker open for upstream backend '{self.name}'.",
                code="circuit_breaker_open",
            )

    def record_success(self) -> None:
        self._failure_count = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self._failure_threshold:
            self._opened_at = time.monotonic()


async def backoff_sleep(attempt: int, base_delay: float = 0.25, max_delay: float = 4.0) -> None:
    """Deterministic capped exponential backoff sleep."""
    delay = min(max_delay, base_delay * (2**attempt))
    await asyncio.sleep(delay)


class LLMBackend(ABC):
    """Unified async interface implemented by local and cloud inference backends."""

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Execute a non-streaming chat completion."""

    @abstractmethod
    def stream_complete(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        """Execute an SSE streaming chat completion yielding `data: ...\n\n` events."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True when the backend endpoint is reachable and healthy."""
