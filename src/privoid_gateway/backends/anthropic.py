"""Anthropic Messages API backend translating OpenAI chat & SSE formats bidirectionally."""

from __future__ import annotations

import json
import time
import uuid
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
from privoid_gateway.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    FunctionCallPayload,
    ToolCallPayload,
    UsageInfo,
)
from privoid_gateway.telemetry.logging import get_logger

logger = get_logger(__name__)

_ANTHROPIC_VERSION = "2023-06-01"
_STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


class AnthropicBackend(LLMBackend):
    """Translates OpenAI ChatCompletion requests/streams to Anthropic `/v1/messages`."""

    def __init__(
        self,
        *,
        name: str = "anthropic-cloud",
        base_url: str = "https://api.anthropic.com/v1",
        api_key: str = "",
        http_client: httpx.AsyncClient,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        circuit_breaker_threshold: int = 5,
        circuit_breaker_reset_seconds: float = 30.0,
    ) -> None:
        self.name = name
        normalized = base_url.rstrip("/")
        if normalized == "https://api.openai.com/v1":
            normalized = "https://api.anthropic.com/v1"
        self._base_url = normalized
        self._api_key = api_key
        self._client = http_client
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._breaker = CircuitBreaker(
            name=name,
            failure_threshold=circuit_breaker_threshold,
            reset_timeout_seconds=circuit_breaker_reset_seconds,
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }

    @staticmethod
    def build_anthropic_payload(
        request: ChatCompletionRequest,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Translate an OpenAI ChatCompletionRequest into an Anthropic Messages payload."""
        system_parts: list[str] = []
        anthropic_messages: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role in {"system", "developer"}:
                txt = msg.extract_text()
                if txt:
                    system_parts.append(txt)
                continue

            if msg.role in {"tool", "function"}:
                tool_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "toolu_unknown",
                    "content": msg.extract_text(),
                }
                if anthropic_messages and anthropic_messages[-1]["role"] == "user":
                    prev_content = anthropic_messages[-1]["content"]
                    if isinstance(prev_content, str):
                        anthropic_messages[-1]["content"] = [
                            {"type": "text", "text": prev_content},
                            tool_block,
                        ]
                    elif isinstance(prev_content, list):
                        prev_content.append(tool_block)
                else:
                    anthropic_messages.append({"role": "user", "content": [tool_block]})
                continue

            mapped_role = "assistant" if msg.role == "assistant" else "user"
            blocks: list[dict[str, Any]] = []
            text_val = msg.extract_text()
            if text_val:
                blocks.append({"type": "text", "text": text_val})

            if msg.role == "assistant" and msg.tool_calls:
                for tc in msg.tool_calls:
                    raw_args = (
                        tc.function.arguments if tc.function and tc.function.arguments else "{}"
                    )
                    try:
                        parsed_input = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_input = {"raw": raw_args}
                    fn_name = tc.function.name if tc.function and tc.function.name else "tool"
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id or f"toolu_{uuid.uuid4().hex[:12]}",
                            "name": fn_name,
                            "input": parsed_input,
                        }
                    )

            content_value: str | list[dict[str, Any]] = (
                blocks[0]["text"]
                if len(blocks) == 1 and blocks[0]["type"] == "text"
                else (blocks or "")
            )

            # Merge consecutive turns of the same role as required by Anthropic
            if anthropic_messages and anthropic_messages[-1]["role"] == mapped_role:
                prev = anthropic_messages[-1]["content"]
                if isinstance(prev, str) and isinstance(content_value, str):
                    anthropic_messages[-1]["content"] = f"{prev}\n\n{content_value}"
                else:
                    prev_list = (
                        [{"type": "text", "text": prev}] if isinstance(prev, str) else list(prev)
                    )
                    next_list = (
                        [{"type": "text", "text": content_value}]
                        if isinstance(content_value, str)
                        else list(content_value)
                    )
                    anthropic_messages[-1]["content"] = prev_list + next_list
            else:
                anthropic_messages.append({"role": mapped_role, "content": content_value})

        if not anthropic_messages:
            anthropic_messages.append({"role": "user", "content": "Hello"})

        max_tokens = request.max_completion_tokens or request.max_tokens or 2048
        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": max_tokens,
            "messages": anthropic_messages,
            "stream": stream,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = min(1.0, request.temperature)
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop:
            payload["stop_sequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if request.tools:
            anth_tools: list[dict[str, Any]] = []
            for tool in request.tools:
                fn = tool.get("function") if isinstance(tool, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    anth_tools.append(
                        {
                            "name": fn["name"],
                            "description": fn.get("description", ""),
                            "input_schema": fn.get(
                                "parameters", {"type": "object", "properties": {}}
                            ),
                        }
                    )
            if anth_tools:
                payload["tools"] = anth_tools

        return payload

    @staticmethod
    def parse_anthropic_response(
        body: dict[str, Any],
        fallback_model: str,
    ) -> ChatCompletionResponse:
        """Translate an Anthropic Messages response into an OpenAI ChatCompletionResponse."""
        content_blocks = body.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCallPayload] = []

        if isinstance(content_blocks, list):
            for idx, block in enumerate(content_blocks):
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_calls.append(
                        ToolCallPayload(
                            id=str(block.get("id") or f"call_{idx}"),
                            index=idx,
                            type="function",
                            function=FunctionCallPayload(
                                name=str(block.get("name") or "function"),
                                arguments=json.dumps(block.get("input") or {}),
                            ),
                        )
                    )

        raw_usage = body.get("usage")
        usage_raw: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        in_tok = int(usage_raw.get("input_tokens") or 0)
        out_tok = int(usage_raw.get("output_tokens") or 0)
        stop_reason = _STOP_REASON_MAP.get(str(body.get("stop_reason") or "end_turn"), "stop")

        assistant_msg = ChatMessage(
            role="assistant",
            content="".join(text_parts) if text_parts or not tool_calls else None,
            tool_calls=tool_calls or None,
        )

        return ChatCompletionResponse(
            id=str(body.get("id") or f"chatcmpl-{uuid.uuid4().hex[:20]}"),
            model=str(body.get("model") or fallback_model),
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=assistant_msg,
                    finish_reason=stop_reason,
                )
            ],
            usage=UsageInfo(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            ),
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self._breaker.ensure_closed()
        url = f"{self._base_url}/messages"
        payload = self.build_anthropic_payload(request, stream=False)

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
                if resp.status_code >= 500 or resp.status_code in {429, 529}:
                    self._breaker.record_failure()
                    raise BackendUnavailableError(
                        message=f"Anthropic backend returned HTTP {resp.status_code}.",
                        code=f"anthropic_http_{resp.status_code}",
                    )
                if resp.status_code >= 400:
                    raise PrivoidError(
                        message=f"Anthropic backend rejected request (HTTP {resp.status_code}).",
                        status_code=resp.status_code,
                        error_type="upstream_request_error",
                        code=f"anthropic_http_{resp.status_code}",
                    )

                self._breaker.record_success()
                return self.parse_anthropic_response(resp.json(), fallback_model=request.model)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await backoff_sleep(attempt)
                    continue
                self._breaker.record_failure()
                logger.error(
                    "anthropic_backend_transport_error",
                    backend=self.name,
                    error_type=type(exc).__name__,
                )
                raise BackendUnavailableError(
                    message="Anthropic backend timed out or is unreachable.",
                    code="anthropic_unreachable",
                ) from exc

        self._breaker.record_failure()
        raise BackendUnavailableError(
            message="Anthropic backend failed after retries.",
            code="anthropic_retries_exhausted",
        ) from last_exc

    async def stream_complete(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        self._breaker.ensure_closed()
        url = f"{self._base_url}/messages"
        payload = self.build_anthropic_payload(request, stream=True)
        stream_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        created = int(time.time())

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
                    if resp.status_code >= 500 or resp.status_code in {429, 529}:
                        await resp.aread()
                        self._breaker.record_failure()
                        raise BackendUnavailableError(
                            message=f"Anthropic backend returned HTTP {resp.status_code}.",
                            code=f"anthropic_http_{resp.status_code}",
                        )
                    if resp.status_code >= 400:
                        await resp.aread()
                        raise PrivoidError(
                            message=(
                                f"Anthropic backend rejected stream request "
                                f"(HTTP {resp.status_code})."
                            ),
                            status_code=resp.status_code,
                            error_type="upstream_request_error",
                            code=f"anthropic_http_{resp.status_code}",
                        )

                    self._breaker.record_success()
                    input_tokens = 0
                    output_tokens = 0
                    model_name = request.model

                    async for raw_line in resp.aiter_lines():
                        stripped = raw_line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue

                        etype = event.get("type")
                        if etype == "message_start":
                            msg_meta = event.get("message")
                            if isinstance(msg_meta, dict):
                                stream_id = str(msg_meta.get("id") or stream_id)
                                model_name = str(msg_meta.get("model") or model_name)
                                u = msg_meta.get("usage")
                                if isinstance(u, dict):
                                    input_tokens = int(u.get("input_tokens") or 0)
                            yield self._encode_chunk(
                                stream_id=stream_id,
                                created=created,
                                model=model_name,
                                delta={"role": "assistant", "content": ""},
                            )
                        elif etype == "content_block_delta":
                            delta_obj = event.get("delta")
                            is_text_delta = (
                                isinstance(delta_obj, dict)
                                and delta_obj.get("type") == "text_delta"
                            )
                            if is_text_delta and isinstance(delta_obj, dict):
                                text_piece = str(delta_obj.get("text") or "")
                                if text_piece:
                                    yield self._encode_chunk(
                                        stream_id=stream_id,
                                        created=created,
                                        model=model_name,
                                        delta={"content": text_piece},
                                    )
                        elif etype == "message_delta":
                            delta_meta = event.get("delta")
                            u_delta = event.get("usage")
                            if isinstance(u_delta, dict):
                                output_tokens = int(u_delta.get("output_tokens") or output_tokens)
                            stop_raw = (
                                str(delta_meta.get("stop_reason") or "end_turn")
                                if isinstance(delta_meta, dict)
                                else "end_turn"
                            )
                            finish = _STOP_REASON_MAP.get(stop_raw, "stop")
                            yield self._encode_chunk(
                                stream_id=stream_id,
                                created=created,
                                model=model_name,
                                delta={},
                                finish_reason=finish,
                                usage={
                                    "prompt_tokens": input_tokens,
                                    "completion_tokens": output_tokens,
                                    "total_tokens": input_tokens + output_tokens,
                                },
                            )

                    yield "data: [DONE]\n\n"
                    return
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await backoff_sleep(attempt)
                    continue
                self._breaker.record_failure()
                raise BackendUnavailableError(
                    message="Anthropic streaming backend timed out or disconnected.",
                    code="anthropic_stream_unreachable",
                ) from exc

        self._breaker.record_failure()
        raise BackendUnavailableError(
            message="Anthropic streaming backend failed after retries.",
            code="anthropic_retries_exhausted",
        ) from last_exc

    async def health_check(self) -> bool:
        return bool(self._api_key)

    @staticmethod
    def _encode_chunk(
        *,
        stream_id: str,
        created: int,
        model: str,
        delta: dict[str, Any],
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> str:
        chunk: dict[str, Any] = {
            "id": stream_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if usage is not None:
            chunk["usage"] = usage
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
