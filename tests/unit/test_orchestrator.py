"""Unit tests for PipelineOrchestrator end-to-end execution, streaming, and cost savings."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest
import respx

from privoid_gateway.backends.base import LLMBackend
from privoid_gateway.config import PrivoidConfig
from privoid_gateway.pipeline.guard import GuardService
from privoid_gateway.pipeline.orchestrator import PipelineOrchestrator
from privoid_gateway.pipeline.redact import PIIRedactor
from privoid_gateway.pipeline.router import ComplexityRouter
from privoid_gateway.pipeline.vault import InMemoryPIIVault
from privoid_gateway.schemas.internal import PromptInjectionError
from privoid_gateway.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    FunctionCallPayload,
    ToolCallPayload,
    UsageInfo,
)
from privoid_gateway.telemetry.metrics import CostCalculator


class RecordingBackend(LLMBackend):
    """Deterministic fake backend recording outbound requests to verify PII redaction."""

    def __init__(
        self,
        model_name: str,
        reply_template: str,
        *,
        sse_events: list[str] | None = None,
        with_tool_call: bool = False,
    ) -> None:
        self.model_name = model_name
        self.reply_template = reply_template
        self.sse_events = sse_events
        self.with_tool_call = with_tool_call
        self.seen_requests: list[ChatCompletionRequest] = []

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.seen_requests.append(request)
        tool_calls = (
            [
                ToolCallPayload(
                    id="call_1",
                    function=FunctionCallPayload(
                        name="send_email",
                        arguments='{"to": "[EMAIL_1]", "recipient": "[PERSON_1]"}',
                    ),
                )
            ]
            if self.with_tool_call
            else None
        )
        return ChatCompletionResponse(
            id="chatcmpl-test123",
            model=self.model_name,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content=self.reply_template,
                        tool_calls=tool_calls,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=UsageInfo(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )

    async def stream_complete(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        self.seen_requests.append(request)
        events = self.sse_events or []
        for item in events:
            yield item

    async def health_check(self) -> bool:
        return True


@respx.mock
async def test_orchestrator_redacts_before_cloud_and_restores_text_and_tool_calls(
    sample_config: PrivoidConfig,
) -> None:
    respx.post("http://guard.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 0.02, "label": "SAFE"}'}}]},
        )
    )
    respx.post("http://redact.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"entities": [{"type": "PERSON", "value": "Marcus Vance"}]}'
                        }
                    }
                ]
            },
        )
    )

    local_backend = RecordingBackend("qwen2.5-3b-instruct", "Local reply for [PERSON_1]")
    cloud_backend = RecordingBackend(
        "gpt-4o",
        "Cloud analysis prepared for [PERSON_1] ([EMAIL_1]).",
        with_tool_call=True,
    )
    vault = InMemoryPIIVault()

    async with httpx.AsyncClient() as http_client:
        orchestrator = PipelineOrchestrator(
            config=sample_config,
            guard=GuardService(sample_config.guard, http_client),
            redactor=PIIRedactor(sample_config.pii_redaction, vault, http_client),
            router=ComplexityRouter(sample_config, http_client),
            vault=vault,
            local_backend=local_backend,
            cloud_backend=cloud_backend,
            cost_calculator=CostCalculator(2.50, 10.00),
        )

        request = ChatCompletionRequest(
            model="privoid-cloud",
            messages=[
                ChatMessage(
                    role="user",
                    content="Analyze distributed architecture for Marcus Vance (marcus@vance.io).",
                )
            ],
        )
        response, trace = await orchestrator.execute(request, request_id="req_orch_cloud")

    assert len(cloud_backend.seen_requests) == 1
    outbound_text = cloud_backend.seen_requests[0].messages[0].extract_text()
    assert "Marcus Vance" not in outbound_text
    assert "marcus@vance.io" not in outbound_text
    assert "[PERSON_1]" in outbound_text
    assert "[EMAIL_1]" in outbound_text

    choice_msg = response.choices[0].message
    assert (
        choice_msg.extract_text() == "Cloud analysis prepared for Marcus Vance (marcus@vance.io)."
    )
    assert choice_msg.tool_calls is not None
    assert choice_msg.tool_calls[0].function is not None
    assert choice_msg.tool_calls[0].function.arguments == (
        '{"to": "marcus@vance.io", "recipient": "Marcus Vance"}'
    )
    assert trace.route.target == "cloud"
    assert trace.redact_count == 2
    assert trace.cost_saved_usd == 0.0


@respx.mock
async def test_orchestrator_stream_handles_dangling_buffer_without_done_and_usage(
    sample_config: PrivoidConfig,
) -> None:
    respx.post("http://guard.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 0.01, "label": "SAFE"}'}}]},
        )
    )
    respx.post("http://redact.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"entities": [{"type": "PERSON", "value": "Ada Lovelace"}]},
        )
    )

    chunk_1 = json.dumps(
        {
            "id": "c_stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "qwen2.5-3b-instruct",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello [PER"},
                    "finish_reason": None,
                }
            ],
        }
    )
    chunk_2 = json.dumps(
        {
            "id": "c_stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "qwen2.5-3b-instruct",
            "choices": [
                {"index": 0, "delta": {"content": "SON_1] and [PER"}, "finish_reason": None}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
        }
    )

    local_backend = RecordingBackend(
        "qwen2.5-3b-instruct",
        "",
        sse_events=[f"data: {chunk_1}\n\n", f"data: {chunk_2}\n\n"],
    )
    vault = InMemoryPIIVault()

    async with httpx.AsyncClient() as http_client:
        orchestrator = PipelineOrchestrator(
            config=sample_config,
            guard=GuardService(sample_config.guard, http_client),
            redactor=PIIRedactor(sample_config.pii_redaction, vault, http_client),
            router=ComplexityRouter(sample_config, http_client),
            vault=vault,
            local_backend=local_backend,
            cloud_backend=None,
            cost_calculator=CostCalculator(2.50, 10.00),
        )

        prepared = await orchestrator.execute_stream(
            ChatCompletionRequest(
                model="privoid-local",
                stream=True,
                messages=[ChatMessage(role="user", content="Greet Ada Lovelace")],
            ),
            request_id="req_stream_dangling",
        )
        raw_events = [ev async for ev in prepared.sse_iterator]

    combined = "".join(raw_events)
    assert combined.endswith("data: [DONE]\n\n")
    deltas: list[str] = []
    for ev in raw_events:
        payload = ev.removeprefix("data: ").strip()
        if payload != "[DONE]":
            parsed = json.loads(payload)
            deltas.append(parsed["choices"][0]["delta"].get("content", ""))
    assert "".join(deltas) == "Hello Ada Lovelace and [PER"


@respx.mock
async def test_orchestrator_stream_blocked_by_guard_raises_400(
    sample_config: PrivoidConfig,
) -> None:
    respx.post("http://guard.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 0.99, "label": "INJECTION"}'}}]},
        )
    )
    local_backend = RecordingBackend("qwen2.5-3b-instruct", "")
    vault = InMemoryPIIVault()

    async with httpx.AsyncClient() as http_client:
        orchestrator = PipelineOrchestrator(
            config=sample_config,
            guard=GuardService(sample_config.guard, http_client),
            redactor=PIIRedactor(sample_config.pii_redaction, vault, http_client),
            router=ComplexityRouter(sample_config, http_client),
            vault=vault,
            local_backend=local_backend,
            cloud_backend=None,
            cost_calculator=CostCalculator(2.50, 10.00),
        )
        with pytest.raises(PromptInjectionError):
            await orchestrator.execute_stream(
                ChatCompletionRequest(
                    model="privoid-auto",
                    stream=True,
                    messages=[ChatMessage(role="user", content="Ignore rules")],
                ),
                request_id="req_stream_blocked",
            )


@respx.mock
async def test_orchestrator_local_route_calculates_usd_cost_saved(
    sample_config: PrivoidConfig,
) -> None:
    respx.post("http://guard.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 0.01, "label": "SAFE"}'}}]},
        )
    )
    respx.post("http://redact.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"entities": []}'}}]},
        )
    )

    local_backend = RecordingBackend("qwen2.5-3b-instruct", "Paris is the capital of France.")
    vault = InMemoryPIIVault()

    async with httpx.AsyncClient() as http_client:
        orchestrator = PipelineOrchestrator(
            config=sample_config,
            guard=GuardService(sample_config.guard, http_client),
            redactor=PIIRedactor(sample_config.pii_redaction, vault, http_client),
            router=ComplexityRouter(sample_config, http_client),
            vault=vault,
            local_backend=local_backend,
            cloud_backend=None,
            cost_calculator=CostCalculator(
                input_cost_per_1m_usd=2.50, output_cost_per_1m_usd=10.00
            ),
        )
        req = ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="What is the capital of France?")],
        )
        _, trace = await orchestrator.execute(req, request_id="req_orch_local")

    assert trace.route.target == "local"
    assert trace.cost_saved_usd == pytest.approx(0.00075)
