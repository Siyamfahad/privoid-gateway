"""End-to-end 4-stage pipeline orchestrator: Guard -> Redact -> Route -> Infer -> Restore."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from privoid_gateway.backends.base import LLMBackend
from privoid_gateway.config import PrivoidConfig
from privoid_gateway.pipeline.guard import GuardService
from privoid_gateway.pipeline.redact import PIIRedactor, StreamRestorer, restore_text
from privoid_gateway.pipeline.router import ComplexityRouter
from privoid_gateway.pipeline.vault import AbstractPIIVault
from privoid_gateway.schemas.internal import (
    BackendUnavailableError,
    GuardResult,
    PipelineTrace,
    PrivoidError,
    RedactResult,
    RouteDecision,
)
from privoid_gateway.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from privoid_gateway.telemetry.logging import get_logger
from privoid_gateway.telemetry.metrics import (
    CostCalculator,
    estimate_tokens,
    record_cost_saved,
    record_pii_redacted,
    record_request,
    record_stage_duration,
    record_tokens,
)

logger = get_logger(__name__)


@dataclass
class PreparedStreamExecution:
    """Holds pre-flight trace metadata and an initialized SSE async generator."""

    trace: PipelineTrace
    sse_iterator: AsyncIterator[str]


class PipelineOrchestrator:
    """Executes the 4-stage Privoid request pipeline for both JSON and SSE responses."""

    def __init__(
        self,
        *,
        config: PrivoidConfig,
        guard: GuardService,
        redactor: PIIRedactor,
        router: ComplexityRouter,
        vault: AbstractPIIVault,
        local_backend: LLMBackend,
        cloud_backend: LLMBackend | None,
        cost_calculator: CostCalculator,
    ) -> None:
        self._config = config
        self._guard = guard
        self._redactor = redactor
        self._router = router
        self._vault = vault
        self._local_backend = local_backend
        self._cloud_backend = cloud_backend
        self._cost_calculator = cost_calculator

    async def execute(
        self,
        request: ChatCompletionRequest,
        request_id: str | None = None,
    ) -> tuple[ChatCompletionResponse, PipelineTrace]:
        """Run Guard -> Redact -> Route -> Backend.complete -> Un-Redact."""
        req_id = request_id or f"req_{uuid.uuid4().hex[:20]}"
        pipeline_started = time.perf_counter()

        try:
            # Stages 1 & 2 run concurrently: Guard (GPU) + Redact (CPU ONNX / Redact server)
            guard_result, redact_result, mapping = await self._run_guard_and_redact(
                request, request_id=req_id
            )
            redacted_request = request.model_copy(update={"messages": redact_result.messages})

            # Stage 3: Smart Cost Router
            route_decision = await self._router.route(redacted_request, request_id=req_id)
            backend = self._select_backend(route_decision)
            upstream_request = redacted_request.model_copy(
                update={"model": route_decision.model_used, "stream": False}
            )
            pre_inference_ms = (time.perf_counter() - pipeline_started) * 1000.0

            # Stage 4a: Upstream LLM Inference
            infer_started = time.perf_counter()
            raw_response = await backend.complete(upstream_request)
            infer_elapsed = time.perf_counter() - infer_started
            record_stage_duration("inference", infer_elapsed)

            # Stage 4b: Reversible Un-Redaction + Cost Telemetry
            restore_started = time.perf_counter()
            if not mapping and redact_result.redacted_count > 0:
                mapping = await self._vault.retrieve(req_id)
            restored_response = self._restore_completion_response(raw_response, mapping)
            restore_ms = (time.perf_counter() - restore_started) * 1000.0

            prompt_tokens = restored_response.usage.prompt_tokens or estimate_tokens(
                "\n".join(m.extract_text() for m in redact_result.messages)
            )
            completion_tokens = restored_response.usage.completion_tokens or estimate_tokens(
                "\n".join(c.message.extract_text() for c in restored_response.choices)
            )
            if restored_response.usage.total_tokens == 0:
                restored_response.usage.prompt_tokens = prompt_tokens
                restored_response.usage.completion_tokens = completion_tokens
                restored_response.usage.total_tokens = prompt_tokens + completion_tokens

            cost_saved = 0.0
            if route_decision.target == "local":
                cost_saved = self._cost_calculator.calculate_frontier_cost_usd(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                record_cost_saved(cost_saved)

            record_tokens(route_decision.target, prompt_tokens, completion_tokens)
            record_request(
                route=route_decision.target,
                status="200",
                model=route_decision.model_used,
            )

            overhead_ms = round(pre_inference_ms + restore_ms, 2)
            infer_ms = round(infer_elapsed * 1000.0, 2)
            trace = PipelineTrace(
                request_id=req_id,
                guard=guard_result,
                redact_count=redact_result.redacted_count,
                entity_counts=redact_result.entity_counts,
                route=route_decision,
                overhead_ms=overhead_ms,
                stage_timings_ms={
                    "guard": round(guard_result.latency_ms, 2),
                    "redact": round(redact_result.latency_ms, 2),
                    "route": round(route_decision.latency_ms, 2),
                    "inference": infer_ms,
                    "restore": round(restore_ms, 2),
                },
                cost_saved_usd=cost_saved,
            )

            logger.info(
                "chat_completion_succeeded",
                request_id=req_id,
                stream=False,
                route=route_decision.target,
                model_used=route_decision.model_used,
                guard_score=guard_result.score,
                pii_redacted=redact_result.redacted_count,
                overhead_ms=overhead_ms,
                inference_ms=round(infer_elapsed * 1000.0, 2),
                cost_saved_usd=cost_saved,
            )
            return restored_response, trace

        except PrivoidError as exc:
            record_request(
                route="blocked",
                status=str(exc.status_code),
                model=request.model,
            )
            raise

    async def execute_stream(
        self,
        request: ChatCompletionRequest,
        request_id: str | None = None,
    ) -> PreparedStreamExecution:
        """Run Guard -> Redact -> Route, prime backend SSE stream, and wrap with StreamRestorer."""
        req_id = request_id or f"req_{uuid.uuid4().hex[:20]}"
        pipeline_started = time.perf_counter()

        try:
            guard_result, redact_result, mapping = await self._run_guard_and_redact(
                request, request_id=req_id
            )
            redacted_request = request.model_copy(update={"messages": redact_result.messages})
            route_decision = await self._router.route(redacted_request, request_id=req_id)
            backend = self._select_backend(route_decision)

            upstream_request = redacted_request.model_copy(
                update={"model": route_decision.model_used, "stream": True}
            )
            overhead_ms = round((time.perf_counter() - pipeline_started) * 1000.0, 2)

            prompt_tokens_est = estimate_tokens(
                "\n".join(m.extract_text() for m in redact_result.messages)
            )
            initial_cost_saved = (
                self._cost_calculator.calculate_frontier_cost_usd(
                    prompt_tokens=prompt_tokens_est,
                    completion_tokens=0,
                )
                if route_decision.target == "local"
                else 0.0
            )

            # Prime first upstream chunk so connection/503 errors raise HTTP 503 cleanly
            infer_started = time.perf_counter()
            upstream_iter = backend.stream_complete(upstream_request).__aiter__()
            try:
                first_raw_event = await upstream_iter.__anext__()
            except StopAsyncIteration:
                first_raw_event = None

            trace = PipelineTrace(
                request_id=req_id,
                guard=guard_result,
                redact_count=redact_result.redacted_count,
                entity_counts=redact_result.entity_counts,
                route=route_decision,
                overhead_ms=overhead_ms,
                stage_timings_ms={
                    "guard": round(guard_result.latency_ms, 2),
                    "redact": round(redact_result.latency_ms, 2),
                    "route": round(route_decision.latency_ms, 2),
                },
                cost_saved_usd=initial_cost_saved,
            )

            sse_generator = self._restoring_sse_stream(
                request_id=req_id,
                first_event=first_raw_event,
                upstream_iter=upstream_iter,
                mapping=mapping,
                route_decision=route_decision,
                prompt_tokens_est=prompt_tokens_est,
                infer_started=infer_started,
                guard_score=guard_result.score,
                redact_count=redact_result.redacted_count,
                overhead_ms=overhead_ms,
            )
            return PreparedStreamExecution(trace=trace, sse_iterator=sse_generator)

        except PrivoidError as exc:
            record_request(
                route="blocked",
                status=str(exc.status_code),
                model=request.model,
            )
            raise

    async def _restoring_sse_stream(
        self,
        *,
        request_id: str,
        first_event: str | None,
        upstream_iter: AsyncIterator[str],
        mapping: dict[str, str],
        route_decision: RouteDecision,
        prompt_tokens_est: int,
        infer_started: float,
        guard_score: float,
        redact_count: int,
        overhead_ms: float,
    ) -> AsyncIterator[str]:
        restorer = StreamRestorer(
            mapping=mapping,
            max_placeholder_length=self._config.pii_redaction.max_placeholder_length,
        )
        last_chunk_template: dict[str, object] | None = None
        emitted_text_parts: list[str] = []
        usage_prompt = 0
        usage_completion = 0
        saw_done = False

        async def _all_events() -> AsyncIterator[str]:
            if first_event is not None:
                yield first_event
            async for item in upstream_iter:
                yield item

        try:
            async for raw_sse in _all_events():
                for line in raw_sse.splitlines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data_str = stripped[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        flushed = restorer.flush()
                        if flushed:
                            emitted_text_parts.append(flushed)
                            yield self._format_delta_sse(
                                last_chunk_template, flushed, route_decision
                            )
                        yield "data: [DONE]\n\n"
                        continue

                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        yield f"data: {data_str}\n\n"
                        continue

                    if not isinstance(chunk_obj, dict):
                        yield f"data: {data_str}\n\n"
                        continue

                    last_chunk_template = chunk_obj
                    usage_obj = chunk_obj.get("usage")
                    if isinstance(usage_obj, dict):
                        usage_prompt = int(usage_obj.get("prompt_tokens") or usage_prompt)
                        usage_completion = int(
                            usage_obj.get("completion_tokens") or usage_completion
                        )

                    choices = chunk_obj.get("choices")
                    if isinstance(choices, list) and choices:
                        first_choice = choices[0]
                        if isinstance(first_choice, dict):
                            delta = first_choice.get("delta")
                            finish_reason = first_choice.get("finish_reason")
                            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                                safe_text = restorer.feed(delta["content"])
                                if finish_reason is not None:
                                    safe_text += restorer.flush()
                                delta["content"] = safe_text
                                if safe_text:
                                    emitted_text_parts.append(safe_text)
                                # Skip empty buffered chunks unless role/finish_reason present
                                if (
                                    safe_text == ""
                                    and finish_reason is None
                                    and delta.get("role") is None
                                    and not delta.get("tool_calls")
                                ):
                                    continue
                            elif finish_reason is not None:
                                tail = restorer.flush()
                                if tail:
                                    emitted_text_parts.append(tail)
                                    if isinstance(delta, dict):
                                        delta["content"] = tail

                    yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n"

            if not saw_done:
                flushed_end = restorer.flush()
                if flushed_end:
                    emitted_text_parts.append(flushed_end)
                    yield self._format_delta_sse(last_chunk_template, flushed_end, route_decision)
                yield "data: [DONE]\n\n"
        finally:
            infer_elapsed = time.perf_counter() - infer_started
            record_stage_duration("inference", infer_elapsed)

            final_prompt_tokens = usage_prompt or prompt_tokens_est
            final_completion_tokens = usage_completion or estimate_tokens(
                "".join(emitted_text_parts)
            )
            cost_saved = 0.0
            if route_decision.target == "local":
                cost_saved = self._cost_calculator.calculate_frontier_cost_usd(
                    prompt_tokens=final_prompt_tokens,
                    completion_tokens=final_completion_tokens,
                )
                record_cost_saved(cost_saved)

            record_tokens(route_decision.target, final_prompt_tokens, final_completion_tokens)
            record_request(
                route=route_decision.target,
                status="200",
                model=route_decision.model_used,
            )
            logger.info(
                "chat_completion_stream_completed",
                request_id=request_id,
                stream=True,
                route=route_decision.target,
                model_used=route_decision.model_used,
                guard_score=guard_score,
                pii_redacted=redact_count,
                overhead_ms=overhead_ms,
                inference_ms=round(infer_elapsed * 1000.0, 2),
                cost_saved_usd=cost_saved,
            )

    def _select_backend(self, decision: RouteDecision) -> LLMBackend:
        if decision.target == "local":
            return self._local_backend
        if self._config.gateway.mode == "local_only" or self._cloud_backend is None:
            raise BackendUnavailableError(
                message="Cloud frontier backend is not configured or disabled.",
                code="cloud_backend_unavailable",
            )
        return self._cloud_backend

    async def _run_guard_and_redact(
        self,
        request: ChatCompletionRequest,
        *,
        request_id: str,
    ) -> tuple[GuardResult, RedactResult, dict[str, str]]:
        """Execute Security Gate and PII Redaction concurrently via asyncio.gather."""
        guard_task = asyncio.create_task(
            self._guard.inspect(request.messages, request_id=request_id)
        )
        redact_task = asyncio.create_task(
            self._redactor.redact_with_mapping(request.messages, request_id=request_id)
        )
        try:
            guard_result, (redact_result, mapping) = await asyncio.gather(guard_task, redact_task)
        except Exception:
            for task in (guard_task, redact_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(guard_task, redact_task, return_exceptions=True)
            raise

        if mapping:
            await self._vault.store(
                request_id=request_id,
                mapping=mapping,
                ttl_seconds=self._config.vault.ttl_seconds,
            )
            record_pii_redacted(redact_result.entity_counts)

        return guard_result, redact_result, mapping

    @staticmethod
    def _restore_completion_response(
        response: ChatCompletionResponse,
        mapping: dict[str, str],
    ) -> ChatCompletionResponse:
        if not mapping:
            return response
        restored_choices = []
        for choice in response.choices:
            restored_msg = choice.message.with_replaced_text(lambda txt: restore_text(txt, mapping))
            # Also restore any placeholders inside tool_calls arguments
            if restored_msg.tool_calls:
                updated_calls = []
                for tc in restored_msg.tool_calls:
                    if tc.function and tc.function.arguments:
                        restored_args = restore_text(tc.function.arguments, mapping)
                        updated_fn = tc.function.model_copy(update={"arguments": restored_args})
                        updated_calls.append(tc.model_copy(update={"function": updated_fn}))
                    else:
                        updated_calls.append(tc)
                restored_msg = restored_msg.model_copy(update={"tool_calls": updated_calls})
            restored_choices.append(choice.model_copy(update={"message": restored_msg}))
        return response.model_copy(update={"choices": restored_choices})

    @staticmethod
    def _format_delta_sse(
        template: dict[str, object] | None,
        content: str,
        decision: RouteDecision,
    ) -> str:
        chunk_id = (
            str(template["id"])
            if template and "id" in template
            else f"chatcmpl-{uuid.uuid4().hex[:20]}"
        )
        raw_created = template.get("created") if template else None
        created = raw_created if isinstance(raw_created, int) else int(time.time())
        payload = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": decision.model_used,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
