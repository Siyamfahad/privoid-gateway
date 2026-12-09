"""FastAPI application entrypoint, lifespan management, and OpenAI-compatible routes."""

from __future__ import annotations

import asyncio
import hmac
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from privoid_gateway import __version__
from privoid_gateway.backends.anthropic import AnthropicBackend
from privoid_gateway.backends.base import LLMBackend
from privoid_gateway.backends.openai_compat import OpenAICompatBackend
from privoid_gateway.config import PrivoidConfig, load_config
from privoid_gateway.pipeline.guard import GuardService
from privoid_gateway.pipeline.orchestrator import PipelineOrchestrator
from privoid_gateway.pipeline.redact import PIIRedactor
from privoid_gateway.pipeline.router import ComplexityRouter
from privoid_gateway.pipeline.vault import AbstractPIIVault, create_vault
from privoid_gateway.schemas.internal import AuthenticationError, PipelineTrace, PrivoidError
from privoid_gateway.schemas.openai import (
    ChatCompletionRequest,
    ModelCard,
    ModelListResponse,
    OpenAIErrorDetail,
    OpenAIErrorResponse,
)
from privoid_gateway.telemetry.logging import configure_logging, get_logger
from privoid_gateway.telemetry.metrics import CostCalculator, render_prometheus_metrics

logger = get_logger(__name__)


@dataclass
class GatewayRuntime:
    """Container holding live services initialized during FastAPI lifespan."""

    config: PrivoidConfig
    http_client: httpx.AsyncClient
    vault: AbstractPIIVault
    guard: GuardService
    redactor: PIIRedactor
    router: ComplexityRouter
    local_backend: LLMBackend
    cloud_backend: LLMBackend | None
    orchestrator: PipelineOrchestrator


def _build_cloud_backend(
    config: PrivoidConfig,
    http_client: httpx.AsyncClient,
) -> LLMBackend | None:
    """Instantiate cloud backend ONLY in 'hybrid' mode. Never initialized in 'local_only'."""
    if config.gateway.mode == "local_only":
        return None

    cloud_cfg = config.backends.cloud
    if cloud_cfg.provider == "anthropic":
        return AnthropicBackend(
            name="cloud-anthropic",
            base_url=cloud_cfg.base_url,
            api_key=cloud_cfg.api_key,
            http_client=http_client,
            timeout_seconds=cloud_cfg.timeout_seconds,
            max_retries=cloud_cfg.max_retries,
            circuit_breaker_threshold=cloud_cfg.circuit_breaker_threshold,
            circuit_breaker_reset_seconds=cloud_cfg.circuit_breaker_reset_seconds,
        )

    return OpenAICompatBackend(
        name="cloud-openai-compat",
        base_url=cloud_cfg.base_url,
        api_key=cloud_cfg.api_key,
        http_client=http_client,
        timeout_seconds=cloud_cfg.timeout_seconds,
        max_retries=cloud_cfg.max_retries,
        enable_retries=True,
        circuit_breaker_threshold=cloud_cfg.circuit_breaker_threshold,
        circuit_breaker_reset_seconds=cloud_cfg.circuit_breaker_reset_seconds,
    )


def build_runtime(
    config: PrivoidConfig,
    *,
    http_client: httpx.AsyncClient | None = None,
    vault: AbstractPIIVault | None = None,
) -> tuple[GatewayRuntime, bool]:
    """Wire all pipeline components together; returns `(runtime, owns_http_client)`."""
    owns_client = http_client is None
    shared_client = http_client or httpx.AsyncClient(
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        timeout=httpx.Timeout(connect=5.0, read=120.0, write=30.0, pool=5.0),
    )

    active_vault = vault or create_vault(
        redis_enabled=config.vault.redis_enabled,
        redis_url=config.vault.redis_url,
        ttl_seconds=config.vault.ttl_seconds,
        key_prefix=config.vault.key_prefix,
        encryption_secret=config.vault.encryption_secret,
    )

    guard = GuardService(config=config.guard, http_client=shared_client)
    redactor = PIIRedactor(
        config=config.pii_redaction,
        vault=active_vault,
        http_client=shared_client,
        vault_ttl_seconds=config.vault.ttl_seconds,
        models_dir=config.models_dir,
    )
    router = ComplexityRouter(config=config, http_client=shared_client)

    local_cfg = config.backends.local
    local_backend = OpenAICompatBackend(
        name="local-llm",
        base_url=local_cfg.base_url,
        api_key=local_cfg.api_key,
        http_client=shared_client,
        timeout_seconds=local_cfg.timeout_seconds,
        max_retries=local_cfg.max_retries,
        enable_retries=False,
        cache_prompt=True,
    )
    cloud_backend = _build_cloud_backend(config=config, http_client=shared_client)

    cost_calc = CostCalculator(
        input_cost_per_1m_usd=config.backends.cloud.input_cost_per_1m_usd,
        output_cost_per_1m_usd=config.backends.cloud.output_cost_per_1m_usd,
    )

    orchestrator = PipelineOrchestrator(
        config=config,
        guard=guard,
        redactor=redactor,
        router=router,
        vault=active_vault,
        local_backend=local_backend,
        cloud_backend=cloud_backend,
        cost_calculator=cost_calc,
    )

    runtime = GatewayRuntime(
        config=config,
        http_client=shared_client,
        vault=active_vault,
        guard=guard,
        redactor=redactor,
        router=router,
        local_backend=local_backend,
        cloud_backend=cloud_backend,
        orchestrator=orchestrator,
    )
    return runtime, owns_client


def build_privoid_headers(trace: PipelineTrace) -> dict[str, str]:
    """Construct `X-Privoid-*` telemetry headers attached to every chat completion response."""
    headers = {
        "X-Privoid-Request-Id": trace.request_id,
        "X-Privoid-Route": trace.route.target,
        "X-Privoid-Router-Mode": trace.route.router_mode,
        "X-Privoid-Model-Used": trace.route.model_used,
        "X-Privoid-Guard-Score": f"{trace.guard.score:.4f}",
        "X-Privoid-PII-Redacted": str(trace.redact_count),
        "X-Privoid-Latency-Ms": f"{trace.overhead_ms:.2f}",
        "X-Privoid-Cost-Saved-USD": f"{trace.cost_saved_usd:.6f}",
    }
    if trace.stage_timings_ms:
        headers["X-Privoid-Stage-Timings-Ms"] = ",".join(
            f"{k}={v:.2f}" for k, v in trace.stage_timings_ms.items()
        )
    return headers


def _get_runtime(request: Request) -> GatewayRuntime:
    runtime: GatewayRuntime = request.app.state.runtime
    return runtime


def _verify_api_key(
    runtime: Annotated[GatewayRuntime, Depends(_get_runtime)],
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    allowed_keys = runtime.config.gateway.api_keys
    if not allowed_keys:
        return
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Missing Bearer API key in Authorization header.")
    token = authorization[7:].strip()
    if not any(hmac.compare_digest(token, valid_key) for valid_key in allowed_keys):
        raise AuthenticationError("Invalid API key supplied.")


def create_app(
    config: PrivoidConfig | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
    vault: AbstractPIIVault | None = None,
) -> FastAPI:
    """Create and configure the Privoid Gateway FastAPI application."""
    resolved_config = config or load_config()
    configure_logging(
        log_level=resolved_config.gateway.log_level,
        json_logs=resolved_config.gateway.json_logs,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runtime, owns_client = build_runtime(
            resolved_config,
            http_client=http_client,
            vault=vault,
        )
        app.state.runtime = runtime
        logger.info(
            "privoid_gateway_started",
            version=__version__,
            mode=resolved_config.gateway.mode,
            guard_enabled=resolved_config.guard.enabled,
            pii_redaction_enabled=resolved_config.pii_redaction.enabled,
            redact_backend=runtime.redactor.backend_mode,
            router_enabled=resolved_config.router.enabled,
            router_backend=runtime.router.backend_mode,
            cloud_backend_initialized=runtime.cloud_backend is not None,
        )
        try:
            yield
        finally:
            await runtime.vault.close()
            if owns_client:
                await runtime.http_client.aclose()
            logger.info("privoid_gateway_stopped")

    app = FastAPI(
        title="Privoid Gateway",
        description="Self-hosted OpenAI-compatible AI Privacy & Cost-Routing Gateway",
        version=__version__,
        lifespan=lifespan,
    )

    @app.exception_handler(PrivoidError)
    async def handle_privoid_error(_request: Request, exc: PrivoidError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_openai_error().model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = str(first_err.get("msg", "Invalid request payload"))
        envelope = OpenAIErrorResponse(
            error=OpenAIErrorDetail(
                message=f"{msg} ({loc})" if loc else msg,
                type="invalid_request_error",
                param=loc or None,
                code="validation_error",
            )
        )
        return JSONResponse(status_code=400, content=envelope.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_gateway_exception",
            path=request.url.path,
            error_type=type(exc).__name__,
        )
        envelope = OpenAIErrorResponse(
            error=OpenAIErrorDetail(
                message="Internal gateway error while processing request.",
                type="privoid_internal_error",
                code="internal_error",
            )
        )
        return JSONResponse(status_code=500, content=envelope.model_dump())

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Fast liveness probe."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(
        runtime: Annotated[GatewayRuntime, Depends(_get_runtime)],
    ) -> JSONResponse:
        """Readiness probe verifying reachability of enabled local servers and Redis vault."""
        guard_task = runtime.guard.health_check()
        redact_task = runtime.redactor.health_check()
        local_task = runtime.local_backend.health_check()
        redis_task = runtime.vault.health_check()

        guard_ok, redact_ok, local_ok, redis_ok = await asyncio.gather(
            guard_task, redact_task, local_task, redis_task
        )

        components: dict[str, str] = {
            "guard": (
                "healthy"
                if guard_ok
                else ("disabled" if not runtime.config.guard.enabled else "unhealthy")
            ),
            "redact": (
                "healthy"
                if redact_ok
                else ("disabled" if not runtime.config.pii_redaction.enabled else "unhealthy")
            ),
            "router": runtime.router.backend_mode,
            "local_llm": "healthy" if local_ok else "unhealthy",
            "redis": (
                "disabled"
                if not runtime.config.vault.redis_enabled
                else ("healthy" if redis_ok else "unhealthy")
            ),
        }

        all_ready = (
            guard_ok
            and redact_ok
            and local_ok
            and (redis_ok if runtime.config.vault.redis_enabled else True)
        )
        status_code = 200 if all_ready else 503
        payload: dict[str, Any] = {
            "status": "ready" if all_ready else "degraded",
            "mode": runtime.config.gateway.mode,
            "components": components,
        }
        return JSONResponse(status_code=status_code, content=payload)

    @app.get("/metrics")
    async def metrics() -> Response:
        """Prometheus metrics exposition endpoint."""
        body, content_type = render_prometheus_metrics()
        return Response(content=body, media_type=content_type)

    @app.get(
        "/v1/models",
        response_model=ModelListResponse,
        dependencies=[Depends(_verify_api_key)],
    )
    async def list_models() -> ModelListResponse:
        """Return OpenAI-compatible virtual model aliases."""
        return ModelListResponse(
            data=[
                ModelCard(id="privoid-auto"),
                ModelCard(id="privoid-local"),
                ModelCard(id="privoid-cloud"),
            ]
        )

    @app.post(
        "/v1/chat/completions",
        response_model=None,
        dependencies=[Depends(_verify_api_key)],
    )
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
        runtime: Annotated[GatewayRuntime, Depends(_get_runtime)],
    ) -> Response:
        """Execute the 4-stage Privoid pipeline for non-streaming or SSE streaming requests."""
        inbound_req_id = request.headers.get("X-Request-Id", "").strip()
        request_id = inbound_req_id or f"req_{uuid.uuid4().hex[:20]}"

        if body.stream:
            prepared = await runtime.orchestrator.execute_stream(body, request_id=request_id)
            headers = {
                **build_privoid_headers(prepared.trace),
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
            return StreamingResponse(
                prepared.sse_iterator,
                media_type="text/event-stream",
                headers=headers,
            )

        completion, trace = await runtime.orchestrator.execute(body, request_id=request_id)
        return JSONResponse(
            status_code=200,
            content=completion.model_dump(exclude_none=True),
            headers=build_privoid_headers(trace),
        )

    return app


def create_default_app() -> FastAPI:
    """ASGI factory entrypoint (`uvicorn privoid_gateway.main:create_default_app --factory`)."""
    return create_app()


def cli() -> None:
    """CLI entrypoint (`privoid-gateway`)."""
    cfg = load_config()
    workers = max(1, int(os.environ.get("PRIVOID_WORKERS", "1")))
    uvicorn.run(
        "privoid_gateway.main:create_default_app",
        factory=True,
        host=cfg.gateway.host,
        port=cfg.gateway.port,
        workers=workers,
        log_config=None,
    )


if __name__ == "__main__":
    cli()
