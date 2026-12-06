"""Internal pipeline results, trace structures, and domain exceptions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from privoid_gateway.schemas.openai import ChatMessage, OpenAIErrorDetail, OpenAIErrorResponse

RouteTarget = Literal["local", "cloud"]


class GuardResult(BaseModel):
    """Output of Stage 1 (Privoid-Guard-0.8B)."""

    model_config = ConfigDict(frozen=True)

    blocked: bool = False
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = "clean"
    latency_ms: float = 0.0
    timed_out: bool = False


class RedactResult(BaseModel):
    """Output of Stage 2 (Privoid-Redact-4B + Regex Hybrid + PII Vault).

    SECURITY INVARIANT: Raw PII values and vault mappings are NEVER stored here.
    """

    model_config = ConfigDict(frozen=True)

    messages: list[ChatMessage]
    redacted_count: int = 0
    entity_counts: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    used_fallback: bool = False


class RouteDecision(BaseModel):
    """Output of Stage 3 (Privoid-Router-34M)."""

    model_config = ConfigDict(frozen=True)

    target: RouteTarget
    complexity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str
    model_used: str
    router_mode: str = "heuristic_fallback"
    latency_ms: float = 0.0


class PipelineTrace(BaseModel):
    """Metadata attached to response headers and telemetry (free of raw PII)."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    guard: GuardResult
    redact_count: int
    entity_counts: dict[str, int]
    route: RouteDecision
    overhead_ms: float
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    cost_saved_usd: float = 0.0


class PrivoidError(Exception):
    """Base exception rendered as an OpenAI-formatted JSON error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "privoid_internal_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param

    def to_openai_error(self) -> OpenAIErrorResponse:
        return OpenAIErrorResponse(
            error=OpenAIErrorDetail(
                message=self.message,
                type=self.error_type,
                param=self.param,
                code=self.code,
            )
        )


class PromptInjectionError(PrivoidError):
    """Raised when Privoid-Guard detects a prompt injection or jailbreak attempt."""

    def __init__(
        self,
        score: float,
        threshold: float,
        reason: str = "Prompt injection or jailbreak detected by Privoid-Guard.",
    ) -> None:
        super().__init__(
            message=f"{reason} (score={score:.3f}, threshold={threshold:.3f})",
            status_code=400,
            error_type="privoid_security_violation",
            code="prompt_injection_detected",
        )
        self.score = score
        self.threshold = threshold


class PolicyViolationError(PrivoidError):
    """Raised when a request violates configured gateway policy (e.g. cloud in local_only mode)."""

    def __init__(self, message: str, code: str = "policy_violation") -> None:
        super().__init__(
            message=message,
            status_code=403,
            error_type="privoid_policy_violation",
            code=code,
        )


class AuthenticationError(PrivoidError):
    """Raised when Bearer API key validation fails."""

    def __init__(self, message: str = "Invalid or missing API key.") -> None:
        super().__init__(
            message=message,
            status_code=401,
            error_type="invalid_request_error",
            code="invalid_api_key",
        )


class BackendUnavailableError(PrivoidError):
    """Raised when a required model server or upstream backend fails or times out."""

    def __init__(self, message: str, code: str = "backend_unavailable") -> None:
        super().__init__(
            message=message,
            status_code=503,
            error_type="privoid_backend_unavailable",
            code=code,
        )
