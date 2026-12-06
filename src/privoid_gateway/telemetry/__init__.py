"""Structured PII-safe logging and Prometheus telemetry."""

from privoid_gateway.telemetry.logging import configure_logging, get_logger
from privoid_gateway.telemetry.metrics import (
    CostCalculator,
    estimate_tokens,
    record_cost_saved,
    record_injection_blocked,
    record_pii_redacted,
    record_request,
    record_stage_duration,
    record_tokens,
    render_prometheus_metrics,
)

__all__ = [
    "CostCalculator",
    "configure_logging",
    "estimate_tokens",
    "get_logger",
    "record_cost_saved",
    "record_injection_blocked",
    "record_pii_redacted",
    "record_request",
    "record_stage_duration",
    "record_tokens",
    "render_prometheus_metrics",
]
