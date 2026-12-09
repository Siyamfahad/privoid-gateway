"""Prometheus metrics registry and frontier cost-savings calculator."""

from __future__ import annotations

import math
import os

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
    multiprocess,
)

PRIVOID_REQUESTS_TOTAL = Counter(
    "privoid_requests_total",
    "Total chat completion requests processed by Privoid Gateway",
    labelnames=("route", "status", "model"),
)

PRIVOID_INJECTIONS_BLOCKED_TOTAL = Counter(
    "privoid_injections_blocked_total",
    "Total prompt injection or jailbreak attempts blocked by Privoid-Guard",
)

PRIVOID_PII_ENTITIES_REDACTED_TOTAL = Counter(
    "privoid_pii_entities_redacted_total",
    "Total PII entities redacted across user conversations",
    labelnames=("entity_type",),
)

PRIVOID_STAGE_DURATION_SECONDS = Histogram(
    "privoid_stage_duration_seconds",
    "Latency distribution in seconds for each Privoid pipeline stage",
    labelnames=("stage",),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 60.0),
)

PRIVOID_ESTIMATED_COST_SAVED_USD_TOTAL = Counter(
    "privoid_estimated_cost_saved_usd_total",
    "Cumulative USD saved by routing requests to local open-weight models instead of cloud",
)

PRIVOID_TOKENS_TOTAL = Counter(
    "privoid_tokens_total",
    "Total tokens processed by route and direction",
    labelnames=("route", "direction"),
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token count approximation (~4 chars/token) when usage is omitted."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class CostCalculator:
    """Computes USD cost savings when local inference replaces frontier cloud API calls."""

    def __init__(
        self,
        input_cost_per_1m_usd: float = 2.50,
        output_cost_per_1m_usd: float = 10.00,
    ) -> None:
        self.input_cost_per_1m_usd = max(0.0, input_cost_per_1m_usd)
        self.output_cost_per_1m_usd = max(0.0, output_cost_per_1m_usd)

    def calculate_frontier_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Compute equivalent cloud frontier cost in USD for given token counts."""
        in_cost = (max(0, prompt_tokens) / 1_000_000.0) * self.input_cost_per_1m_usd
        out_cost = (max(0, completion_tokens) / 1_000_000.0) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 8)


def record_request(route: str, status: str, model: str) -> None:
    PRIVOID_REQUESTS_TOTAL.labels(route=route, status=status, model=model).inc()


def record_injection_blocked() -> None:
    PRIVOID_INJECTIONS_BLOCKED_TOTAL.inc()


def record_pii_redacted(entity_counts: dict[str, int]) -> None:
    for entity_type, count in entity_counts.items():
        if count > 0:
            PRIVOID_PII_ENTITIES_REDACTED_TOTAL.labels(entity_type=entity_type).inc(count)


def record_stage_duration(stage: str, duration_seconds: float) -> None:
    PRIVOID_STAGE_DURATION_SECONDS.labels(stage=stage).observe(max(0.0, duration_seconds))


def record_tokens(route: str, prompt_tokens: int, completion_tokens: int) -> None:
    if prompt_tokens > 0:
        PRIVOID_TOKENS_TOTAL.labels(route=route, direction="prompt").inc(prompt_tokens)
    if completion_tokens > 0:
        PRIVOID_TOKENS_TOTAL.labels(route=route, direction="completion").inc(completion_tokens)


def record_cost_saved(usd_amount: float) -> None:
    if usd_amount > 0.0:
        PRIVOID_ESTIMATED_COST_SAVED_USD_TOTAL.inc(usd_amount)


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Generate Prometheus exposition payload (supports multi-worker aggregation)."""
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR", "").strip()
    if multiproc_dir:
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)  # type: ignore[no-untyped-call]
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST
