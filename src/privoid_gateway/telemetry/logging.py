"""PII-safe structured logging using structlog.

SECURITY INVARIANT:
Raw user prompts, raw PII values, and vault mappings MUST NEVER be emitted in logs
at any log level. `scrub_sensitive_event` enforces this invariant across all loggers.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

FORBIDDEN_LOG_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "raw_prompt",
        "messages",
        "raw_messages",
        "content",
        "raw_text",
        "raw_pii",
        "pii_value",
        "original_value",
        "vault_mapping",
        "mapping",
        "placeholders_map",
        "authorization",
        "api_key",
        "openai_api_key",
        "anthropic_api_key",
        "encryption_secret",
        "secret",
        "password",
    }
)

# High-precision defense-in-depth scrubbers in case an exception message echoes sensitive text
_EMAIL_SCRUB_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_SCRUB_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_SCRUB_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_API_KEY_SCRUB_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|sk-ant-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
)
_US_PHONE_SCRUB_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)


def scrub_text_value(text: str) -> str:
    """Scrub accidental email, SSN, card number, phone, or secret key patterns from log strings."""
    scrubbed = _EMAIL_SCRUB_RE.sub("[REDACTED_EMAIL]", text)
    scrubbed = _SSN_SCRUB_RE.sub("[REDACTED_SSN]", scrubbed)
    scrubbed = _API_KEY_SCRUB_RE.sub("[REDACTED_KEY]", scrubbed)
    scrubbed = _CARD_SCRUB_RE.sub("[REDACTED_CARD]", scrubbed)
    scrubbed = _US_PHONE_SCRUB_RE.sub("[REDACTED_PHONE]", scrubbed)
    return scrubbed


def _scrub_value(key: str, value: Any) -> Any:
    lowered = key.lower()
    if lowered in FORBIDDEN_LOG_KEYS:
        return "[SCRUBBED_SENSITIVE_FIELD]"
    if isinstance(value, str):
        return scrub_text_value(value)
    if isinstance(value, MappingTypes):
        return {str(k): _scrub_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_value(key, item) for item in value]
    return value


MappingTypes = (dict, MutableMapping)


def scrub_sensitive_event(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor ensuring forbidden keys and raw PII patterns never reach log sinks."""
    for key in list(event_dict.keys()):
        if key in {"timestamp", "level", "logger"}:
            continue
        event_dict[key] = _scrub_value(key, event_dict[key])
    return event_dict


def configure_logging(log_level: str = "INFO", json_logs: bool = True) -> None:
    """Configure standard library and structlog processors with PII scrubbing."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        scrub_sensitive_event,
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            scrub_sensitive_event,
            renderer,
        ],
    )

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)
    root_logger.setLevel(numeric_level)

    # Silence noisy third-party loggers that might log full URLs or payloads at DEBUG
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a typed structlog BoundLogger."""
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
