"""Stage 2: Reversible Privacy Shield (Privoid-Redact-4B + Regex Hybrid + StreamRestorer)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from privoid_gateway.config import PIIRedactionSection
from privoid_gateway.pipeline.vault import AbstractPIIVault
from privoid_gateway.schemas.internal import BackendUnavailableError, RedactResult
from privoid_gateway.schemas.openai import ChatMessage
from privoid_gateway.telemetry.logging import get_logger
from privoid_gateway.telemetry.metrics import record_pii_redacted, record_stage_duration

logger = get_logger(__name__)

_NEMOTRON_LABELS: tuple[str, ...] = (
    "first_name",
    "last_name",
    "user_name",
    "age",
    "gender",
    "date_of_birth",
    "race_ethnicity",
    "religious_belief",
    "political_view",
    "sexuality",
    "language",
    "occupation",
    "education_level",
    "employment_status",
    "blood_type",
    "biometric_identifier",
    "email",
    "phone_number",
    "fax_number",
    "street_address",
    "city",
    "county",
    "state",
    "country",
    "postcode",
    "coordinate",
    "ssn",
    "national_id",
    "tax_id",
    "certificate_license_number",
    "license_plate",
    "vehicle_identifier",
    "medical_record_number",
    "health_plan_beneficiary_number",
    "customer_id",
    "employee_id",
    "unique_id",
    "account_number",
    "bank_routing_number",
    "swift_bic",
    "credit_debit_card",
    "cvv",
    "pin",
    "url",
    "ipv4",
    "ipv6",
    "mac_address",
    "device_identifier",
    "http_cookie",
    "api_key",
    "password",
    "company_name",
    "date",
    "time",
    "date_time",
)

# Exact fine-tuned system prompt from Privoid-ai/Privoid-Redact-4B-GGUF (redact_core.py)
_REDACT_SYSTEM_PROMPT = (
    "You are Privoid Redact, a privacy filter. Find every piece of personal or sensitive "
    "information in the user's text.\n"
    'Reply with JSON only: a list of {"label": ..., "text": ...} objects in order of first '
    'appearance. "text" must be copied exactly from the input. List each label/text pair once. '
    "Reply [] if there is nothing to redact.\n"
    "Labels: " + ", ".join(_NEMOTRON_LABELS)
)

_PLACEHOLDER_TOKEN_RE = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]")
_JSON_BLOCK_RE = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)
_LABEL_TEXT_PAIR_RE = re.compile(
    r'\{\s*"label"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"text"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}'
)


@dataclass(frozen=True)
class DetectedEntity:
    """Internal in-memory representation of a detected PII entity prior to replacement."""

    entity_type: str
    value: str


def _passes_luhn(digits: str) -> bool:
    """Validate 13-19 digit payment card candidates using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_REGEX_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{20,}|"
            r"ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|"
            r"xox[baprs]-[A-Za-z0-9-]{16,})\b"
        ),
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "SSN",
        re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s])?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
    ),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    ),
    (
        "IP_ADDRESS",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)


def extract_regex_entities(text: str) -> list[DetectedEntity]:
    """Deterministic high-precision regex scan for structured PII & secrets."""
    if not text:
        return []
    found: list[DetectedEntity] = []
    for entity_type, pattern in _REGEX_DETECTORS:
        for match in pattern.finditer(text):
            candidate = match.group(0).strip()
            if not candidate:
                continue
            if entity_type == "CREDIT_CARD":
                digits_only = re.sub(r"\D", "", candidate)
                if not _passes_luhn(digits_only):
                    continue
            found.append(DetectedEntity(entity_type=entity_type, value=candidate))
    return found


def normalize_entity_type(raw_type: str) -> str:
    """Normalize model-emitted entity labels to uppercase placeholder categories."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_type.strip().upper()).strip("_")
    aliases = {
        "NAME": "PERSON",
        "FULL_NAME": "PERSON",
        "FIRST_NAME": "PERSON",
        "LAST_NAME": "PERSON",
        "EMAIL_ADDRESS": "EMAIL",
        "PHONE_NUMBER": "PHONE",
        "MOBILE": "PHONE",
        "CARD": "CREDIT_CARD",
        "CARD_NUMBER": "CREDIT_CARD",
        "CREDIT_DEBIT_CARD": "CREDIT_CARD",
        "CC": "CREDIT_CARD",
        "SOCIAL_SECURITY_NUMBER": "SSN",
        "US_SSN": "SSN",
        "STREET_ADDRESS": "ADDRESS",
        "LOCATION": "ADDRESS",
        "SECRET": "API_KEY",
        "TOKEN": "API_KEY",
        "IPV4": "IP_ADDRESS",
        "IPV6": "IP_ADDRESS",
    }
    normalized = aliases.get(cleaned, cleaned)
    return normalized if normalized else "PII"


def restore_text(text: str, mapping: dict[str, str]) -> str:
    """Swap `[TYPE_N]` placeholders back to original values in a non-streaming completion."""
    if not text or not mapping:
        return text

    started = time.perf_counter()

    def _replace_match(match: re.Match[str]) -> str:
        token = match.group(0)
        return mapping.get(token, token)

    restored = _PLACEHOLDER_TOKEN_RE.sub(_replace_match, text)
    record_stage_duration("restore", time.perf_counter() - started)
    return restored


class StreamRestorer:
    """Stateful prefix-aware streaming un-redactor for SSE token deltas.

    Handles placeholders split arbitrarily across SSE chunks (e.g. `"[PER"` + `"SON_1]"`)
    while immediately flushing normal text, markdown links (`[link](url)`), citations (`[1]`),
    nested brackets (`[foo [PERSON_1]`), and buffers exceeding `max_placeholder_length`.
    """

    def __init__(self, mapping: dict[str, str], max_placeholder_length: int = 32) -> None:
        self._mapping = dict(mapping)
        self._max_length = max(4, max_placeholder_length)
        self._buffer = ""

    @property
    def pending_buffer(self) -> str:
        return self._buffer

    def feed(self, chunk: str) -> str:
        """Process an incoming SSE text delta and return text safe to emit immediately."""
        if not chunk:
            return ""
        if not self._mapping and not self._buffer:
            return chunk

        started = time.perf_counter()
        working = self._buffer + chunk
        self._buffer = ""

        out: list[str] = []
        idx = 0
        length = len(working)

        while idx < length:
            open_idx = working.find("[", idx)
            if open_idx == -1:
                out.append(working[idx:])
                break

            if open_idx > idx:
                out.append(working[idx:open_idx])
                idx = open_idx

            # working[idx] == "["
            close_idx = working.find("]", idx + 1)
            next_open = working.find("[", idx + 1)

            # Another '[' appears before any closing ']': the outer '[' cannot be a placeholder
            if next_open != -1 and (close_idx == -1 or next_open < close_idx):
                out.append(working[idx:next_open])
                idx = next_open
                continue

            if close_idx != -1:
                candidate = working[idx : close_idx + 1]
                if candidate in self._mapping:
                    out.append(self._mapping[candidate])
                else:
                    out.append(candidate)
                idx = close_idx + 1
                continue

            # Unclosed '[' extending to the end of `working`
            tail = working[idx:]
            if len(tail) <= self._max_length and self._is_viable_prefix(tail):
                self._buffer = tail
            else:
                out.append(tail)
            break

        record_stage_duration("restore", time.perf_counter() - started)
        return "".join(out)

    def flush(self) -> str:
        """Flush any remaining buffered characters when `[DONE]` arrives."""
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        return self._mapping.get(tail, tail)

    def _is_viable_prefix(self, prefix: str) -> bool:
        return any(key.startswith(prefix) for key in self._mapping)


class PIIRedactor:
    """Reversible PII redactor combining Privoid-Redact-4B with deterministic regex."""

    def __init__(
        self,
        config: PIIRedactionSection,
        vault: AbstractPIIVault,
        http_client: httpx.AsyncClient,
        vault_ttl_seconds: int = 300,
    ) -> None:
        self._config = config
        self._vault = vault
        self._client = http_client
        self._vault_ttl = vault_ttl_seconds

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    async def redact_messages(
        self,
        messages: list[ChatMessage],
        request_id: str,
    ) -> RedactResult:
        """Detect PII in messages, replace with deterministic tokens, and store in vault."""
        if not self._config.enabled:
            return RedactResult(messages=messages, redacted_count=0, latency_ms=0.0)

        started = time.perf_counter()
        combined_text = "\n".join(
            msg.extract_text()
            for msg in messages
            if msg.role in {"user", "tool", "function", "system", "developer"}
        )

        if not combined_text.strip():
            return RedactResult(messages=messages, redacted_count=0, latency_ms=0.0)

        detected: list[DetectedEntity] = []
        used_fallback = False

        # 1. Model-based NER extraction (Privoid-Redact-4B)
        try:
            model_entities = await self._call_redact_model(combined_text)
            detected.extend(model_entities)
        except (httpx.TimeoutException, httpx.HTTPError, ValueError) as exc:
            if self._config.on_timeout == "fail_closed":
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                record_stage_duration("redact", elapsed_ms / 1000.0)
                logger.error(
                    "redact_backend_error_fail_closed",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                    latency_ms=round(elapsed_ms, 2),
                )
                raise BackendUnavailableError(
                    message="PII redaction service (Privoid-Redact) is unavailable or timed out.",
                    code="redact_unavailable",
                ) from exc

            used_fallback = True
            logger.warning(
                "redact_backend_fallback_to_regex",
                request_id=request_id,
                error_type=type(exc).__name__,
            )

        # 2. High-precision regex pass (runs alongside model or as fallback)
        if self._config.regex_fallback or used_fallback:
            detected.extend(extract_regex_entities(combined_text))

        if not detected:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record_stage_duration("redact", elapsed_ms / 1000.0)
            return RedactResult(
                messages=messages,
                redacted_count=0,
                entity_counts={},
                latency_ms=round(elapsed_ms, 2),
                used_fallback=used_fallback,
            )

        # 3. Assign deterministic placeholders `[TYPE_N]` per unique raw value
        value_to_placeholder: dict[str, str] = {}
        placeholder_to_value: dict[str, str] = {}
        type_counters: dict[str, int] = {}
        entity_counts: dict[str, int] = {}

        for ent in detected:
            raw_val = ent.value.strip()
            # Ignore trivial 1-char noise or existing placeholders
            if len(raw_val) < 2 or _PLACEHOLDER_TOKEN_RE.fullmatch(raw_val):
                continue
            if raw_val in value_to_placeholder:
                continue
            norm_type = normalize_entity_type(ent.entity_type)
            next_idx = type_counters.get(norm_type, 0) + 1
            type_counters[norm_type] = next_idx
            placeholder = f"[{norm_type}_{next_idx}]"
            value_to_placeholder[raw_val] = placeholder
            placeholder_to_value[placeholder] = raw_val

        if not value_to_placeholder:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record_stage_duration("redact", elapsed_ms / 1000.0)
            return RedactResult(
                messages=messages,
                redacted_count=0,
                entity_counts={},
                latency_ms=round(elapsed_ms, 2),
                used_fallback=used_fallback,
            )

        # Sort longest raw values first so overlapping substrings never corrupt replacements
        sorted_values = sorted(value_to_placeholder.keys(), key=len, reverse=True)
        alternation = re.compile("|".join(re.escape(v) for v in sorted_values))
        placeholder_to_type = {ph: ph.strip("[]").rsplit("_", 1)[0] for ph in placeholder_to_value}

        total_replacements = 0

        def _replace_fn(text: str) -> str:
            nonlocal total_replacements

            def _sub(match: re.Match[str]) -> str:
                nonlocal total_replacements
                val = match.group(0)
                ph = value_to_placeholder[val]
                etype = placeholder_to_type[ph]
                entity_counts[etype] = entity_counts.get(etype, 0) + 1
                total_replacements += 1
                return ph

            return alternation.sub(_sub, text)

        redacted_messages = [msg.with_replaced_text(_replace_fn) for msg in messages]

        if total_replacements > 0:
            await self._vault.store(
                request_id=request_id,
                mapping=placeholder_to_value,
                ttl_seconds=self._vault_ttl,
            )
            record_pii_redacted(entity_counts)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_stage_duration("redact", elapsed_ms / 1000.0)

        logger.info(
            "pii_redaction_completed",
            request_id=request_id,
            unique_entities=len(placeholder_to_value),
            redacted_occurrences=total_replacements,
            entity_types=entity_counts,
            used_fallback=used_fallback,
            latency_ms=round(elapsed_ms, 2),
        )

        return RedactResult(
            messages=redacted_messages,
            redacted_count=total_replacements,
            entity_counts=entity_counts,
            latency_ms=round(elapsed_ms, 2),
            used_fallback=used_fallback,
        )

    async def health_check(self) -> bool:
        """Probe the redaction llama-server health endpoint."""
        if not self._config.enabled:
            return True
        base = self._config.endpoint.rstrip("/").removesuffix("/v1")
        try:
            resp = await self._client.get(f"{base}/health", timeout=1.5)
            if resp.status_code == 200:
                return True
            models_resp = await self._client.get(
                f"{self._config.endpoint.rstrip('/')}/models", timeout=1.5
            )
            return models_resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def _call_redact_model(self, text: str) -> list[DetectedEntity]:
        timeout_sec = self._config.timeout_ms / 1000.0
        url = f"{self._config.endpoint.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self._config.model_name,
            "messages": [
                {"role": "system", "content": _REDACT_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
            "stream": False,
        }
        response = await self._client.post(url, json=payload, timeout=timeout_sec)
        response.raise_for_status()
        return self._parse_redact_response(response.json(), source_text=text)

    @staticmethod
    def _parse_redact_response(body: dict[str, Any], source_text: str) -> list[DetectedEntity]:
        raw_entities: Any = None
        if isinstance(body.get("entities"), list):
            raw_entities = body["entities"]
        else:
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                msg = "Malformed response from redact model server: missing choices."
                raise ValueError(msg)
            first = choices[0]
            content = ""
            if isinstance(first, dict):
                msg_obj = first.get("message")
                if isinstance(msg_obj, dict):
                    content = str(msg_obj.get("content") or "")
                elif "text" in first:
                    content = str(first.get("text") or "")

            stripped = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
            if not stripped:
                return []

            # Support Privoid-Redact-4B native `[{"label": ..., "text": ...}]` pairs directly
            pair_matches = _LABEL_TEXT_PAIR_RE.findall(stripped)
            if pair_matches:
                raw_entities = [
                    {"label": json.loads(f'"{lbl}"'), "text": json.loads(f'"{txt}"')}
                    for lbl, txt in pair_matches
                ]
            else:
                match = _JSON_BLOCK_RE.search(stripped)
                if not match:
                    msg = "Redact model did not return a JSON object or array."
                    raise ValueError(msg)
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    raw_entities = parsed
                elif isinstance(parsed, dict):
                    raw_entities = parsed.get("entities", [])

        if not isinstance(raw_entities, list):
            return []

        results: list[DetectedEntity] = []
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            etype = str(item.get("label") or item.get("type") or item.get("entity_type") or "PII")
            val = str(item.get("text") or item.get("value") or "").strip()
            # Guard against hallucinated substrings not actually present in the prompt
            if val and val in source_text:
                results.append(DetectedEntity(entity_type=etype, value=val))
        return results
