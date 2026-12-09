"""Stage 2: Reversible Privacy Shield (ONNX NER / Redact-4B + Luhn/Regex + StreamRestorer)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

from privoid_gateway.config import PIIRedactionSection
from privoid_gateway.pipeline.vault import AbstractPIIVault
from privoid_gateway.schemas.internal import BackendUnavailableError, RedactResult
from privoid_gateway.schemas.openai import ChatMessage
from privoid_gateway.telemetry.logging import get_logger
from privoid_gateway.telemetry.metrics import record_pii_redacted, record_stage_duration

logger = get_logger(__name__)

RedactBackendMode = Literal["onnx_ner", "llm_server", "regex_fallback", "disabled"]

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

_BIO_TAG_TO_ENTITY: dict[str, str] = {
    "PER": "PERSON",
    "PERSON": "PERSON",
    "LOC": "ADDRESS",
    "LOCATION": "ADDRESS",
    "GPE": "ADDRESS",
    "ORG": "COMPANY_NAME",
    "ORGANIZATION": "COMPANY_NAME",
}


@dataclass(frozen=True)
class DetectedEntity:
    """Internal in-memory representation of a detected PII entity prior to replacement."""

    entity_type: str
    value: str


class OnnxTokenClassifierNER:
    """Sub-15ms INT8 ONNX token-classification NER runtime (`O(1)` encoder forward pass).

    Eliminates O(N_output_tokens) autoregressive JSON decoding bottlenecks under high
    concurrency while releasing the Python GIL inside C++ `onnxruntime` sessions.
    """

    def __init__(
        self,
        *,
        onnx_path: Path,
        config_path: Path,
        tokenizer_path: Path,
        max_length: int = 512,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        raw_id2label = cfg.get("id2label") or {}
        self._id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._max_length = max_length

    def extract(self, text: str) -> list[DetectedEntity]:
        if not text.strip():
            return []

        encoding = self._tokenizer.encode(text)
        ids = np.asarray([encoding.ids], dtype=np.int64)
        mask = np.asarray([encoding.attention_mask], dtype=np.int64)

        feeds: dict[str, Any] = {"input_ids": ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)

        logits = self._session.run(None, feeds)[0][0]
        pred_ids = np.argmax(logits, axis=-1)

        offsets = encoding.offsets
        special_mask = encoding.special_tokens_mask

        spans: list[tuple[str, int, int]] = []
        cur_type: str | None = None
        cur_start = 0
        cur_end = 0

        for idx, (char_start, char_end) in enumerate(offsets):
            if char_start == char_end or (idx < len(special_mask) and special_mask[idx] == 1):
                if cur_type is not None:
                    spans.append((cur_type, cur_start, cur_end))
                    cur_type = None
                continue

            raw_tag = self._id2label.get(int(pred_ids[idx]), "O")
            if raw_tag == "O" or "-" not in raw_tag:
                if cur_type is not None:
                    # Allow punctuation bridge inside titles like `Dr.` + ` Clara`
                    gap = text[char_start:char_end]
                    if cur_type == "PERSON" and gap == "." and char_start == cur_end:
                        cur_end = char_end
                        continue
                    spans.append((cur_type, cur_start, cur_end))
                    cur_type = None
                continue

            prefix, category = raw_tag.split("-", 1)
            mapped_type = _BIO_TAG_TO_ENTITY.get(category.upper())
            if mapped_type is None:
                if cur_type is not None:
                    spans.append((cur_type, cur_start, cur_end))
                    cur_type = None
                continue

            between = text[cur_end:char_start] if cur_type is not None else ""
            can_merge = cur_type == mapped_type and (
                prefix == "I"
                or char_start == cur_end
                or (between in {" ", ". ", "-"} and mapped_type in {"PERSON", "COMPANY_NAME"})
            )
            if can_merge:
                cur_end = char_end
            else:
                if cur_type is not None:
                    spans.append((cur_type, cur_start, cur_end))
                cur_type = mapped_type
                cur_start = char_start
                cur_end = char_end

        if cur_type is not None:
            spans.append((cur_type, cur_start, cur_end))

        entities: list[DetectedEntity] = []
        for etype, start, end in spans:
            # Skip partial mid-word subword fragments (e.g. 'SS' inside 'SSN')
            if (start > 0 and text[start - 1].isalnum()) or (
                end < len(text) and text[end].isalnum()
            ):
                continue
            snippet = text[start:end].strip(" ,.;:()[]")
            min_len = 3 if etype in {"COMPANY_NAME", "ADDRESS"} else 2
            if len(snippet) >= min_len:
                entities.append(DetectedEntity(entity_type=etype, value=snippet))
        return entities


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

            close_idx = working.find("]", idx + 1)
            next_open = working.find("[", idx + 1)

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
    """Reversible PII redactor supporting <15ms ONNX NER or Redact-4B + Luhn/regex."""

    def __init__(
        self,
        config: PIIRedactionSection,
        vault: AbstractPIIVault,
        http_client: httpx.AsyncClient,
        vault_ttl_seconds: int = 300,
        models_dir: str = "/models",
    ) -> None:
        self._config = config
        self._vault = vault
        self._client = http_client
        self._vault_ttl = vault_ttl_seconds
        self._models_dir = models_dir
        self._onnx_ner: OnnxTokenClassifierNER | None = None
        self._backend_mode: RedactBackendMode = self._initialize_engine()

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def backend_mode(self) -> RedactBackendMode:
        return self._backend_mode

    def _initialize_engine(self) -> RedactBackendMode:
        if not self._config.enabled:
            return "disabled"
        if self._config.engine == "llm_server":
            return "llm_server"

        ner_slug = self._config.onnx_hf_repo.split("/")[-1]
        candidates = [
            Path(self._models_dir) / ner_slug,
            Path(self._models_dir) / "redact_ner",
            Path(self._models_dir),
        ]
        for folder in candidates:
            onnx_path = folder / self._config.onnx_hf_filename
            cfg_path = folder / self._config.onnx_config_filename
            tok_path = folder / self._config.onnx_tokenizer_filename
            if onnx_path.is_file() and cfg_path.is_file() and tok_path.is_file():
                try:
                    self._onnx_ner = OnnxTokenClassifierNER(
                        onnx_path=onnx_path,
                        config_path=cfg_path,
                        tokenizer_path=tok_path,
                    )
                    logger.info(
                        "redact_onnx_ner_initialized",
                        redact_backend="onnx_ner",
                        model_dir=str(folder),
                    )
                    return "onnx_ner"
                except Exception as exc:
                    logger.warning(
                        "redact_onnx_ner_load_failed",
                        model_dir=str(folder),
                        error_type=type(exc).__name__,
                    )

        logger.warning(
            "redact_onnx_weights_missing_using_regex_fallback",
            redact_backend="regex_fallback",
            models_dir=self._models_dir,
        )
        return "regex_fallback"

    async def redact_messages(
        self,
        messages: list[ChatMessage],
        request_id: str,
    ) -> RedactResult:
        """Detect PII in messages, replace with deterministic tokens, and store in vault."""
        result, mapping = await self.redact_with_mapping(messages, request_id=request_id)
        if mapping:
            await self._vault.store(
                request_id=request_id,
                mapping=mapping,
                ttl_seconds=self._vault_ttl,
            )
            record_pii_redacted(result.entity_counts)
        return result

    async def redact_with_mapping(
        self,
        messages: list[ChatMessage],
        request_id: str,
    ) -> tuple[RedactResult, dict[str, str]]:
        """Detect & replace PII without writing to Vault until security checks succeed."""
        if not self._config.enabled:
            return RedactResult(messages=messages, redacted_count=0, latency_ms=0.0), {}

        started = time.perf_counter()
        combined_text = "\n".join(
            msg.extract_text()
            for msg in messages
            if msg.role in {"user", "tool", "function", "system", "developer"}
        )

        if not combined_text.strip():
            return RedactResult(messages=messages, redacted_count=0, latency_ms=0.0), {}

        detected: list[DetectedEntity] = []
        used_fallback = False

        # 1a. Fast <15ms in-process ONNX token-classification NER
        if self._config.engine == "onnx":
            if self._onnx_ner is not None:
                onnx_entities = await asyncio.to_thread(self._onnx_ner.extract, combined_text)
                detected.extend(onnx_entities)
            else:
                used_fallback = True
        else:
            # 1b. Privoid-Redact-4B LLM server extraction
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
                        message="PII redaction service (Privoid-Redact) is unavailable.",
                        code="redact_unavailable",
                    ) from exc

                used_fallback = True
                logger.warning(
                    "redact_backend_fallback_to_regex",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                )

        # 2. High-precision Luhn/regex pass (runs alongside NER or as fallback)
        if self._config.regex_fallback or used_fallback:
            detected.extend(extract_regex_entities(combined_text))

        if not detected:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record_stage_duration("redact", elapsed_ms / 1000.0)
            return (
                RedactResult(
                    messages=messages,
                    redacted_count=0,
                    entity_counts={},
                    latency_ms=round(elapsed_ms, 2),
                    used_fallback=used_fallback,
                ),
                {},
            )

        # 3. Assign deterministic placeholders `[TYPE_N]` per unique raw value
        value_to_placeholder: dict[str, str] = {}
        placeholder_to_value: dict[str, str] = {}
        type_counters: dict[str, int] = {}
        entity_counts: dict[str, int] = {}

        for ent in detected:
            raw_val = ent.value.strip()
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
            return (
                RedactResult(
                    messages=messages,
                    redacted_count=0,
                    entity_counts={},
                    latency_ms=round(elapsed_ms, 2),
                    used_fallback=used_fallback,
                ),
                {},
            )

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
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_stage_duration("redact", elapsed_ms / 1000.0)

        active_mapping = placeholder_to_value if total_replacements > 0 else {}
        logger.info(
            "pii_redaction_completed",
            request_id=request_id,
            engine=self._backend_mode,
            unique_entities=len(active_mapping),
            redacted_occurrences=total_replacements,
            entity_types=entity_counts,
            used_fallback=used_fallback,
            latency_ms=round(elapsed_ms, 2),
        )

        return (
            RedactResult(
                messages=redacted_messages,
                redacted_count=total_replacements,
                entity_counts=entity_counts,
                latency_ms=round(elapsed_ms, 2),
                used_fallback=used_fallback,
            ),
            active_mapping,
        )

    async def health_check(self) -> bool:
        """Verify ONNX NER runtime or probe the redaction llama-server health endpoint."""
        if not self._config.enabled:
            return True
        if self._config.engine == "onnx":
            return self._onnx_ner is not None or self._config.regex_fallback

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
            "max_tokens": 192,
            "chat_template_kwargs": {"enable_thinking": False},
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
            if val and val in source_text:
                results.append(DetectedEntity(entity_type=etype, value=val))
        return results
