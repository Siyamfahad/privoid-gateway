"""Unit tests for PIIRedactor, regex hybrid detector, and StreamRestorer split-chunk edge cases."""

from __future__ import annotations

import httpx
import pytest
import respx

from privoid_gateway.config import PIIRedactionSection
from privoid_gateway.pipeline.redact import (
    PIIRedactor,
    StreamRestorer,
    extract_regex_entities,
    restore_text,
)
from privoid_gateway.pipeline.vault import InMemoryPIIVault
from privoid_gateway.schemas.internal import BackendUnavailableError
from privoid_gateway.schemas.openai import ChatMessage, ContentPart


def test_stream_restorer_1_char_chunks_and_unicode() -> None:
    mapping = {
        "[PERSON_1]": "Satoshi Nakamoto",
        "[EMAIL_1]": "satoshi@gmx.com",
    }
    restorer = StreamRestorer(mapping=mapping, max_placeholder_length=32)
    raw_stream = "こんにちは [PERSON_1] 🚀! Reach out at [EMAIL_1] soon."

    emitted_parts: list[str] = []
    for ch in raw_stream:
        emitted_parts.append(restorer.feed(ch))
    emitted_parts.append(restorer.flush())

    expected = "こんにちは Satoshi Nakamoto 🚀! Reach out at satoshi@gmx.com soon."
    assert "".join(emitted_parts) == expected
    assert restorer.pending_buffer == ""
    assert restorer.feed("") == ""


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["Hello [PER", "SON_1]!"], "Hello Alice Rivera!"),
        (["Contact [", "EMA", "IL_", "1] today"], "Contact alice@acme.io today"),
        (["[PERSON", "_1][EMAIL", "_1]"], "Alice Riveraalice@acme.io"),
        (
            ["See [1] and [docs](https://privoid.ai) for [PER", "SON_1]."],
            "See [1] and [docs](https://privoid.ai) for Alice Rivera.",
        ),
        (
            ["Read [note [PER", "SON_1] carefully"],
            "Read [note Alice Rivera carefully",
        ),
        (["Token [UNKNOWN_99] vs [EMAIL_1]"], "Token [UNKNOWN_99] vs alice@acme.io"),
        (["Dangling [PER"], "Dangling [PER"),
        (
            ["[" + "A" * 40 + " and [PERSON_1]"],
            "[" + "A" * 40 + " and Alice Rivera",
        ),
    ],
)
def test_stream_restorer_split_token_edge_cases(chunks: list[str], expected: str) -> None:
    mapping = {
        "[PERSON_1]": "Alice Rivera",
        "[EMAIL_1]": "alice@acme.io",
    }
    restorer = StreamRestorer(mapping=mapping, max_placeholder_length=24)
    out = [restorer.feed(c) for c in chunks]
    out.append(restorer.flush())
    assert "".join(out) == expected


def test_stream_restorer_passthrough_when_mapping_empty() -> None:
    restorer = StreamRestorer(mapping={})
    assert restorer.feed("Fast [PERSON_1] path") == "Fast [PERSON_1] path"
    assert restorer.flush() == ""


def test_regex_detector_luhn_and_high_precision_patterns() -> None:
    sample = (
        "Email jane.doe@corp.org, SSN 123-45-6789, Phone (415) 555-0142, "
        "Valid Visa 4532-0151-1283-0366, Invalid Card 4532-0151-1283-0367, "
        "OpenAI key sk-testmockkey0000000000000000000000, IP 192.168.1.42"
    )
    entities = extract_regex_entities(sample)
    by_type = {(e.entity_type, e.value) for e in entities}

    assert ("EMAIL", "jane.doe@corp.org") in by_type
    assert ("SSN", "123-45-6789") in by_type
    assert ("PHONE", "(415) 555-0142") in by_type
    assert ("CREDIT_CARD", "4532-0151-1283-0366") in by_type
    assert ("CREDIT_CARD", "4532-0151-1283-0367") not in by_type
    assert ("API_KEY", "sk-testmockkey0000000000000000000000") in by_type
    assert ("IP_ADDRESS", "192.168.1.42") in by_type
    assert extract_regex_entities("") == []


@respx.mock
async def test_pii_redactor_deterministic_multi_turn_and_vault_roundtrip() -> None:
    respx.post("http://redact.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "red-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": (
                                '[{"label": "first_name", "text": "Dr. Elena Rostova"}, '
                                '{"label": "street_address", "text": "742 Evergreen Terrace"}]'
                            ),
                        },
                    }
                ],
            },
        )
    )

    vault = InMemoryPIIVault(default_ttl_seconds=300)
    cfg = PIIRedactionSection(endpoint="http://redact.test/v1", regex_fallback=True)
    messages = [
        ChatMessage(
            role="user",
            content=[
                ContentPart(
                    type="text",
                    text=(
                        "Hi, I am Dr. Elena Rostova at elena@cern.ch "
                        "living at 742 Evergreen Terrace."
                    ),
                )
            ],
        ),
        ChatMessage(
            role="assistant",
            content="Hello Dr. Elena Rostova, I noted elena@cern.ch.",
        ),
        ChatMessage(
            role="user",
            content="Please draft a bio for Dr. Elena Rostova (elena@cern.ch).",
        ),
    ]

    async with httpx.AsyncClient() as client:
        redactor = PIIRedactor(cfg, vault, client)
        assert redactor.enabled is True
        res = await redactor.redact_messages(messages, request_id="req_multi")

    for msg in res.messages:
        txt = msg.extract_text()
        assert "Dr. Elena Rostova" not in txt
        assert "elena@cern.ch" not in txt
        assert "742 Evergreen Terrace" not in txt

    assert "[PERSON_1]" in res.messages[0].extract_text()
    assert "[PERSON_1]" in res.messages[2].extract_text()
    assert "[EMAIL_1]" in res.messages[0].extract_text()
    assert "[EMAIL_1]" in res.messages[2].extract_text()
    assert "[ADDRESS_1]" in res.messages[0].extract_text()

    stored = await vault.retrieve("req_multi")
    restored = restore_text("Draft for [PERSON_1] ([EMAIL_1]) at [ADDRESS_1].", stored)
    assert restored == "Draft for Dr. Elena Rostova (elena@cern.ch) at 742 Evergreen Terrace."


@respx.mock
async def test_pii_redactor_disabled_fail_closed_and_health_fallback() -> None:
    vault = InMemoryPIIVault()
    async with httpx.AsyncClient() as client:
        disabled = PIIRedactor(PIIRedactionSection(enabled=False), vault, client)
        res = await disabled.redact_messages(
            [ChatMessage(role="user", content="alice@acme.io")], request_id="r_dis"
        )
        assert res.redacted_count == 0
        assert await disabled.health_check() is True

    respx.post("http://redact.test/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("timeout")
    )
    respx.get("http://redact.test/health").mock(return_value=httpx.Response(404))
    respx.get("http://redact.test/v1/models").mock(return_value=httpx.Response(200))

    fail_closed_cfg = PIIRedactionSection(
        endpoint="http://redact.test/v1",
        on_timeout="fail_closed",
    )
    async with httpx.AsyncClient() as client:
        redactor = PIIRedactor(fail_closed_cfg, vault, client)
        assert await redactor.health_check() is True
        with pytest.raises(BackendUnavailableError):
            await redactor.redact_messages(
                [ChatMessage(role="user", content="alice@acme.io")],
                request_id="r_fc",
            )


@respx.mock
async def test_pii_redactor_falls_back_to_regex_on_model_timeout() -> None:
    respx.post("http://redact.test/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("Redact server busy")
    )
    vault = InMemoryPIIVault()
    cfg = PIIRedactionSection(
        endpoint="http://redact.test/v1",
        timeout_ms=100,
        regex_fallback=True,
        on_timeout="regex_only",
    )
    async with httpx.AsyncClient() as client:
        redactor = PIIRedactor(cfg, vault, client)
        res = await redactor.redact_messages(
            [ChatMessage(role="user", content="My SSN is 123-45-6789 and email is bob@corp.io")],
            request_id="req_regex_fb",
        )

    assert res.used_fallback is True
    assert res.redacted_count == 2
    redacted_text = res.messages[0].extract_text()
    assert "123-45-6789" not in redacted_text
    assert "bob@corp.io" not in redacted_text
    assert "[SSN_1]" in redacted_text
    assert "[EMAIL_1]" in redacted_text
