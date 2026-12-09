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
    cfg = PIIRedactionSection(
        engine="llm_server",
        endpoint="http://redact.test/v1",
        regex_fallback=True,
    )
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
        engine="llm_server",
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
        engine="llm_server",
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


async def test_pii_redactor_onnx_engine_with_mocked_classifier_and_fallback() -> None:
    from unittest.mock import MagicMock

    from privoid_gateway.pipeline.redact import DetectedEntity

    vault = InMemoryPIIVault()
    cfg = PIIRedactionSection(engine="onnx", regex_fallback=True)

    async with httpx.AsyncClient() as client:
        # 1. Without ONNX weights on disk -> falls back cleanly to regex
        redactor = PIIRedactor(cfg, vault, client, models_dir="./nonexistent_ner_dir")
        assert redactor.backend_mode == "regex_fallback"
        assert await redactor.health_check() is True
        res_fb = await redactor.redact_messages(
            [ChatMessage(role="user", content="Ping alice@acme.io today")],
            request_id="req_onnx_fb",
        )
        assert res_fb.used_fallback is True
        assert "[EMAIL_1]" in res_fb.messages[0].extract_text()

        # 2. With active ONNX NER runtime -> combines neural NER + regex in <15ms
        mock_ner = MagicMock()
        mock_ner.extract.return_value = [
            DetectedEntity(entity_type="PERSON", value="Evelyn Vance"),
            DetectedEntity(entity_type="COMPANY_NAME", value="Acme Corp"),
        ]
        redactor._onnx_ner = mock_ner
        redactor._backend_mode = "onnx_ner"
        res_onnx = await redactor.redact_messages(
            [
                ChatMessage(
                    role="user",
                    content="Meet Evelyn Vance at Acme Corp (evelyn@acme.io).",
                )
            ],
            request_id="req_onnx_ok",
        )
        assert res_onnx.used_fallback is False
        assert res_onnx.redacted_count == 3
        scrubbed = res_onnx.messages[0].extract_text()
        assert "Evelyn Vance" not in scrubbed
        assert "Acme Corp" not in scrubbed
        assert "evelyn@acme.io" not in scrubbed
        assert "[PERSON_1]" in scrubbed
        assert "[COMPANY_NAME_1]" in scrubbed
        assert "[EMAIL_1]" in scrubbed


def test_onnx_token_classifier_ner_bio_span_merging_and_word_boundaries(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from pathlib import Path
    from unittest.mock import MagicMock

    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from privoid_gateway.pipeline.redact import OnnxTokenClassifierNER

    folder = Path(str(tmp_path)) / "bert-base-NER"
    onnx_dir = folder / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_file = onnx_dir / "model_quantized.onnx"
    onnx_file.write_bytes(b"fake-onnx-header")

    cfg = {
        "id2label": {
            "0": "O",
            "1": "B-MISC",
            "2": "I-MISC",
            "3": "B-PER",
            "4": "I-PER",
            "5": "B-ORG",
            "6": "I-ORG",
            "7": "B-LOC",
            "8": "I-LOC",
        }
    }
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    vocab = {
        "[UNK]": 0,
        "Meet": 1,
        "Dr": 2,
        ".": 3,
        "Clara": 4,
        "Oswald": 5,
        "at": 6,
        "Acme": 7,
        "Corp": 8,
        "in": 9,
        "Austin": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()  # type: ignore[assignment]
    tok.save(str(folder / "tokenizer.json"))

    # Tokens for "Meet Dr . Clara Oswald at Acme Corp in Austin":
    # 0:Meet(O), 1:Dr(B-PER), 2:.(O bridge), 3:Clara(I-PER), 4:Oswald(I-PER),
    # 5:at(O), 6:Acme(B-ORG), 7:Corp(I-ORG), 8:in(O), 9:Austin(B-LOC)
    tag_seq = [0, 3, 0, 4, 4, 0, 5, 6, 0, 7]
    logits = np.zeros((1, len(tag_seq), 9), dtype=np.float32)
    for idx, label_id in enumerate(tag_seq):
        logits[0, idx, label_id] = 10.0

    fake_sess = MagicMock()
    inp_ids = MagicMock()
    inp_ids.name = "input_ids"
    inp_mask = MagicMock()
    inp_mask.name = "attention_mask"
    inp_tt = MagicMock()
    inp_tt.name = "token_type_ids"
    fake_sess.get_inputs.return_value = [inp_ids, inp_mask, inp_tt]
    fake_sess.run.return_value = [logits]

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: fake_sess)

    ner = OnnxTokenClassifierNER(
        onnx_path=onnx_file,
        config_path=folder / "config.json",
        tokenizer_path=folder / "tokenizer.json",
    )
    assert ner.extract("   ") == []
    entities = ner.extract("Meet Dr. Clara Oswald at Acme Corp in Austin")
    pairs = [(e.entity_type, e.value) for e in entities]
    assert ("PERSON", "Dr. Clara Oswald") in pairs
    assert ("COMPANY_NAME", "Acme Corp") in pairs
    assert ("ADDRESS", "Austin") in pairs
