"""Unit tests for Privoid-Router-34M neural weight loading, fallback telemetry, and policy."""

from __future__ import annotations

import json
import logging
from io import StringIO
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from privoid_gateway.config import PrivoidConfig
from privoid_gateway.pipeline.router import ComplexityRouter
from privoid_gateway.schemas.internal import PolicyViolationError
from privoid_gateway.schemas.openai import ChatCompletionRequest, ChatMessage
from privoid_gateway.telemetry.logging import configure_logging


def _create_mini_safetensors_router_fixture(folder: Path, *, head_bias: float) -> None:
    """Write a valid miniature PrivoidRouter fixture (safetensors, config, tokenizer)."""
    folder.mkdir(parents=True, exist_ok=True)
    d_model = 16
    n_layers = 2
    n_heads = 2
    ffn_dim = 32
    vocab_size = 32

    cfg = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "ffn_dim": ffn_dim,
        "max_pos": 64,
        "architecture": "PrivoidRouter",
        "max_len": 32,
        "threshold": 0.5,
    }
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "hello": 3,
        "world": 4,
        "prove": 5,
        "theorem": 6,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()  # type: ignore[assignment]
    tok.save(str(folder / "tokenizer.json"))

    rng = np.random.default_rng(42)
    tensors: dict[str, np.ndarray] = {
        "encoder.tok_emb.weight": rng.normal(0.0, 0.02, (vocab_size, d_model)).astype(np.float32),
        "encoder.norm.weight": np.ones((d_model,), dtype=np.float32),
        "head.1.weight": np.zeros((d_model, d_model), dtype=np.float32),
        "head.1.bias": np.zeros((d_model,), dtype=np.float32),
        "head.4.weight": np.zeros((1, d_model), dtype=np.float32),
        "head.4.bias": np.asarray([head_bias], dtype=np.float32),
    }
    for idx in range(n_layers):
        prefix = f"encoder.blocks.{idx}"
        tensors[f"{prefix}.n1.weight"] = np.ones((d_model,), dtype=np.float32)
        tensors[f"{prefix}.n2.weight"] = np.ones((d_model,), dtype=np.float32)
        tensors[f"{prefix}.attn.qkv.weight"] = rng.normal(0.0, 0.02, (3 * d_model, d_model)).astype(
            np.float32
        )
        tensors[f"{prefix}.attn.o.weight"] = rng.normal(0.0, 0.02, (d_model, d_model)).astype(
            np.float32
        )
        tensors[f"{prefix}.mlp.w1.weight"] = rng.normal(0.0, 0.02, (ffn_dim, d_model)).astype(
            np.float32
        )
        tensors[f"{prefix}.mlp.w2.weight"] = rng.normal(0.0, 0.02, (d_model, ffn_dim)).astype(
            np.float32
        )
        tensors[f"{prefix}.mlp.w3.weight"] = rng.normal(0.0, 0.02, (ffn_dim, d_model)).astype(
            np.float32
        )

    save_file(tensors, str(folder / "model.safetensors"))


async def test_router_loads_neural_safetensors_weights_and_routes(
    sample_config: PrivoidConfig,
    tmp_path: Path,
) -> None:
    model_subdir = tmp_path / "Privoid-Router-34M"
    # Positive head bias (+3.0) -> sigmoid(3.0) ~= 0.9526 >= threshold -> cloud
    _create_mini_safetensors_router_fixture(model_subdir, head_bias=3.0)

    cfg = sample_config.model_copy(deep=True)
    cfg.models_dir = str(tmp_path)
    cfg.router.hf_filename = "model.safetensors"
    cfg.router.frontier_threshold = 0.50

    router = ComplexityRouter(cfg)
    assert router.backend_mode == "neural_34m"

    decision = await router.route(
        ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="hello world")],
        ),
        request_id="req_neural_cloud",
    )
    assert decision.router_mode == "neural_34m"
    assert decision.target == "cloud"
    assert decision.complexity_score > 0.90
    assert decision.reason.startswith("neural_34m:above_threshold")

    # Negative head bias (-3.0) -> sigmoid(-3.0) ~= 0.0474 < threshold -> local
    _create_mini_safetensors_router_fixture(model_subdir, head_bias=-3.0)
    router_local = ComplexityRouter(cfg)
    assert router_local.backend_mode == "neural_34m"
    dec_local = await router_local.route(
        ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="prove theorem")],
        ),
        request_id="req_neural_local",
    )
    assert dec_local.router_mode == "neural_34m"
    assert dec_local.target == "local"
    assert dec_local.complexity_score < 0.10


async def test_router_emits_warning_and_exposes_heuristic_fallback_when_weights_missing(
    sample_config: PrivoidConfig,
) -> None:
    configure_logging(log_level="INFO", json_logs=True)
    buf = StringIO()
    root_logger = logging.getLogger()
    handler = logging.StreamHandler(buf)
    if root_logger.handlers:
        handler.setFormatter(root_logger.handlers[0].formatter)
    root_logger.addHandler(handler)

    try:
        router = ComplexityRouter(sample_config)
        assert router.backend_mode == "heuristic_fallback"

        req = ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="Hello! What is the capital of France?")],
        )
        decision = await router.route(req, request_id="req_simple")
    finally:
        root_logger.removeHandler(handler)

    logs = buf.getvalue()
    assert "router_weights_missing_using_heuristic_fallback" in logs
    assert '"router_backend": "heuristic_fallback"' in logs
    assert decision.target == "local"
    assert decision.router_mode == "heuristic_fallback"
    assert decision.model_used == "qwen2.5-3b-instruct"


async def test_router_routes_complex_architecture_prompt_to_cloud(
    sample_config: PrivoidConfig,
) -> None:
    router = ComplexityRouter(sample_config)
    complex_prompt = """
    Design a multi-tenant distributed consensus engine using Raft with Byzantine fault tolerance
    extensions and prove linearizability step-by-step under network partitions.
    1. Provide formal verification invariants and asymptotic complexity trade-offs.
    2. Include lock-free Rust ring buffer implementation with memory ordering proofs:
    ```rust
    pub struct ConsensusLog<T> { entries: Vec<T> }
    ```
    3. Analyze race condition and deadlock recovery paths across 5 regions.
    """
    req = ChatCompletionRequest(
        model="privoid-auto",
        messages=[ChatMessage(role="user", content=complex_prompt)],
        tools=[{"type": "function", "function": {"name": "check_invariant"}}],
    )
    decision = await router.route(req, request_id="req_complex")
    assert decision.target == "cloud"
    assert decision.model_used == "gpt-4o"
    assert decision.complexity_score >= sample_config.router.frontier_threshold


async def test_router_virtual_model_aliases(sample_config: PrivoidConfig) -> None:
    router = ComplexityRouter(sample_config)

    forced_local = await router.route(
        ChatCompletionRequest(
            model="privoid-local",
            messages=[
                ChatMessage(
                    role="user",
                    content=(
                        "Prove Raft linearizability theorem step-by-step with formal verification."
                    ),
                )
            ],
        ),
        request_id="req_force_local",
    )
    assert forced_local.target == "local"
    assert forced_local.reason == "forced_local_alias"

    forced_cloud = await router.route(
        ChatCompletionRequest(
            model="privoid-cloud",
            messages=[ChatMessage(role="user", content="Hi")],
        ),
        request_id="req_force_cloud",
    )
    assert forced_cloud.target == "cloud"
    assert forced_cloud.reason == "forced_cloud_alias"


async def test_router_non_intercept_and_disabled_branches(sample_config: PrivoidConfig) -> None:
    no_intercept = sample_config.model_copy(deep=True)
    no_intercept.gateway.intercept_all_models = False
    router = ComplexityRouter(no_intercept)

    explicit_local = await router.route(
        ChatCompletionRequest(
            model="qwen2.5-3b-instruct",
            messages=[ChatMessage(role="user", content="Hello")],
        ),
        request_id="r_exp_local",
    )
    assert explicit_local.target == "local"
    assert explicit_local.reason == "explicit_local_model"

    explicit_cloud = await router.route(
        ChatCompletionRequest(
            model="claude-3-7-sonnet",
            messages=[ChatMessage(role="user", content="Hello")],
        ),
        request_id="r_exp_cloud",
    )
    assert explicit_cloud.target == "cloud"
    assert explicit_cloud.model_used == "claude-3-7-sonnet"

    disabled_cfg = sample_config.model_copy(deep=True)
    disabled_cfg.router.enabled = False
    disabled_router = ComplexityRouter(disabled_cfg)
    assert disabled_router.backend_mode == "disabled"
    dec_disabled = await disabled_router.route(
        ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="Anything")],
        ),
        request_id="r_disabled",
    )
    assert dec_disabled.target == "local"
    assert dec_disabled.router_mode == "disabled"


@respx.mock
async def test_router_external_http_endpoint_and_fallback(sample_config: PrivoidConfig) -> None:
    ext_cfg = sample_config.model_copy(deep=True)
    ext_cfg.router.endpoint = "http://router-svc.test/classify"

    respx.post("http://router-svc.test/classify").mock(
        return_value=httpx.Response(200, json={"score": 0.91})
    )
    async with httpx.AsyncClient() as client:
        router = ComplexityRouter(ext_cfg, http_client=client)
        assert router.backend_mode == "http_endpoint"
        dec = await router.route(
            ChatCompletionRequest(
                model="privoid-auto",
                messages=[ChatMessage(role="user", content="Hi")],
            ),
            request_id="r_ext_ok",
        )
        assert dec.target == "cloud"
        assert dec.router_mode == "http_endpoint"

    respx.post("http://router-svc.test/classify").mock(
        side_effect=httpx.ConnectError("unreachable")
    )
    async with httpx.AsyncClient() as client:
        router_fb = ComplexityRouter(ext_cfg, http_client=client)
        dec_fb = await router_fb.route(
            ChatCompletionRequest(
                model="privoid-auto",
                messages=[ChatMessage(role="user", content="Hi there")],
            ),
            request_id="r_ext_fb",
        )
        assert dec_fb.target == "local"
        assert dec_fb.router_mode == "heuristic_fallback"


def test_router_cpu_feature_length_tiers() -> None:
    assert ComplexityRouter.score_features_cpu("") == 0.05
    medium = ComplexityRouter.score_features_cpu("word " * 80)
    large = ComplexityRouter.score_features_cpu("word " * 180)
    very_large = ComplexityRouter.score_features_cpu("word " * 400)
    assert medium < large < very_large


async def test_router_local_only_mode_blocks_privoid_cloud_with_403(
    sample_config: PrivoidConfig,
) -> None:
    local_cfg = sample_config.model_copy(deep=True)
    local_cfg.gateway.mode = "local_only"
    router = ComplexityRouter(local_cfg)

    auto_dec = await router.route(
        ChatCompletionRequest(
            model="gpt-4o",
            messages=[
                ChatMessage(
                    role="user",
                    content=(
                        "Prove Byzantine consensus theorem with distributed formal verification."
                    ),
                )
            ],
        ),
        request_id="req_local_auto",
    )
    assert auto_dec.target == "local"
    assert auto_dec.reason == "mode_local_only"

    with pytest.raises(PolicyViolationError) as exc_info:
        await router.route(
            ChatCompletionRequest(
                model="privoid-cloud",
                messages=[ChatMessage(role="user", content="Hello")],
            ),
            request_id="req_forbidden_cloud",
        )
    assert exc_info.value.status_code == 403
