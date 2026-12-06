"""Unit tests for Privoid-Router-34M complexity routing, virtual aliases, and mode policy."""

from __future__ import annotations

import httpx
import pytest
import respx

from privoid_gateway.config import PrivoidConfig
from privoid_gateway.pipeline.router import ComplexityRouter
from privoid_gateway.schemas.internal import PolicyViolationError
from privoid_gateway.schemas.openai import ChatCompletionRequest, ChatMessage


async def test_router_routes_simple_prompt_to_local(sample_config: PrivoidConfig) -> None:
    router = ComplexityRouter(sample_config)
    req = ChatCompletionRequest(
        model="privoid-auto",
        messages=[ChatMessage(role="user", content="Hello! What is the capital of France?")],
    )
    decision = await router.route(req, request_id="req_simple")
    assert decision.target == "local"
    assert decision.model_used == "qwen2.5-3b-instruct"
    assert decision.complexity_score < sample_config.router.frontier_threshold
    assert decision.latency_ms < 50.0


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
    dec_disabled = await disabled_router.route(
        ChatCompletionRequest(
            model="privoid-auto",
            messages=[ChatMessage(role="user", content="Anything")],
        ),
        request_id="r_disabled",
    )
    assert dec_disabled.target == "local"
    assert dec_disabled.reason == "router_disabled_default_local"


@respx.mock
async def test_router_external_http_endpoint_and_fallback(sample_config: PrivoidConfig) -> None:
    ext_cfg = sample_config.model_copy(deep=True)
    ext_cfg.router.endpoint = "http://router-svc.test/classify"

    respx.post("http://router-svc.test/classify").mock(
        return_value=httpx.Response(200, json={"score": 0.91})
    )
    async with httpx.AsyncClient() as client:
        router = ComplexityRouter(ext_cfg, http_client=client)
        dec = await router.route(
            ChatCompletionRequest(
                model="privoid-auto",
                messages=[ChatMessage(role="user", content="Hi")],
            ),
            request_id="r_ext_ok",
        )
        assert dec.target == "cloud"

    # Now simulate endpoint failure -> falls back to fast CPU scorer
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
