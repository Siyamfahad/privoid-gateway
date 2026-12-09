"""Shared pytest fixtures for offline unit and integration testing."""

from __future__ import annotations

import pytest

from privoid_gateway.config import (
    BackendsSection,
    CloudBackendSection,
    GatewaySection,
    GuardSection,
    LocalBackendSection,
    PIIRedactionSection,
    PrivoidConfig,
    RouterSection,
    VaultSection,
)
from privoid_gateway.pipeline.vault import InMemoryPIIVault


@pytest.fixture
def sample_config() -> PrivoidConfig:
    """Standard hybrid PrivoidConfig pointing at mockable HTTP endpoints."""
    return PrivoidConfig(
        gateway=GatewaySection(
            host="127.0.0.1",
            port=8000,
            mode="hybrid",
            intercept_all_models=True,
            api_keys=["test-privoid-key"],
            log_level="INFO",
            json_logs=True,
        ),
        models_dir="./nonexistent_models_dir_for_tests",
        guard=GuardSection(
            enabled=True,
            endpoint="http://guard.test/v1",
            model_name="privoid-guard-0.8b",
            threshold=0.75,
            timeout_ms=1000,
            on_timeout="fail_closed",
        ),
        pii_redaction=PIIRedactionSection(
            enabled=True,
            engine="llm_server",
            endpoint="http://redact.test/v1",
            model_name="privoid-redact-4b",
            timeout_ms=1500,
            regex_fallback=True,
            max_placeholder_length=32,
            on_timeout="regex_only",
        ),
        vault=VaultSection(
            redis_url="redis://localhost:6379/0",
            redis_enabled=False,
            ttl_seconds=300,
            encryption_secret="unit-test-vault-secret",
        ),
        router=RouterSection(
            enabled=True,
            frontier_threshold=0.60,
        ),
        backends=BackendsSection(
            local=LocalBackendSection(
                base_url="http://local-llm.test/v1",
                api_key="local-key",
                default_model="qwen2.5-3b-instruct",
                timeout_seconds=10.0,
                max_retries=0,
            ),
            cloud=CloudBackendSection(
                provider="openai_compat",
                base_url="https://cloud-llm.test/v1",
                api_key="sk-cloud-test-secret-key-1234567890",
                default_model="gpt-4o",
                timeout_seconds=10.0,
                max_retries=1,
                input_cost_per_1m_usd=2.50,
                output_cost_per_1m_usd=10.00,
            ),
        ),
    )


@pytest.fixture
def memory_vault() -> InMemoryPIIVault:
    """Isolated encrypted in-memory TTLVault for tests."""
    return InMemoryPIIVault(default_ttl_seconds=120, encryption_secret="test-secret-key")
