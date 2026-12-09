"""Configuration loader for Privoid Gateway (YAML + environment variable overrides)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

GatewayMode = Literal["hybrid", "local_only"]
TimeoutPolicy = Literal["fail_closed", "fail_open"]
RedactTimeoutPolicy = Literal["regex_only", "fail_closed", "fail_open"]
RedactEngine = Literal["onnx", "llm_server"]
CloudProvider = Literal["openai_compat", "anthropic"]


class GatewaySection(BaseModel):
    """Top-level HTTP server and routing policy settings."""

    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"  # noqa: S104
    port: int = Field(default=8000, ge=1, le=65535)
    mode: GatewayMode = "hybrid"
    intercept_all_models: bool = True
    api_keys: list[str] = Field(default_factory=list)
    log_level: str = "INFO"
    json_logs: bool = True

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        upper = value.upper().strip()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if upper not in allowed:
            msg = f"Invalid log_level '{value}'. Must be one of {sorted(allowed)}."
            raise ValueError(msg)
        return upper


class GuardSection(BaseModel):
    """Stage 1: Prompt-injection & jailbreak security gate configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    endpoint: str = "http://guard-server:8081/v1"
    model_name: str = "privoid-guard-0.8b"
    hf_repo: str = "Privoid-ai/Privoid-Guard-Qwen3.5-0.8B-GGUF"
    hf_filename: str = "Privoid-Guard-Qwen3.5-0.8B-Q4_K_M.gguf"
    threshold: float = Field(default=0.99, ge=0.0, le=1.0)
    timeout_ms: int = Field(default=1500, ge=50, le=60000)
    on_timeout: TimeoutPolicy = "fail_closed"


class PIIRedactionSection(BaseModel):
    """Stage 2: Reversible PII redaction & streaming restoration settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    engine: RedactEngine = "onnx"
    onnx_hf_repo: str = "Xenova/bert-base-NER"
    onnx_hf_filename: str = "onnx/model_quantized.onnx"
    onnx_config_filename: str = "config.json"
    onnx_tokenizer_filename: str = "tokenizer.json"
    endpoint: str = "http://redact-server:8082/v1"
    model_name: str = "privoid-redact-4b"
    hf_repo: str = "Privoid-ai/Privoid-Redact-4B-GGUF"
    hf_filename: str = "privoid-redact-qwen3-4b-instruct-2507-Q4_K_M.gguf"
    timeout_ms: int = Field(default=4000, ge=50, le=60000)
    regex_fallback: bool = True
    max_placeholder_length: int = Field(default=32, ge=12, le=128)
    on_timeout: RedactTimeoutPolicy = "regex_only"


class VaultSection(BaseModel):
    """Ephemeral PII mapping vault settings (Redis with automatic in-memory fallback)."""

    model_config = ConfigDict(extra="forbid")

    redis_url: str = "redis://redis:6379/0"
    redis_enabled: bool = True
    ttl_seconds: int = Field(default=300, ge=10, le=86400)
    key_prefix: str = "privoid:vault:"
    encryption_secret: str = ""


class RouterSection(BaseModel):
    """Stage 3: Smart complexity router (Privoid-Router-34M) configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    hf_repo: str = "Privoid-ai/Privoid-Router-34M"
    hf_filename: str = "model.safetensors"
    config_filename: str = "config.json"
    tokenizer_filename: str = "tokenizer.json"
    frontier_threshold: float = Field(default=0.585, ge=0.0, le=1.0)
    endpoint: str = ""
    timeout_ms: int = Field(default=250, ge=10, le=10000)


class LocalBackendSection(BaseModel):
    """Local OpenAI-compatible inference server (llama-server / vLLM)."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai_compat"] = "openai_compat"
    base_url: str = "http://local-llm:8083/v1"
    api_key: str = "local-no-key"
    default_model: str = "qwen2.5-3b-instruct"
    hf_repo: str = "Qwen/Qwen2.5-3B-Instruct-GGUF"
    hf_filename: str = "qwen2.5-3b-instruct-q4_k_m.gguf"
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=1, ge=0, le=5)


class CloudBackendSection(BaseModel):
    """Cloud frontier LLM backend (never initialized when gateway.mode == 'local_only')."""

    model_config = ConfigDict(extra="forbid")

    provider: CloudProvider = "openai_compat"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    default_model: str = "gpt-4o"
    timeout_seconds: float = Field(default=90.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    circuit_breaker_threshold: int = Field(default=5, ge=1, le=100)
    circuit_breaker_reset_seconds: float = Field(default=30.0, gt=0.0)
    input_cost_per_1m_usd: float = Field(default=2.50, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=10.00, ge=0.0)


class BackendsSection(BaseModel):
    """Container for local and cloud LLM backend definitions."""

    model_config = ConfigDict(extra="forbid")

    local: LocalBackendSection = Field(default_factory=LocalBackendSection)
    cloud: CloudBackendSection = Field(default_factory=CloudBackendSection)


class PrivoidConfig(BaseSettings):
    """Complete validated configuration for Privoid Gateway."""

    model_config = SettingsConfigDict(
        env_prefix="PRIVOID__",
        env_nested_delimiter="__",
        extra="ignore",
    )

    gateway: GatewaySection = Field(default_factory=GatewaySection)
    models_dir: str = "/models"
    guard: GuardSection = Field(default_factory=GuardSection)
    pii_redaction: PIIRedactionSection = Field(default_factory=PIIRedactionSection)
    vault: VaultSection = Field(default_factory=VaultSection)
    router: RouterSection = Field(default_factory=RouterSection)
    backends: BackendsSection = Field(default_factory=BackendsSection)


def _read_yaml_file(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        msg = f"Configuration file {path} must contain a top-level YAML mapping."
        raise ValueError(msg)
    return raw


def _apply_flat_env_overrides(data: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    """Apply ergonomic flat environment variable overrides onto raw YAML config."""
    merged: dict[str, Any] = {**data}

    gateway = dict(merged.get("gateway") or {})
    vault = dict(merged.get("vault") or {})
    backends = dict(merged.get("backends") or {})
    cloud = dict(backends.get("cloud") or {})

    if mode := environ.get("PRIVOID_MODE"):
        gateway["mode"] = mode.strip()

    if gateway_key := environ.get("PRIVOID_GATEWAY_API_KEY"):
        stripped = gateway_key.strip()
        if stripped:
            existing_keys = list(gateway.get("api_keys") or [])
            if stripped not in existing_keys:
                existing_keys.append(stripped)
            gateway["api_keys"] = existing_keys

    if redis_url := environ.get("REDIS_URL"):
        vault["redis_url"] = redis_url.strip()

    if models_dir := environ.get("PRIVOID_MODELS_DIR"):
        merged["models_dir"] = models_dir.strip()

    # Cloud provider API key overrides (precedence: matching provider key -> generic fallback)
    provider = str(cloud.get("provider", "openai_compat"))
    anthropic_key = environ.get("ANTHROPIC_API_KEY", "").strip()
    openai_key = environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = environ.get("GEMINI_API_KEY", "").strip()

    if provider == "anthropic" and anthropic_key:
        cloud["api_key"] = anthropic_key
    elif openai_key:
        cloud["api_key"] = openai_key
    elif gemini_key:
        cloud["api_key"] = gemini_key
    elif anthropic_key and not cloud.get("api_key"):
        cloud["provider"] = "anthropic"
        cloud["api_key"] = anthropic_key

    if gateway:
        merged["gateway"] = gateway
    if vault:
        merged["vault"] = vault
    if cloud:
        backends["cloud"] = cloud
    if backends:
        merged["backends"] = backends

    return merged


def load_config(
    config_path: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> PrivoidConfig:
    """Load and validate PrivoidConfig from YAML + environment variable overrides."""
    env = dict(os.environ) if environ is None else dict(environ)

    explicit_path = config_path or env.get("PRIVOID_CONFIG")
    yaml_data: dict[str, Any] = {}

    if explicit_path is not None:
        resolved = Path(explicit_path)
        if resolved.is_file():
            yaml_data = _read_yaml_file(resolved)
        elif config_path is not None or resolved.name != "privoid.yaml":
            msg = f"Privoid config file not found at '{resolved}'."
            raise FileNotFoundError(msg)
        else:
            for candidate in (Path("privoid.example.yaml"), Path("/app/privoid.example.yaml")):
                if candidate.is_file():
                    yaml_data = _read_yaml_file(candidate)
                    break
    else:
        default_yaml = Path("privoid.yaml")
        example_yaml = Path("privoid.example.yaml")
        if default_yaml.exists():
            yaml_data = _read_yaml_file(default_yaml)
        elif example_yaml.exists():
            yaml_data = _read_yaml_file(example_yaml)

    merged_data = _apply_flat_env_overrides(yaml_data, env)
    config = PrivoidConfig(**merged_data)

    # Enforce strict security invariant: strip cloud credentials in local_only mode
    if config.gateway.mode == "local_only":
        config.backends.cloud.api_key = ""

    return config
