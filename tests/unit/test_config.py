"""Unit tests for YAML + environment variable configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from privoid_gateway.config import load_config


def test_load_example_yaml_defaults() -> None:
    cfg = load_config(config_path="privoid.example.yaml", environ={})
    assert cfg.gateway.port == 8000
    assert cfg.gateway.mode == "hybrid"
    assert cfg.guard.threshold == 0.99
    assert cfg.pii_redaction.enabled is True
    assert cfg.router.hf_filename == "model.safetensors"
    assert cfg.router.frontier_threshold == 0.585
    assert cfg.backends.local.default_model == "qwen2.5-3b-instruct"


def test_env_overrides_applied_cleanly(tmp_path: Path) -> None:
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        """
gateway:
  mode: "hybrid"
  api_keys: ["existing-key"]
  log_level: "debug"
vault:
  redis_url: "redis://old:6379/0"
backends:
  cloud:
    provider: "openai_compat"
""",
        encoding="utf-8",
    )

    env = {
        "PRIVOID_GATEWAY_API_KEY": "env-injected-key",
        "REDIS_URL": "redis://override-host:6379/2",
        "OPENAI_API_KEY": "sk-test-openai-override",
    }
    cfg = load_config(config_path=yaml_file, environ=env)
    assert cfg.gateway.log_level == "DEBUG"
    assert "existing-key" in cfg.gateway.api_keys
    assert "env-injected-key" in cfg.gateway.api_keys
    assert cfg.vault.redis_url == "redis://override-host:6379/2"
    assert cfg.backends.cloud.api_key == "sk-test-openai-override"


def test_local_only_mode_strips_cloud_api_key(tmp_path: Path) -> None:
    yaml_file = tmp_path / "local.yaml"
    yaml_file.write_text(
        """
gateway:
  mode: "local_only"
backends:
  cloud:
    api_key: "sk-should-be-wiped"
""",
        encoding="utf-8",
    )
    cfg = load_config(
        config_path=yaml_file,
        environ={"OPENAI_API_KEY": "sk-env-should-also-be-wiped"},
    )
    assert cfg.gateway.mode == "local_only"
    assert cfg.backends.cloud.api_key == ""


def test_anthropic_env_key_auto_configures_cloud_provider(tmp_path: Path) -> None:
    yaml_file = tmp_path / "anth.yaml"
    yaml_file.write_text("gateway:\n  mode: hybrid\n", encoding="utf-8")
    cfg = load_config(
        config_path=yaml_file,
        environ={"ANTHROPIC_API_KEY": "sk-ant-test-key-999"},
    )
    assert cfg.backends.cloud.provider == "anthropic"
    assert cfg.backends.cloud.api_key == "sk-ant-test-key-999"


def test_missing_explicit_config_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_config(config_path=missing, environ={})


def test_invalid_log_level_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("gateway:\n  log_level: TRACE_VERBOSE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid log_level"):
        load_config(config_path=bad_yaml, environ={})
