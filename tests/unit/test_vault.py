"""Unit tests for InMemoryPIIVault (TTLVault), VaultCipher, and RedisPIIVault fallback."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from privoid_gateway.pipeline.vault import (
    InMemoryPIIVault,
    RedisPIIVault,
    TTLVault,
    VaultCipher,
    create_vault,
)


async def test_in_memory_vault_store_retrieve_delete() -> None:
    vault = TTLVault(default_ttl_seconds=60, encryption_secret="super-secret")
    mapping = {"[PERSON_1]": "Ada Lovelace", "[EMAIL_1]": "ada@analytical.engine"}

    await vault.store("req_1", mapping)
    loaded = await vault.retrieve("req_1")
    assert loaded == mapping

    await vault.delete("req_1")
    assert await vault.retrieve("req_1") == {}
    await vault.close()


async def test_in_memory_vault_ttl_expiration() -> None:
    vault = InMemoryPIIVault(default_ttl_seconds=1)
    await vault.store("req_ttl", {"[PHONE_1]": "415-555-0199"}, ttl_seconds=1)
    assert await vault.retrieve("req_ttl") == {"[PHONE_1]": "415-555-0199"}

    await asyncio.sleep(1.05)
    assert await vault.retrieve("req_ttl") == {}


def test_vault_cipher_authenticated_encryption_detects_tampering() -> None:
    cipher = VaultCipher("secret-passphrase")
    encoded = cipher.serialize({"[SSN_1]": "123-45-6789"})
    assert encoded.startswith("enc:v1:")
    assert "123-45-6789" not in encoded

    assert cipher.deserialize(encoded) == {"[SSN_1]": "123-45-6789"}

    # Tamper with ciphertext
    tampered = encoded[:-4] + ("AAAA" if not encoded.endswith("AAAA") else "BBBB")
    with pytest.raises(ValueError):
        cipher.deserialize(tampered)


async def test_redis_vault_graceful_fallback_when_redis_down() -> None:
    broken_redis = AsyncMock()
    broken_redis.setex.side_effect = RedisConnectionError("Connection refused")
    broken_redis.get.side_effect = RedisConnectionError("Connection refused")
    broken_redis.ping.side_effect = RedisConnectionError("Connection refused")
    broken_redis.delete.side_effect = RedisConnectionError("Connection refused")

    vault = RedisPIIVault(
        redis_url="redis://unreachable:6379/0",
        default_ttl_seconds=60,
        encryption_secret="SecretKey123",
        redis_client=broken_redis,
    )

    mapping = {"[PERSON_1]": "Grace Hopper"}
    await vault.store("req_fallback", mapping)
    assert vault.is_degraded is True
    assert await vault.health_check() is False

    # Still retrieves cleanly from the automatic in-memory fallback!
    restored = await vault.retrieve("req_fallback")
    assert restored == mapping

    await vault.delete("req_fallback")
    assert await vault.retrieve("req_fallback") == {}
    await vault.close()


async def test_redis_vault_primary_path_when_healthy() -> None:
    storage: dict[str, str] = {}
    mock_redis = AsyncMock()

    async def _setex(key: str, _ttl: int, val: str) -> bool:
        storage[key] = val
        return True

    async def _get(key: str) -> str | None:
        return storage.get(key)

    mock_redis.setex.side_effect = _setex
    mock_redis.get.side_effect = _get
    mock_redis.ping.return_value = True

    vault = RedisPIIVault(
        redis_url="redis://healthy:6379/0",
        default_ttl_seconds=120,
        encryption_secret="vault-enc",
        redis_client=mock_redis,
    )

    await vault.store("req_ok", {"[EMAIL_1]": "alan@bletchley.uk"})
    assert vault.is_degraded is False
    assert await vault.health_check() is True
    assert await vault.retrieve("req_ok") == {"[EMAIL_1]": "alan@bletchley.uk"}


def test_create_vault_factory() -> None:
    mem = create_vault(redis_enabled=False, redis_url="redis://localhost:6379/0", ttl_seconds=60)
    assert isinstance(mem, InMemoryPIIVault)

    red = create_vault(redis_enabled=True, redis_url="redis://localhost:6379/0", ttl_seconds=60)
    assert isinstance(red, RedisPIIVault)
