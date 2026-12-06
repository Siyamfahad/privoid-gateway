"""Ephemeral PII token vault with Redis primary storage and automatic in-memory TTL fallback."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import RedisError

from privoid_gateway.telemetry.logging import get_logger

logger = get_logger(__name__)


class VaultCipher:
    """Lightweight stdlib authenticated stream cipher (PBKDF2-SHA256 + HMAC-SHA256).

    Provides defense-in-depth encryption for ephemeral PII mappings stored in Redis
    without requiring external C cryptographic dependencies.
    """

    def __init__(self, secret: str) -> None:
        self._enabled = bool(secret)
        self._secret_bytes = secret.encode("utf-8")

    @property
    def enabled(self) -> bool:
        return self._enabled

    def serialize(self, mapping: dict[str, str]) -> str:
        raw_bytes = json.dumps(mapping, ensure_ascii=False).encode("utf-8")
        if not self._enabled:
            return raw_bytes.decode("utf-8")

        nonce = os.urandom(16)
        enc_key = hashlib.pbkdf2_hmac("sha256", self._secret_bytes, nonce + b"enc", 10_000, 32)
        mac_key = hashlib.pbkdf2_hmac("sha256", self._secret_bytes, nonce + b"mac", 10_000, 32)

        ciphertext = self._xor_keystream(raw_bytes, enc_key, nonce)
        tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
        envelope = base64.urlsafe_b64encode(nonce + tag + ciphertext).decode("ascii")
        return f"enc:v1:{envelope}"

    def deserialize(self, payload: str) -> dict[str, str]:
        if not payload.startswith("enc:v1:"):
            parsed: dict[str, Any] = json.loads(payload)
            return {str(k): str(v) for k, v in parsed.items()}

        if not self._enabled:
            msg = "Encrypted vault entry encountered without vault.encryption_secret configured."
            raise ValueError(msg)

        decoded = base64.urlsafe_b64decode(payload.removeprefix("enc:v1:").encode("ascii"))
        nonce, tag, ciphertext = decoded[:16], decoded[16:48], decoded[48:]
        enc_key = hashlib.pbkdf2_hmac("sha256", self._secret_bytes, nonce + b"enc", 10_000, 32)
        mac_key = hashlib.pbkdf2_hmac("sha256", self._secret_bytes, nonce + b"mac", 10_000, 32)

        expected_tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected_tag):
            msg = "Vault entry HMAC verification failed."
            raise ValueError(msg)

        plaintext = self._xor_keystream(ciphertext, enc_key, nonce)
        parsed_enc: dict[str, Any] = json.loads(plaintext.decode("utf-8"))
        return {str(k): str(v) for k, v in parsed_enc.items()}

    @staticmethod
    def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
        out = bytearray(len(data))
        offset = 0
        counter = 0
        while offset < len(data):
            block = hashlib.sha256(key + nonce + counter.to_bytes(8, "big")).digest()
            chunk_len = min(len(block), len(data) - offset)
            for idx in range(chunk_len):
                out[offset + idx] = data[offset + idx] ^ block[idx]
            offset += chunk_len
            counter += 1
        return bytes(out)


class AbstractPIIVault(ABC):
    """Abstract interface for ephemeral request-scoped PII placeholder mappings."""

    @abstractmethod
    async def store(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        """Persist placeholder -> raw value mapping for a request with TTL."""

    @abstractmethod
    async def retrieve(self, request_id: str) -> dict[str, str]:
        """Retrieve placeholder -> raw value mapping, or empty dict if expired/missing."""

    @abstractmethod
    async def delete(self, request_id: str) -> None:
        """Explicitly purge a request's PII mapping."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if vault storage is operational."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying connections/resources."""


class InMemoryPIIVault(AbstractPIIVault):
    """Asyncio-safe in-memory TTL dictionary for ephemeral PII mappings (TTLVault)."""

    def __init__(
        self,
        default_ttl_seconds: int = 300,
        encryption_secret: str = "",
        max_entries: int = 50_000,
    ) -> None:
        self._default_ttl = default_ttl_seconds
        self._cipher = VaultCipher(encryption_secret)
        self._max_entries = max_entries
        self._store: dict[str, tuple[float, str]] = {}
        self._lock = asyncio.Lock()

    async def store(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        if not mapping:
            return
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        expires_at = time.monotonic() + max(1, ttl)
        serialized = self._cipher.serialize(mapping)

        async with self._lock:
            self._evict_expired_unlocked(time.monotonic())
            if len(self._store) >= self._max_entries:
                oldest_key = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest_key, None)
            self._store[request_id] = (expires_at, serialized)

    async def retrieve(self, request_id: str) -> dict[str, str]:
        now = time.monotonic()
        async with self._lock:
            entry = self._store.get(request_id)
            if entry is None:
                return {}
            expires_at, serialized = entry
            if now >= expires_at:
                self._store.pop(request_id, None)
                return {}
        return self._cipher.deserialize(serialized)

    async def delete(self, request_id: str) -> None:
        async with self._lock:
            self._store.pop(request_id, None)

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        async with self._lock:
            self._store.clear()

    def _evict_expired_unlocked(self, now: float) -> None:
        expired_keys = [k for k, (exp, _) in self._store.items() if now >= exp]
        for key in expired_keys:
            self._store.pop(key, None)


# Alias matching architecture spec naming
TTLVault = InMemoryPIIVault


class RedisPIIVault(AbstractPIIVault):
    """Redis-backed ephemeral PII vault with automatic graceful fallback to TTLVault."""

    def __init__(
        self,
        redis_url: str,
        default_ttl_seconds: int = 300,
        key_prefix: str = "privoid:vault:",
        encryption_secret: str = "",
        redis_client: Redis | None = None,
    ) -> None:
        self._redis_url = redis_url
        self._default_ttl = default_ttl_seconds
        self._key_prefix = key_prefix
        self._cipher = VaultCipher(encryption_secret)
        self._fallback = InMemoryPIIVault(
            default_ttl_seconds=default_ttl_seconds,
            encryption_secret=encryption_secret,
        )
        self._redis: Redis = redis_client or Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=1.5,
            socket_timeout=1.5,
        )
        self._degraded = False

    @property
    def is_degraded(self) -> bool:
        """True if Redis failed recently and requests fell back to in-memory TTLVault."""
        return self._degraded

    def _key(self, request_id: str) -> str:
        return f"{self._key_prefix}{request_id}"

    async def store(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        if not mapping:
            return
        ttl = max(1, self._default_ttl if ttl_seconds is None else ttl_seconds)
        serialized = self._cipher.serialize(mapping)
        try:
            await self._redis.setex(self._key(request_id), ttl, serialized)
            self._degraded = False
        except (RedisError, OSError) as exc:
            if not self._degraded:
                logger.warning(
                    "redis_vault_unavailable_using_memory_fallback",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                )
            self._degraded = True
            await self._fallback.store(request_id, mapping, ttl_seconds=ttl)

    async def retrieve(self, request_id: str) -> dict[str, str]:
        try:
            raw = await self._redis.get(self._key(request_id))
            if raw is not None:
                self._degraded = False
                return self._cipher.deserialize(str(raw))
        except (RedisError, OSError) as exc:
            self._degraded = True
            logger.warning(
                "redis_vault_retrieve_fallback",
                request_id=request_id,
                error_type=type(exc).__name__,
            )
        return await self._fallback.retrieve(request_id)

    async def delete(self, request_id: str) -> None:
        try:
            await self._redis.delete(self._key(request_id))
        except (RedisError, OSError):
            self._degraded = True
        await self._fallback.delete(request_id)

    async def health_check(self) -> bool:
        try:
            pong = await self._redis.ping()
            self._degraded = not bool(pong)
            return bool(pong)
        except (RedisError, OSError):
            self._degraded = True
            return False

    async def close(self) -> None:
        with contextlib.suppress(RedisError, OSError):
            await self._redis.aclose()
        await self._fallback.close()


def create_vault(
    *,
    redis_enabled: bool,
    redis_url: str,
    ttl_seconds: int,
    key_prefix: str = "privoid:vault:",
    encryption_secret: str = "",
) -> AbstractPIIVault:
    """Factory creating RedisPIIVault when enabled, otherwise InMemoryPIIVault."""
    if not redis_enabled or not redis_url:
        return InMemoryPIIVault(
            default_ttl_seconds=ttl_seconds,
            encryption_secret=encryption_secret,
        )
    return RedisPIIVault(
        redis_url=redis_url,
        default_ttl_seconds=ttl_seconds,
        key_prefix=key_prefix,
        encryption_secret=encryption_secret,
    )
