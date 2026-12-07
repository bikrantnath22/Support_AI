"""Idempotency key derivation and distributed Redis locking for write actions."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_RELEASE_LOCK_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


def derive_idempotency_key(
    *,
    customer_id: uuid.UUID,
    order_id: uuid.UUID,
    action_type: str,
    client_request_id: str | None = None,
    bucket_seconds: int = 900,
    now_epoch: int | None = None,
) -> str:
    """Build a deterministic customer- and order-scoped idempotency key."""
    cleaned_req = (client_request_id or "").strip()
    if cleaned_req:
        scope = f"req:{cleaned_req[:120]}"
    else:
        epoch = now_epoch if now_epoch is not None else int(time.time())
        bucket = epoch // max(1, bucket_seconds)
        scope = f"bucket:{bucket}"

    raw = f"{customer_id}:{order_id}:{action_type}:{scope}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:48]
    return f"idem_{digest}"


@asynccontextmanager
async def acquire_idempotency_lock(
    redis: Redis | None,
    idempotency_key: str,
    *,
    ttl_ms: int = 5000,
    wait_attempts: int = 10,
    retry_delay_seconds: float = 0.05,
) -> AsyncIterator[None]:
    """Serialize concurrent duplicate write requests sharing an idempotency key."""
    if redis is None:
        yield
        return

    lock_key = f"supportai:idem-lock:v1:{idempotency_key}"
    token = str(uuid.uuid4())
    acquired = False

    try:
        for _ in range(max(1, wait_attempts)):
            acquired = bool(await redis.set(lock_key, token, nx=True, px=ttl_ms))
            if acquired:
                break
            await asyncio.sleep(retry_delay_seconds)
    except RedisError as exc:
        logger.warning(
            "IDEMPOTENCY_REDIS_LOCK_UNAVAILABLE error=%s",
            type(exc).__name__,
        )

    try:
        yield
    finally:
        if acquired:
            try:
                await redis.eval(_RELEASE_LOCK_SCRIPT, 1, lock_key, token)
            except RedisError as exc:
                logger.warning(
                    "IDEMPOTENCY_REDIS_UNLOCK_FAILED error=%s",
                    type(exc).__name__,
                )
