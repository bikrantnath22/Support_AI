"""Redis-backed fixed-window limits for public and AI-intensive API calls."""

from __future__ import annotations

import hashlib
import logging
import time

from fastapi import Request
from redis.asyncio import Redis
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from app.core.config import settings
from app.core.security import decode_access_token


logger = logging.getLogger(__name__)

_INCREMENT_WINDOW = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return {count, redis.call('TTL', KEYS[1])}
"""


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _verified_user_id(request: Request) -> str | None:
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        return None

    try:
        subject = decode_access_token(token.strip()).get("sub")
    except Exception:
        return None
    return subject if isinstance(subject, str) and subject else None


def _identity_hash(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Apply broad API limits and tighter limits to login, registration, and chat."""

    async def dispatch(self, request: Request, call_next) -> Response:
        if (
            not settings.RATE_LIMIT_ENABLED
            or not request.url.path.startswith("/api/")
        ):
            return await call_next(request)

        window_seconds = max(1, settings.RATE_LIMIT_WINDOW_SECONDS)
        now = int(time.time())
        window_id = now // window_seconds
        retry_after = max(1, window_seconds - now % window_seconds)
        client_ip = _client_ip(request)
        path = request.url.path.rstrip("/")
        method = request.method.upper()

        if method == "POST" and path == "/api/auth/login":
            scope = "login"
            limit = settings.RATE_LIMIT_LOGIN_REQUESTS
            buckets = [(scope, client_ip)]
        elif method == "POST" and path == "/api/auth/register":
            scope = "register"
            limit = settings.RATE_LIMIT_REGISTER_REQUESTS
            buckets = [(scope, client_ip)]
        elif method == "POST" and (
            path == "/api/chat/sessions"
            or (
                path.startswith("/api/chat/sessions/")
                and path.endswith("/messages")
            )
        ):
            scope = "chat"
            limit = settings.RATE_LIMIT_CHAT_REQUESTS
            buckets = [("chat-ip", client_ip)]
            user_id = _verified_user_id(request)
            if user_id:
                buckets.append(("chat-user", user_id))
        else:
            scope = "api"
            limit = settings.RATE_LIMIT_DEFAULT_REQUESTS
            buckets = [(scope, client_ip)]

        redis: Redis = request.app.state.rate_limit_redis
        try:
            for bucket_scope, identity in buckets:
                key = (
                    f"supportai:rate-limit:v1:{bucket_scope}:"
                    f"{_identity_hash(identity)}:{window_id}"
                )
                result = await redis.eval(
                    _INCREMENT_WINDOW,
                    1,
                    key,
                    window_seconds + 1,
                )
                count = int(result[0])
                if count > limit:
                    return JSONResponse(
                        status_code=429,
                        content={
                            "detail": "Too many requests. Please try again shortly."
                        },
                        headers={
                            "Retry-After": str(retry_after),
                            "X-RateLimit-Limit": str(limit),
                            "X-RateLimit-Remaining": "0",
                        },
                    )
        except Exception as exc:
            logger.warning(
                "RATE_LIMIT_BACKEND_UNAVAILABLE error=%s fail_open=%s",
                type(exc).__name__,
                settings.RATE_LIMIT_FAIL_OPEN,
            )
            if not settings.RATE_LIMIT_FAIL_OPEN:
                return JSONResponse(
                    status_code=503,
                    content={
                        "detail": "Request protection is temporarily unavailable."
                    },
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)
        response.headers.setdefault("X-RateLimit-Limit", str(limit))
        return response
