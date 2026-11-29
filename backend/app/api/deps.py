from app.core.roles import STAFF_ROLES, Role

from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token, token_revocation_key
from app.db.session import get_db
from app.models.user import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


async def get_current_user(
    request: Request,
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    credentials_error = HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_access_token(token)
        user_id = UUID(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise credentials_error

    token_id = payload.get("jti")
    expires_at = payload.get("exp")
    if (
        not isinstance(token_id, str)
        or not token_id
        or not isinstance(expires_at, (int, float))
        or isinstance(expires_at, bool)
    ):
        raise credentials_error

    try:
        is_revoked = await request.app.state.rate_limit_redis.get(
            token_revocation_key(token_id)
        )
    except RedisError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Authentication is temporarily unavailable.",
        ) from exc
    if is_revoked is not None:
        raise credentials_error

    user = await db.get(User, user_id)
    if user is None or not user.is_active:
        raise credentials_error
    return user

def require_roles(*roles: str):
    async def checker(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Not enough permissions")
        return user

    return checker


require_admin = require_roles(Role.admin.value)
require_staff = require_roles(*STAFF_ROLES)   # staff and admin
