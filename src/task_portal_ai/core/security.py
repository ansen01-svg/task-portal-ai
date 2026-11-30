from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from task_portal_ai.core.config import settings


@dataclass(frozen=True)
class PortalUser:
    """The logged-in portal user, taken from the Node API's access token.

    `token` is kept so tools can call the Node API as this user (Node enforces permissions).
    """

    id: int
    role: int
    token: str


def decode_access_token(token: str) -> PortalUser | None:
    """Verify a token issued by task-portal-api. Returns None if it's invalid or expired."""
    try:
        payload = jwt.decode(
            token,
            settings.access_token_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
        )
        return PortalUser(id=int(payload["id"]), role=int(payload["role"]), token=token)
    except jwt.InvalidTokenError, KeyError, TypeError, ValueError:
        return None


def mint_access_token(user_id: int, role: int, ttl: timedelta = timedelta(minutes=5)) -> str:
    """A short-lived portal token, shaped exactly like Node's signAccessToken.

    Used only by the MCP server: a personal access token proves who the user is, and this
    lets the tools call Node as that user, so Node's team permissions still apply.
    """
    now = datetime.now(UTC)
    payload = {
        "id": user_id,
        "role": role,
        "iat": now,
        "exp": now + ttl,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
    }
    return jwt.encode(
        payload, settings.access_token_secret.get_secret_value(), algorithm=settings.jwt_algorithm
    )
