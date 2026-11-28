from dataclasses import dataclass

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
