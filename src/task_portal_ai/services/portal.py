"""Client for task-portal-api (Node). The Node API is the source of truth for tasks.

Every user call carries the user's own access token, so Node applies its normal
permission rules and logs changes as that user. This service never touches MySQL directly.
The only exception is internal_request (indexing), which uses the shared internal key.
"""

from typing import Any

import httpx

from task_portal_ai.core.config import settings

# Tests swap this for an httpx.MockTransport
transport: httpx.AsyncBaseTransport | None = None

INTERNAL_TIMEOUT_SECONDS = 30


class PortalError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


async def _send(
    method: str,
    path: str,
    *,
    headers: dict[str, str],
    timeout: float,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> Any:
    async with httpx.AsyncClient(
        base_url=settings.portal_api_url, timeout=timeout, transport=transport, headers=headers
    ) as client:
        try:
            r = await client.request(method, path, params=params, json=json)
        except httpx.HTTPError as exc:
            raise PortalError(503, "The task portal is not reachable right now") from exc

    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.is_error:
        # Node errors look like {"status": false, "message": "..."}
        message = body.get("message") if isinstance(body, dict) else None
        raise PortalError(r.status_code, message or f"Portal error {r.status_code}")
    return body


async def request(
    token: str,
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> Any:
    """Calls Node as the user and returns the parsed JSON body. Raises PortalError."""
    return await _send(
        method,
        path,
        headers={"Authorization": f"Bearer {token}"},
        timeout=settings.portal_timeout_seconds,
        params=params,
        json=json,
    )


async def internal_request(method: str, path: str) -> Any:
    """Calls Node's /internal endpoints (no user; used for indexing). Raises PortalError."""
    if settings.internal_api_key is None:
        raise PortalError(503, "INTERNAL_API_KEY is not set")
    return await _send(
        method,
        path,
        headers={"X-Internal-Key": settings.internal_api_key.get_secret_value()},
        timeout=INTERNAL_TIMEOUT_SECONDS,
    )
