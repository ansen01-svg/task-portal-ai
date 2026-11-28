"""Client for task-portal-api (Node). The Node API is the source of truth for tasks.

Every call carries the user's own access token, so Node applies its normal permission
rules and logs changes as that user. This service never touches MySQL directly.
"""

from typing import Any

import httpx

from task_portal_ai.core.config import settings

# Tests swap this for an httpx.MockTransport
transport: httpx.AsyncBaseTransport | None = None


class PortalError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


async def request(
    token: str,
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json: dict[str, Any] | None = None,
) -> Any:
    """Calls Node and returns the parsed JSON body. Raises PortalError on any failure."""
    async with httpx.AsyncClient(
        base_url=settings.portal_api_url,
        timeout=settings.portal_timeout_seconds,
        transport=transport,
        headers={"Authorization": f"Bearer {token}"},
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
