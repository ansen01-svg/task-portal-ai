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
DOWNLOAD_TIMEOUT_SECONDS = 60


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


async def download(token: str, path: str, *, max_bytes: int) -> bytes:
    """Gets a file as the user. Node answers with the file itself or with JSON holding a
    short-lived signed link ({"data": {"url": ...}}), which we then fetch without the token.
    Raises PortalError."""
    return await _download({"Authorization": f"Bearer {token}"}, path, max_bytes)


async def internal_download(path: str, *, max_bytes: int) -> bytes:
    """Same as download, but with the internal key (indexing; no user). Raises PortalError."""
    if settings.internal_api_key is None:
        raise PortalError(503, "INTERNAL_API_KEY is not set")
    return await _download(
        {"X-Internal-Key": settings.internal_api_key.get_secret_value()}, path, max_bytes
    )


async def _download(headers: dict[str, str], path: str, max_bytes: int) -> bytes:
    try:
        async with httpx.AsyncClient(
            base_url=settings.portal_api_url,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
            transport=transport,
            headers=headers,
            follow_redirects=True,
        ) as client:
            r = await client.get(path)
            if r.is_success and r.headers.get("content-type", "").startswith("application/json"):
                url = (r.json().get("data") or {}).get("url")
                if not url:
                    raise PortalError(502, "The portal sent no file link")
                async with httpx.AsyncClient(
                    transport=transport, timeout=DOWNLOAD_TIMEOUT_SECONDS
                ) as storage:
                    r = await storage.get(url)
    except httpx.HTTPError as exc:
        raise PortalError(503, "The task portal is not reachable right now") from exc
    if r.is_error:
        raise PortalError(r.status_code, f"Could not download the file ({r.status_code})")
    if len(r.content) > max_bytes:
        raise PortalError(413, f"The file is larger than {max_bytes // 1024 // 1024} MB")
    return r.content
