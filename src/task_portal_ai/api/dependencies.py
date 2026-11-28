from typing import Annotated
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.core.config import settings
from task_portal_ai.core.security import PortalUser, decode_access_token
from task_portal_ai.db.database import get_db

UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

DbSession = Annotated[AsyncSession, Depends(get_db)]


def verify_origin(request: Request) -> None:
    """CSRF protection for cookie auth: reject browser writes from untrusted origins."""
    if request.method not in UNSAFE_METHODS:
        return
    origin = request.headers.get("origin")
    if origin is None:
        return  # non-browser client (curl, Node server-to-server) — can't carry a victim's cookie
    if origin in settings.cors_origins or urlparse(origin).netloc == request.headers.get("host"):
        return
    raise HTTPException(status.HTTP_403_FORBIDDEN, "Origin not allowed")


def get_current_user(request: Request) -> PortalUser:
    """Same lookup order as the Node API: Bearer header first, then the portal cookie."""
    token = request.cookies.get(settings.auth_cookie_name)
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:]

    user = decode_access_token(token) if token else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    return user


CurrentUser = Annotated[PortalUser, Depends(get_current_user)]
