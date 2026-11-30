"""Personal access tokens for the MCP server: create, list, revoke, verify."""

import hashlib
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.models import McpToken
from task_portal_ai.models.mcp_token import TokenScope

PREFIX = "tpai_"
MAX_ACTIVE_TOKENS = 10
LAST_USED_EVERY = timedelta(minutes=5)  # don't write on every request


class TooManyTokensError(Exception):
    pass


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _active(now: datetime):
    return (McpToken.revoked_at.is_(None), McpToken.expires_at > now)


async def create(
    db: AsyncSession, user_id: int, role: int, name: str, scope: TokenScope, days: int
) -> tuple[McpToken, str]:
    """Returns (row, plain token). The plain token is never stored."""
    now = datetime.now(UTC)
    active = await list_active(db, user_id)
    if len(active) >= MAX_ACTIVE_TOKENS:
        raise TooManyTokensError

    token = PREFIX + secrets.token_urlsafe(32)
    row = McpToken(
        user_id=user_id,
        role=role,
        name=name.strip(),
        scope=scope,
        token_hash=hash_token(token),
        prefix=token[:10],
        expires_at=now + timedelta(days=days),
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row, token


async def list_active(db: AsyncSession, user_id: int) -> list[McpToken]:
    rows = await db.scalars(
        select(McpToken)
        .where(McpToken.user_id == user_id, *_active(datetime.now(UTC)))
        .order_by(McpToken.created_at.desc())
    )
    return list(rows.all())


async def revoke(db: AsyncSession, user_id: int, token_id: UUID) -> bool:
    result = await db.execute(
        update(McpToken)
        .where(McpToken.id == token_id, McpToken.user_id == user_id, McpToken.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )
    await db.commit()
    return result.rowcount > 0  # type: ignore[attr-defined]


async def verify(db: AsyncSession, token: str) -> McpToken | None:
    """The active token row for this plain token, or None."""
    if not token.startswith(PREFIX):
        return None
    now = datetime.now(UTC)
    row = await db.scalar(
        select(McpToken).where(McpToken.token_hash == hash_token(token), *_active(now))
    )
    if row is None:
        return None
    if row.last_used_at is None or now - row.last_used_at > LAST_USED_EVERY:
        row.last_used_at = now
        await db.commit()
    return row
