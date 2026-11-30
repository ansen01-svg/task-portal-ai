from datetime import datetime
from typing import Literal

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import BaseTable

TokenScope = Literal["read", "read_write"]


class McpToken(BaseTable):
    """A personal access token for MCP clients (Claude Desktop / Code).

    Only the SHA-256 hash is stored; the token itself is shown once when created.
    """

    __tablename__ = "mcp_tokens"

    user_id: Mapped[int] = mapped_column(index=True)
    role: Mapped[int]  # portal role when the token was created (put into the minted JWT)
    name: Mapped[str] = mapped_column(String(100))
    scope: Mapped[TokenScope] = mapped_column(String(20), default="read")
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    prefix: Mapped[str] = mapped_column(String(16))  # shown in the list, e.g. "tpai_3fK9a"
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
