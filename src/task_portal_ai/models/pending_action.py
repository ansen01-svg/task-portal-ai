from typing import Any, Literal
from uuid import UUID

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import BaseTable

ActionStatus = Literal["pending", "done", "failed", "cancelled"]


class PendingAction(BaseTable):
    """A change the assistant proposed. It runs only when the user clicks Confirm."""

    __tablename__ = "pending_actions"

    conversation_id: Mapped[UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    user_id: Mapped[int] = mapped_column(index=True)
    tool: Mapped[str] = mapped_column(String(50))
    input: Mapped[dict[str, Any]] = mapped_column(JSONB)
    summary: Mapped[str] = mapped_column(String(500))
    status: Mapped[ActionStatus] = mapped_column(String(20), default="pending")
    result: Mapped[str | None] = mapped_column(Text)
