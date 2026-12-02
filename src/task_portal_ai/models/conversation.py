from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import Index, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from task_portal_ai.db.base import BaseTable

if TYPE_CHECKING:
    from .message import Message


class Conversation(BaseTable):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_user_id_updated_at", "user_id", "updated_at"),)

    # Portal user id (MySQL users.id in the Node API). No FK: users live in the portal.
    user_id: Mapped[int] = mapped_column(index=True)
    title: Mapped[str | None] = mapped_column(String(255))
    # Set for a project assistant chat; None for the general assistant
    project_id: Mapped[int | None] = mapped_column(index=True)

    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.created_at",
    )
