from typing import Any, cast
from uuid import UUID

from sqlalchemy import CursorResult, delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from task_portal_ai.models import Conversation


class ConversationNotFoundError(Exception):
    pass


async def list_conversations(
    db: AsyncSession, user_id: int, limit: int, offset: int, project_id: int | None = None
) -> list[Conversation]:
    """The general assistant's chats, or one project's chats when project_id is given."""
    rows = await db.scalars(
        select(Conversation)
        .where(
            Conversation.user_id == user_id,
            Conversation.project_id == project_id
            if project_id is not None
            else Conversation.project_id.is_(None),
        )
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(rows.all())


async def get_conversation(db: AsyncSession, user_id: int, conversation_id: UUID) -> Conversation:
    conversation = await db.scalar(
        select(Conversation)
        .where(Conversation.id == conversation_id, Conversation.user_id == user_id)
        .options(selectinload(Conversation.messages))
    )
    if conversation is None:
        raise ConversationNotFoundError
    return conversation


async def delete_conversation(db: AsyncSession, user_id: int, conversation_id: UUID) -> None:
    result = cast(
        "CursorResult[Any]",
        await db.execute(
            delete(Conversation).where(
                Conversation.id == conversation_id, Conversation.user_id == user_id
            )
        ),
    )
    if result.rowcount == 0:
        raise ConversationNotFoundError
    await db.commit()
