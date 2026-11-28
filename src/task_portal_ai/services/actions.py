"""Human-in-the-loop for writes: the assistant proposes, the user confirms or cancels."""

import logging
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.core.security import PortalUser
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import Conversation, Message, PendingAction
from task_portal_ai.services import portal, tools

logger = logging.getLogger(__name__)


class ActionNotFoundError(Exception):
    pass


class ActionNotPendingError(Exception):
    pass


async def propose(
    user_id: int, conversation_id: UUID, tool: str, data: dict[str, Any]
) -> PendingAction:
    """Saves a proposed write. Own session: called from inside the streaming response."""
    data = dict(data)
    summary = str(data.pop("summary", "") or tool.replace("_", " "))[:500]
    async with AsyncSessionLocal() as db:
        action = PendingAction(
            conversation_id=conversation_id,
            user_id=user_id,
            tool=tool,
            input=data,
            summary=summary,
            status="pending",
        )
        db.add(action)
        await db.commit()
        await db.refresh(action)
        return action


async def _get_pending(db: AsyncSession, user_id: int, action_id: UUID) -> PendingAction:
    # Row lock, so a double click can't run the same change twice
    action = await db.scalar(
        select(PendingAction)
        .where(PendingAction.id == action_id, PendingAction.user_id == user_id)
        .with_for_update()
    )
    if action is None:
        raise ActionNotFoundError
    if action.status != "pending":
        raise ActionNotPendingError
    return action


async def _finish(db: AsyncSession, action: PendingAction, status: str, note: str) -> None:
    """Records the outcome, and adds it to the chat so the assistant knows what happened."""
    action.status = status  # type: ignore[assignment]
    action.result = note
    db.add(Message(conversation_id=action.conversation_id, role="assistant", content=note))
    await db.execute(
        update(Conversation)
        .where(Conversation.id == action.conversation_id)
        .values(updated_at=func.now())
    )
    await db.commit()


async def confirm(db: AsyncSession, user: PortalUser, action_id: UUID) -> PendingAction:
    action = await _get_pending(db, user.id, action_id)
    try:
        # Runs with the token of the user who clicked Confirm, never a stored one
        data = await tools.execute_write(user.token, action.tool, action.input)
    except portal.PortalError as exc:
        await _finish(db, action, "failed", f"❌ Not done: {action.summary}. {exc.message}")
        return action
    except Exception:
        logger.exception("Action %s failed", action.id)
        await _finish(db, action, "failed", f"❌ Not done: {action.summary}. Something went wrong.")
        return action

    code = f" ({data['task_code']})" if data.get("task_code") else ""
    await _finish(db, action, "done", f"✅ Done: {action.summary}{code}")
    return action


async def cancel(db: AsyncSession, user: PortalUser, action_id: UUID) -> PendingAction:
    action = await _get_pending(db, user.id, action_id)
    await _finish(db, action, "cancelled", f"Cancelled: {action.summary}")
    return action


async def list_pending(
    db: AsyncSession, user_id: int, conversation_id: UUID
) -> list[PendingAction]:
    rows = await db.scalars(
        select(PendingAction)
        .where(
            PendingAction.conversation_id == conversation_id,
            PendingAction.user_id == user_id,
            PendingAction.status == "pending",
        )
        .order_by(PendingAction.created_at)
    )
    return list(rows.all())
