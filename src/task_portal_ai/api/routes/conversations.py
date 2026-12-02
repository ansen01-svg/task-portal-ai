from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.schemas.action import PendingActionResponse
from task_portal_ai.schemas.conversation import ConversationDetail, ConversationSummary
from task_portal_ai.services import actions as action_service
from task_portal_ai.services import conversation as conversation_service

router = APIRouter(prefix="/conversations", tags=["conversations"])

NOT_FOUND = HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


@router.get("", response_model=list[ConversationSummary])
async def list_conversations(
    user: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    project_id: int | None = None,
):
    return await conversation_service.list_conversations(db, user.id, limit, offset, project_id)


@router.get("/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(conversation_id: UUID, user: CurrentUser, db: DbSession):
    try:
        conversation = await conversation_service.get_conversation(db, user.id, conversation_id)
    except conversation_service.ConversationNotFoundError:
        raise NOT_FOUND from None
    detail = ConversationDetail.model_validate(conversation)
    pending = await action_service.list_pending(db, user.id, conversation_id)
    detail.pending_actions = [PendingActionResponse.model_validate(a) for a in pending]
    return detail


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: UUID, user: CurrentUser, db: DbSession):
    try:
        await conversation_service.delete_conversation(db, user.id, conversation_id)
    except conversation_service.ConversationNotFoundError:
        raise NOT_FOUND from None
