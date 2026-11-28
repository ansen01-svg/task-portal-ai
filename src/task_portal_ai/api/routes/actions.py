from uuid import UUID

from fastapi import APIRouter, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.schemas.action import PendingActionResponse
from task_portal_ai.services import actions as action_service

router = APIRouter(prefix="/actions", tags=["actions"])


def _errors(exc: Exception) -> HTTPException:
    if isinstance(exc, action_service.ActionNotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, "Action not found")
    return HTTPException(status.HTTP_409_CONFLICT, "This action was already handled")


@router.post("/{action_id}/confirm", response_model=PendingActionResponse)
async def confirm_action(action_id: UUID, user: CurrentUser, db: DbSession):
    """Runs the proposed change in the portal as the current user."""
    try:
        return await action_service.confirm(db, user, action_id)
    except (action_service.ActionNotFoundError, action_service.ActionNotPendingError) as exc:
        raise _errors(exc) from None


@router.post("/{action_id}/cancel", response_model=PendingActionResponse)
async def cancel_action(action_id: UUID, user: CurrentUser, db: DbSession):
    try:
        return await action_service.cancel(db, user, action_id)
    except (action_service.ActionNotFoundError, action_service.ActionNotPendingError) as exc:
        raise _errors(exc) from None
