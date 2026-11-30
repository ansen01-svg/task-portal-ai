import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.schemas.quick_add import QuickAddRequest, QuickAddResponse
from task_portal_ai.services import llm, portal
from task_portal_ai.services import quick_add as quick_add_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/quick-add", tags=["quick-add"])


@router.post("", response_model=QuickAddResponse)
async def quick_add(data: QuickAddRequest, user: CurrentUser):
    """Notes → task drafts for the user to review. Creates nothing."""
    today = datetime.now(ZoneInfo(data.timezone)).date()
    try:
        tasks = await quick_add_service.extract_tasks(user.token, data.team_id, data.text, today)
    except quick_add_service.TeamNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Team not found") from None
    except portal.PortalError as exc:
        logger.warning("Quick add: portal error %s %s", exc.status, exc.message)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable") from None
    except llm.LLMError:
        logger.exception("Quick add: model failed")
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Could not read the notes. Please try again."
        ) from None
    return QuickAddResponse(tasks=tasks)
