import logging

from fastapi import APIRouter, Depends, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.schemas.suggest import DuplicateResults, EpicSuggestion, LabelSuggestions
from task_portal_ai.services import embeddings, llm, portal, suggest
from task_portal_ai.services.spend import enforce_daily_limit

logger = logging.getLogger(__name__)

DailyLimit = Depends(enforce_daily_limit)
router = APIRouter(prefix="/tasks", tags=["suggest"])


def _portal_error(exc: portal.PortalError) -> HTTPException:
    if exc.status in (403, 404):
        return HTTPException(exc.status, exc.message)
    logger.warning("Suggest: portal error %s %s", exc.status, exc.message)
    return HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable")


@router.post(
    "/{task_id}/suggest-labels", response_model=LabelSuggestions, dependencies=[DailyLimit]
)
async def suggest_labels(task_id: int, user: CurrentUser):
    """Labels from the task's team that fit it. Suggests only; applies nothing."""
    try:
        labels = await suggest.suggest_labels(user.token, task_id)
    except portal.PortalError as exc:
        raise _portal_error(exc) from None
    except llm.LLMError:
        logger.exception("Suggest labels: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not suggest labels") from None
    return LabelSuggestions(labels=labels)  # pyright: ignore[reportArgumentType]


@router.get("/{task_id}/duplicates", response_model=DuplicateResults)
async def find_duplicates(task_id: int, user: CurrentUser, db: DbSession):
    """Tasks in the same team that look like the same work."""
    try:
        tasks = await suggest.find_duplicates(db, user.token, task_id)
    except portal.PortalError as exc:
        raise _portal_error(exc) from None
    except embeddings.EmbeddingError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Search is not available right now"
        ) from None
    return DuplicateResults(tasks=tasks)  # pyright: ignore[reportArgumentType]


@router.post("/{task_id}/suggest-epic", response_model=EpicSuggestion, dependencies=[DailyLimit])
async def suggest_epic(task_id: int, user: CurrentUser):
    """The epic of the task's project that fits it, if any. Suggests only; applies nothing."""
    try:
        epic = await suggest.suggest_epic(user.token, task_id)
    except portal.PortalError as exc:
        raise _portal_error(exc) from None
    except llm.LLMError:
        logger.exception("Suggest epic: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not suggest an epic") from None
    return EpicSuggestion(epic=epic)  # pyright: ignore[reportArgumentType]
