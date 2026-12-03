import logging
from datetime import datetime
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.schemas.quick_add import QuickAddResponse
from task_portal_ai.services import llm, portal
from task_portal_ai.services import quick_add as quick_add_service
from task_portal_ai.services.spend import enforce_daily_limit

logger = logging.getLogger(__name__)

DailyLimit = Depends(enforce_daily_limit)
router = APIRouter(prefix="/quick-add", tags=["quick-add"])

TEXT_MAX = 10_000


@router.post("", response_model=QuickAddResponse, dependencies=[DailyLimit])
async def quick_add(
    user: CurrentUser,
    team_id: Annotated[int, Form()],
    text: Annotated[str, Form(max_length=TEXT_MAX)] = "",
    timezone: Annotated[str, Form()] = "Asia/Kolkata",
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    """Notes and/or files (PDF, images, .docx) → task drafts to review. Creates nothing.
    Files are read in memory and never stored."""
    try:
        today = datetime.now(ZoneInfo(timezone)).date()
    except ZoneInfoNotFoundError, ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Invalid timezone") from None

    uploads = files or []
    if len(uploads) > quick_add_service.MAX_FILES:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Up to {quick_add_service.MAX_FILES} files at a time"
        )
    # Read one byte past the limit, so a huge upload is never held in memory whole
    raw = [
        (u.filename or "file", await u.read(quick_add_service.MAX_FILE_BYTES + 1)) for u in uploads
    ]
    try:
        file_text, attachments = quick_add_service.read_files(raw)
    except quick_add_service.FileError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None

    notes = "\n\n".join(part for part in (text.strip(), file_text) if part)
    if not notes and not attachments:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Add some notes or a file")

    try:
        tasks = await quick_add_service.extract_tasks(
            user.token, team_id, notes, today, attachments
        )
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
