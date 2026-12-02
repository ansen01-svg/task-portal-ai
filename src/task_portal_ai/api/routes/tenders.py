import logging

from fastapi import APIRouter, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.core.config import settings
from task_portal_ai.schemas.tender import TenderExtractRequest, TenderExtractResponse
from task_portal_ai.services import llm, portal, tender_extract
from task_portal_ai.services.pricing import calculate_cost

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tenders", tags=["tenders"])


@router.post("/extract", response_model=TenderExtractResponse)
async def extract(data: TenderExtractRequest, user: CurrentUser):
    """Reads a project's files and returns the tender's key facts for review.

    Saves nothing: the client shows the result and saves what the user confirms through Node."""
    usage = llm.Usage()
    try:
        details, used, skipped = await tender_extract.extract_from_project(
            user.token, data.project_id, data.file_ids, usage
        )
    except tender_extract.TenderInputError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except portal.PortalError as exc:
        if exc.status in (401, 403, 404):
            raise HTTPException(exc.status, exc.message) from None
        logger.warning("Tender extract: portal error %s %s", exc.status, exc.message)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable") from None
    except llm.LLMError:
        logger.exception("Tender extract: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not read the tender") from None

    cost = calculate_cost(settings.chat_model, usage.input_tokens, usage.output_tokens)
    logger.info("Tender extract: project %s, %s files, cost %s", data.project_id, len(used), cost)
    return TenderExtractResponse(
        details=details,
        files_used=used,
        files_skipped=skipped,
        cost_usd=float(cost) if cost is not None else None,
    )
