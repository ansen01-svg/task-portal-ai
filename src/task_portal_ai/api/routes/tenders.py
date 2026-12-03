import logging

from fastapi import APIRouter, Depends, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.core.config import settings
from task_portal_ai.schemas.draft import DraftRequest, DraftResponse
from task_portal_ai.schemas.eligibility import EligibilityRequest, EligibilityResponse
from task_portal_ai.schemas.tender import TenderExtractRequest, TenderExtractResponse
from task_portal_ai.services import eligibility as eligibility_service
from task_portal_ai.services import llm, portal, tender_draft, tender_extract
from task_portal_ai.services.pricing import calculate_cost
from task_portal_ai.services.spend import enforce_daily_limit

logger = logging.getLogger(__name__)


def _cost(usage: llm.Usage):
    return calculate_cost(
        settings.chat_model,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_write_tokens,
        usage.cache_read_tokens,
    )


DailyLimit = Depends(enforce_daily_limit)
router = APIRouter(prefix="/tenders", tags=["tenders"])


@router.post("/extract", response_model=TenderExtractResponse, dependencies=[DailyLimit])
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

    cost = _cost(usage)
    logger.info("Tender extract: project %s, %s files, cost %s", data.project_id, len(used), cost)
    return TenderExtractResponse(
        details=details,
        files_used=used,
        files_skipped=skipped,
        cost_usd=float(cost) if cost is not None else None,
    )


@router.post("/eligibility", response_model=EligibilityResponse, dependencies=[DailyLimit])
async def eligibility(data: EligibilityRequest, user: CurrentUser):
    """Checks the saved tender's eligibility conditions against the chosen companies.

    Needs an admin (companies and their records are admin only; Node refuses anyone else).
    Saves nothing: the client shows the result and saves what the admin confirms through Node."""
    usage = llm.Usage()
    try:
        companies = await eligibility_service.check_project(
            user.token, data.project_id, data.company_ids, usage
        )
    except tender_extract.TenderInputError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except portal.PortalError as exc:
        if exc.status in (401, 403, 404):
            raise HTTPException(exc.status, exc.message) from None
        logger.warning("Eligibility: portal error %s %s", exc.status, exc.message)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable") from None
    except llm.LLMError:
        logger.exception("Eligibility: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not run the check") from None

    cost = _cost(usage)
    logger.info(
        "Eligibility: project %s, %s companies, cost %s", data.project_id, len(companies), cost
    )
    return EligibilityResponse(
        companies=companies, cost_usd=float(cost) if cost is not None else None
    )


@router.post("/draft", response_model=DraftResponse, dependencies=[DailyLimit])
async def draft(data: DraftRequest, user: CurrentUser):
    """Drafts one section of the bid response for review. Saves nothing.

    With a company, its records are used: that needs an admin (Node refuses anyone else)."""
    usage = llm.Usage()
    try:
        result = await tender_draft.draft_section(
            user.token, data.project_id, data.section, data.company_id, data.instructions, usage
        )
    except tender_extract.TenderInputError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except portal.PortalError as exc:
        if exc.status in (401, 403, 404):
            raise HTTPException(exc.status, exc.message) from None
        logger.warning("Draft: portal error %s %s", exc.status, exc.message)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable") from None
    except llm.LLMError:
        logger.exception("Draft: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not write the draft") from None

    cost = _cost(usage)
    logger.info("Draft: project %s, %s, cost %s", data.project_id, data.section, cost)
    result.cost_usd = float(cost) if cost is not None else None
    return result
