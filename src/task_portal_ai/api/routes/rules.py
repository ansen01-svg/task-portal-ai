import logging

from fastapi import APIRouter, Depends, HTTPException, status

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.schemas.rules import RuleParseRequest, RuleParseResult
from task_portal_ai.services import llm, portal, rules
from task_portal_ai.services.spend import enforce_daily_limit

logger = logging.getLogger(__name__)

DailyLimit = Depends(enforce_daily_limit)

router = APIRouter(prefix="/rules", tags=["rules"])


@router.post(
    "/parse",
    response_model=RuleParseResult,
    dependencies=[DailyLimit],
)
async def parse_rule(body: RuleParseRequest, user: CurrentUser):
    """An admin's words as a rule. Suggests only; the admin reviews and saves it."""
    try:
        name, definition, problem = await rules.parse_rule(user.token, body.team_id, body.text)
    except portal.PortalError as exc:
        if exc.status in (403, 404):
            raise HTTPException(exc.status, exc.message) from None
        logger.warning("Rule parse: portal error %s %s", exc.status, exc.message)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable") from None
    except llm.LLMError:
        logger.exception("Rule parse: model failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not read the rule") from None
    return RuleParseResult(name=name, definition=definition, problem=problem)
