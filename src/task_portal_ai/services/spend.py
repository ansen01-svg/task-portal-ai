"""Daily spend caps. Every model call reports its cost here (llm.usage_hook); the LLM routes
refuse new requests once today's total, or this person's total, has reached its cap.

A call that is already running is never cut off, so a day can end a little over the cap."""

import asyncio
import logging
from contextvars import ContextVar
from datetime import date, datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.core.config import settings
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models.ai_spend import AiSpend
from task_portal_ai.services import llm
from task_portal_ai.services.pricing import calculate_cost

logger = logging.getLogger(__name__)

# Whose request this is, so the cost of its model calls can be booked to them
_user_id: ContextVar[int | None] = ContextVar("spend_user_id", default=None)
_pending: set[asyncio.Task] = set()  # keeps background writes from being garbage collected


def today() -> date:
    return datetime.now(ZoneInfo(settings.spend_timezone)).date()


async def _add(user_id: int, cost: Decimal) -> None:
    try:
        async with AsyncSessionLocal() as db:
            stmt = insert(AiSpend).values(day=today(), user_id=user_id, cost_usd=cost)
            await db.execute(
                stmt.on_conflict_do_update(
                    index_elements=[AiSpend.day, AiSpend.user_id],
                    set_={"cost_usd": AiSpend.cost_usd + cost},
                )
            )
            await db.commit()
    except Exception:
        logger.exception("Could not record AI spend")  # never fail a request over bookkeeping


def _record(model: str, input_t: int, output_t: int, cache_write: int, cache_read: int) -> None:
    user_id = _user_id.get()
    cost = calculate_cost(model, input_t, output_t, cache_write, cache_read)
    if user_id is None or not cost:
        return
    task = asyncio.create_task(_add(user_id, cost))
    _pending.add(task)
    task.add_done_callback(_pending.discard)


llm.usage_hook = _record


async def enforce_daily_limit(user: CurrentUser, db: DbSession) -> None:
    """Route dependency for every endpoint that calls the model."""
    _user_id.set(user.id)
    if not settings.daily_limit_usd and not settings.daily_user_limit_usd:
        return
    rows = (
        await db.execute(select(AiSpend.user_id, AiSpend.cost_usd).where(AiSpend.day == today()))
    ).all()
    total = sum((cost for _, cost in rows), Decimal(0))
    mine = sum((cost for uid, cost in rows if uid == user.id), Decimal(0))
    if settings.daily_user_limit_usd and mine >= settings.daily_user_limit_usd:
        logger.warning("Daily limit: user %s is at $%s", user.id, mine)
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "You have reached today's AI limit. Try again tomorrow.",
        )
    if settings.daily_limit_usd and total >= settings.daily_limit_usd:
        logger.warning("Daily limit: everyone is at $%s", total)
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "The team has reached today's AI limit. Try again tomorrow.",
        )
