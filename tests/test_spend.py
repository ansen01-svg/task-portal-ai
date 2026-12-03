import asyncio
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from task_portal_ai.core.config import settings
from task_portal_ai.models.ai_spend import AiSpend
from task_portal_ai.services import llm, spend
from task_portal_ai.services.pricing import calculate_cost


def test_cost_counts_cache_tokens_at_their_own_rates() -> None:
    # sonnet: $2 in, $10 out per 1M. Write = 1.25x input, read = 0.1x input.
    cost = calculate_cost("claude-sonnet-5-5", 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost == Decimal("2") + Decimal("10") + Decimal("2.5") + Decimal("0.2")
    assert calculate_cost("claude-sonnet-5-5", 1_000_000, 0) == Decimal(2)
    assert calculate_cost("unknown-model", 1, 1, 1, 1) is None


def test_usage_counts_cache_tokens() -> None:
    usage = llm.Usage()
    api_usage = SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=100, cache_read_input_tokens=7
    )
    llm._count("claude-sonnet-5-5", api_usage, usage)
    llm._count("claude-sonnet-5-5", api_usage, usage)
    assert (usage.input_tokens, usage.output_tokens) == (20, 10)
    assert (usage.cache_write_tokens, usage.cache_read_tokens) == (200, 14)


def test_usage_without_cache_fields_counts_zero() -> None:
    usage = llm.Usage()
    llm._count("claude-haiku-5-5", SimpleNamespace(input_tokens=3, output_tokens=2), usage)
    assert (usage.cache_write_tokens, usage.cache_read_tokens) == (0, 0)


def test_system_prompt_and_last_message_are_marked_for_caching() -> None:
    assert llm._system("be brief")[0]["cache_control"] == llm.CACHE

    messages = [
        {"role": "user", "content": "first"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        },
        {"role": "user", "content": "last"},
    ]
    marked = llm._cache_last(messages)  # type: ignore[arg-type]
    assert marked[-1]["content"] == [{"type": "text", "text": "last", "cache_control": llm.CACHE}]
    assert marked[0] == messages[0]
    assert "cache_control" not in str(messages)  # the input is not changed

    blocks: Any = llm._cache_last(messages[:2])[-1]["content"]  # type: ignore[arg-type]
    assert "cache_control" not in blocks[0]
    assert blocks[1]["cache_control"] == llm.CACHE
    assert llm._cache_last([]) == []


class FakeDb:
    """Stands in for the session: returns today's (user_id, cost) rows."""

    def __init__(self, rows: list[tuple[int, Decimal]]) -> None:
        self.rows = rows

    async def execute(self, _query):
        return SimpleNamespace(all=lambda: self.rows)


def user(user_id: int = 1):
    return SimpleNamespace(id=user_id)


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch):
    def _set(everyone: int, one: int) -> None:
        monkeypatch.setattr(settings, "daily_limit_usd", Decimal(everyone))
        monkeypatch.setattr(settings, "daily_user_limit_usd", Decimal(one))

    return _set


async def test_under_the_caps_is_allowed(limits) -> None:
    limits(20, 5)
    db = FakeDb([(1, Decimal("4.99")), (2, Decimal("3"))])
    await spend.enforce_daily_limit(user(1), db)  # type: ignore[arg-type]


async def test_a_person_over_their_cap_is_refused_but_others_are_not(limits) -> None:
    limits(20, 5)
    db = FakeDb([(1, Decimal("5")), (2, Decimal("1"))])
    with pytest.raises(HTTPException) as exc:
        await spend.enforce_daily_limit(user(1), db)  # type: ignore[arg-type]
    assert exc.value.status_code == 429
    await spend.enforce_daily_limit(user(2), db)  # type: ignore[arg-type]


async def test_everyone_is_refused_once_the_team_cap_is_reached(limits) -> None:
    limits(10, 8)
    db = FakeDb([(1, Decimal("5")), (2, Decimal("5"))])
    with pytest.raises(HTTPException) as exc:
        await spend.enforce_daily_limit(user(3), db)  # type: ignore[arg-type]
    assert exc.value.status_code == 429


async def test_zero_means_no_cap(limits) -> None:
    limits(0, 0)
    await spend.enforce_daily_limit(user(1), FakeDb([(1, Decimal(999))]))  # type: ignore[arg-type]


async def test_model_calls_are_booked_to_the_requesting_user(
    limits, monkeypatch: pytest.MonkeyPatch
) -> None:
    limits(0, 0)
    booked: list[tuple[int, Decimal]] = []

    async def fake_add(user_id: int, cost: Decimal) -> None:
        booked.append((user_id, cost))

    monkeypatch.setattr(spend, "_add", fake_add)
    await spend.enforce_daily_limit(user(7), FakeDb([]))  # type: ignore[arg-type]

    assert llm.usage_hook is not None
    llm.usage_hook("claude-sonnet-5-5", 1_000_000, 0, 0, 0)
    llm.usage_hook("unknown-model", 1_000_000, 0, 0, 0)  # unpriced: not booked
    await asyncio.gather(*spend._pending)
    assert booked == [(7, Decimal(2))]


def test_the_table_is_per_day_and_user() -> None:
    assert [c.name for c in AiSpend.__table__.primary_key] == ["day", "user_id"]
