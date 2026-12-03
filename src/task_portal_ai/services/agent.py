"""A small agent loop: gather → plan → check → one fix pass → the user approves.

The model only reads (read tools) and proposes a plan (structured output). Plain code checks
the plan, and nothing is written until the user approves it. Each kind of agent
(services/kickoff.py, services/rebalance.py) plugs in its prompts, plan schema, checks and
read tools through an AgentJob.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.core.config import settings
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import AgentRun
from task_portal_ai.services import llm, tools
from task_portal_ai.services.llm import ChatMessage, LLMResponse, ToolCall
from task_portal_ai.services.pricing import calculate_cost

logger = logging.getLogger(__name__)

MAX_GATHER_ROUNDS = 12  # model turns while gathering; the last one must answer in text
MAX_TOOL_CALLS = 20  # one turn can call several tools, so cap the calls too
MAX_COST_USD = Decimal("0.50")
TIMEOUT_SECONDS = 120
PLAN_MAX_TOKENS = 8192

READ_TOOL_SPECS = [t for t in tools.TOOLS if t["name"] in tools.READ_TOOLS]

# Shown to the user as the agent works
STEP_LABELS = {
    "get_workspace": "Checked the team, members and projects",
    "list_tasks": "Looked up tasks",
    "get_task": "Read a task",
    "search_tasks": "Searched past work",
    "get_workload": "Checked who is busy",
}

BUDGET_USED = "Tool budget used up. Stop calling tools and write your notes now."

# (event name, data) pairs; the route sends them as server-sent events
type Event = tuple[str, dict[str, Any]]


class RunNotFoundError(Exception):
    pass


class RunStateError(Exception):
    """The run is not in a state that allows this (e.g. approving twice)."""


class AgentFailedError(Exception):
    """Stops the run; the message is shown to the user."""


class RunCancelledError(Exception):
    pass


class NotAllowedError(Exception):
    """The user may not start this kind of run (e.g. not a lead); the message is shown."""


@dataclass
class AgentJob[P: BaseModel]:
    """What one kind of agent plugs into the loop."""

    token: str  # the user's portal token: read tools run as them
    gather_system: str
    gather_prompt: str
    plan_system: str
    plan_prompt: Callable[[str], str]  # gathered notes → prompt for the plan
    plan_type: type[P]
    check: Callable[[P], list[str]]  # problems for the fix pass; empty = fine
    finish: Callable[[P], dict[str, Any]]  # drops what is still invalid → plan the user sees
    read_tools: frozenset[str] = frozenset(tools.READ_TOOLS)  # what the model may use


def describe(call: ToolCall) -> str:
    label = STEP_LABELS.get(call.name, f"Used {call.name}")
    detail = call.input.get("query") or call.input.get("search")
    return f"{label}: {detail}" if detail else label


def _cost(usage: llm.Usage):
    return calculate_cost(
        settings.chat_model,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_write_tokens,
        usage.cache_read_tokens,
    )


def _usage_values(usage: llm.Usage) -> dict[str, Any]:
    return {
        "model": settings.chat_model,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": _cost(usage),
    }


def _check_cost(usage: llm.Usage) -> None:
    cost = _cost(usage)
    if cost is not None and cost > MAX_COST_USD:
        raise AgentFailedError(
            f"This run reached its cost limit (${MAX_COST_USD}). Try a narrower goal."
        )


async def _save(run_id: UUID, **values: Any) -> None:
    """Saves progress, but only while the run is still going: a cancel wins."""
    async with AsyncSessionLocal() as db:
        saved = await db.scalar(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status == "gathering")
            .values(**values)
            .returning(AgentRun.id)
        )
        await db.commit()
    if saved is None:
        raise RunCancelledError


async def _within[T](deadline: float, work: Awaitable[T]) -> T:
    async with asyncio.timeout_at(deadline):
        return await work


async def _until[T](deadline: float, items: AsyncIterator[T]) -> AsyncIterator[T]:
    """Yields from `items` until the deadline (then TimeoutError).

    The timeout wraps only the waiting, never our own yield, so it can't fire in the caller."""
    while True:
        try:
            item = await _within(deadline, anext(items))
        except StopAsyncIteration:
            return
        yield item


async def run(run_id: UUID, job: AgentJob[Any]) -> AsyncIterator[Event]:
    """Runs the agent and yields events for the client. Progress is saved as it goes."""
    usage = llm.Usage()
    steps: list[dict[str, Any]] = []
    deadline = asyncio.get_running_loop().time() + TIMEOUT_SECONDS
    finished = False

    async def step(kind: str, text: str) -> Event:
        steps.append({"at": datetime.now(UTC).isoformat(), "kind": kind, "text": text})
        await _save(run_id, steps=steps)
        return "step", {"kind": kind, "text": text}

    calls = 0

    async def run_tool(call: ToolCall) -> tuple[str, bool]:
        # Read tools only, as the user. Write tools are not even offered to the model.
        if calls > MAX_TOOL_CALLS:
            return BUDGET_USED, True
        if call.name not in job.read_tools:
            return f"Unknown tool {call.name}", True
        return await tools.run_read_tool(job.token, call.name, call.input)

    error: str | None = None  # None at the end = the client went away mid-run
    try:
        # 1. Gather: the model looks around with read tools and writes notes
        notes = ""
        stream = llm.stream_chat(
            [{"role": "user", "content": job.gather_prompt}],
            model=settings.chat_model,
            system=job.gather_system,
            tools=[t for t in READ_TOOL_SPECS if t["name"] in job.read_tools],
            run_tool=run_tool,
            max_rounds=MAX_GATHER_ROUNDS,
        )
        async with contextlib.aclosing(stream):  # closed at once if we stop early
            async for chunk in _until(deadline, stream):
                if isinstance(chunk, ToolCall):
                    calls += 1
                    if calls <= MAX_TOOL_CALLS:
                        yield await step("tool", describe(chunk))
                elif isinstance(chunk, LLMResponse):
                    notes = chunk.text
                    usage.input_tokens += chunk.input_tokens
                    usage.output_tokens += chunk.output_tokens
        _check_cost(usage)

        # 2. Plan: structured output, from the notes
        yield await step("note", "Drafting the plan")
        messages: list[ChatMessage] = [{"role": "user", "content": job.plan_prompt(notes)}]
        plan = await _within(deadline, _generate(job, messages, usage))
        _check_cost(usage)

        # 3. Check with plain code; one fix pass if something is wrong
        yield await step("note", "Checking the plan")
        problems = job.check(plan)
        if problems:
            yield await step("note", f"Fixing {len(problems)} problem(s)")
            messages += [
                {"role": "assistant", "content": plan.model_dump_json()},
                {
                    "role": "user",
                    "content": "These problems were found in the plan:\n"
                    + "\n".join(f"- {p}" for p in problems)
                    + "\n\nReturn the whole corrected plan.",
                },
            ]
            plan = await _within(deadline, _generate(job, messages, usage))
            _check_cost(usage)

        # Whatever is still wrong is dropped or cleared, never shown to the user
        result = job.finish(plan)
        await _save(
            run_id, steps=steps, plan=result, status="awaiting_approval", **_usage_values(usage)
        )
        finished = True
        yield "plan", {"plan": result}
        yield "done", {"status": "awaiting_approval"}
        return
    except RunCancelledError:
        finished = True
        yield "done", {"status": "cancelled"}
        return
    except AgentFailedError as exc:
        error = str(exc)
    except TimeoutError:
        error = f"Planning took longer than {TIMEOUT_SECONDS} seconds. Please try again."
    except llm.LLMError:
        logger.exception("Agent run %s: model failed", run_id)
        error = "The AI model failed. Please try again."
    except Exception:
        logger.exception("Agent run %s failed", run_id)
        error = "Something went wrong. Please try again."
    finally:
        if not finished:
            # Never leave a run "gathering" forever
            with contextlib.suppress(Exception):
                await _save(
                    run_id,
                    status="failed",
                    error=error or "Stopped before the plan was ready",
                    **_usage_values(usage),
                )

    yield "error", {"detail": error}
    yield "done", {"status": "failed"}


async def _generate(job: AgentJob[Any], messages: list[ChatMessage], usage: llm.Usage) -> Any:
    return await llm.generate_structured(
        messages,
        output_type=job.plan_type,
        model=settings.chat_model,
        system=job.plan_system,
        max_tokens=PLAN_MAX_TOKENS,
        usage=usage,
    )


async def get_run(db: AsyncSession, user_id: int, run_id: UUID, *, lock: bool = False) -> AgentRun:
    query = select(AgentRun).where(AgentRun.id == run_id, AgentRun.user_id == user_id)
    if lock:
        query = query.with_for_update()  # so a double click can't approve twice
    run_row = await db.scalar(query)
    if run_row is None:
        raise RunNotFoundError
    return run_row


async def cancel(db: AsyncSession, user_id: int, run_id: UUID) -> AgentRun:
    run_row = await get_run(db, user_id, run_id, lock=True)
    if run_row.status not in ("gathering", "awaiting_approval"):
        raise RunStateError
    run_row.status = "cancelled"
    await db.commit()
    return run_row
