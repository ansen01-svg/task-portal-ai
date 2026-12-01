from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from task_portal_ai.models.agent_run import AgentKind, RunStatus

Priority = Literal["low", "medium", "high", "urgent"]

MAX_PLAN_TASKS = 25


class AgentRunCreate(BaseModel):
    kind: AgentKind = "kickoff"
    team_id: int
    project_id: int | None = None
    goal: str = Field(min_length=1, max_length=4000)
    end_date: date | None = None
    today: date  # the user's local date, from the client


# What the model returns (structured output). Every field is required but may be null,
# so the model has to decide each one instead of skipping it.
class PlannedTask(BaseModel):
    title: str
    description: str | None
    assignee_id: int | None
    due_date: date | None
    priority: Priority
    type_id: int | None
    reason: str = Field(description="One short line: why this task, person and date")


class KickoffPlan(BaseModel):
    summary: str = Field(description="One or two sentences: the plan in plain words")
    tasks: list[PlannedTask]


# What the user approves: their edited copy of the plan. Never trusted; checked again.
class ApprovedTask(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=10_000)
    assignee_id: int | None = None
    due_date: date | None = None
    priority: Priority = "medium"
    type_id: int | None = None


class AgentApproveRequest(BaseModel):
    tasks: list[ApprovedTask] = Field(min_length=1, max_length=MAX_PLAN_TASKS)


class AgentRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    kind: str
    team_id: int
    project_id: int | None
    goal: str
    end_date: date | None
    status: RunStatus
    steps: list[dict[str, Any]]
    plan: dict[str, Any] | None
    results: list[dict[str, Any]] | None
    error: str | None
    cost_usd: Decimal | None
    created_at: datetime
