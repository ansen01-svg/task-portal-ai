from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from task_portal_ai.models.agent_run import AgentKind, RunStatus

Priority = Literal["low", "medium", "high", "urgent"]

MAX_PLAN_TASKS = 25
MAX_PLAN_MOVES = 15


class AgentRunCreate(BaseModel):
    kind: AgentKind = "kickoff"
    team_id: int
    project_id: int | None = None  # kickoff only
    epic_id: int | None = None  # kickoff only: plan the tasks of this epic (needs project_id)
    # kickoff: the goal (required). rebalance: an optional note, e.g. "Nomita is on leave"
    goal: str = Field(default="", max_length=4000)
    end_date: date | None = None  # kickoff only
    today: date  # the user's local date, from the client

    @model_validator(mode="after")
    def _kickoff_needs_a_goal(self) -> Self:
        if self.kind == "kickoff" and not self.goal.strip():
            raise ValueError("goal is required")
        if self.epic_id is not None and self.project_id is None:
            raise ValueError("epic_id needs project_id")
        return self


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


# Rebalance: what the model returns. Reassignments only.
class PlannedMove(BaseModel):
    task_id: int
    task_code: str
    title: str
    from_user_id: int
    to_user_id: int
    reason: str = Field(description="One short line: why this task moves to this person")


class RebalancePlan(BaseModel):
    summary: str = Field(description="One or two sentences: the rebalance in plain words")
    moves: list[PlannedMove]


# What the lead approves (their edited copy). Never trusted; checked again.
class ApprovedMove(BaseModel):
    task_id: int
    from_user_id: int  # who had it when planned: skipped if that changed since
    to_user_id: int


class AgentApproveRequest(BaseModel):
    """Send `tasks` for a kickoff run, `moves` for a rebalance run."""

    tasks: list[ApprovedTask] = Field(default=[], max_length=MAX_PLAN_TASKS)
    moves: list[ApprovedMove] = Field(default=[], max_length=MAX_PLAN_MOVES)

    @model_validator(mode="after")
    def _one_list(self) -> Self:
        if bool(self.tasks) == bool(self.moves):
            raise ValueError("send either tasks or moves")
        return self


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
