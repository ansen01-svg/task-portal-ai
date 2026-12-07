from typing import Any, Literal

from pydantic import BaseModel, Field


class RuleParseRequest(BaseModel):
    team_id: int
    text: str = Field(min_length=3, max_length=1000)


class RuleParseResult(BaseModel):
    """A rule as the portal stores it, or why the words could not become one."""

    name: str
    definition: dict[str, Any] | None
    problem: str | None


class RuleDraft(BaseModel):
    """What the model fills in. Flat on purpose (structured output rejects complex schemas):
    0, false, [] and "" mean "not used"."""

    name: str
    problem: str  # why the words cannot be a rule; "" when they can
    overdue_days_min: int
    due_within_days: int
    unassigned: bool
    assignee_id: int
    assignee_open_min: int
    status_ids: list[int]
    priority_min: int
    label_id: int
    action_type: Literal[
        "assign_user",
        "assign_least_loaded",
        "postpone_deadline",
        "change_status",
        "notify",
        "none",
    ]
    action_user_id: int
    action_days: int
    action_status_id: int
    action_message: str
