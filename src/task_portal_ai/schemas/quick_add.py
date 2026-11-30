from datetime import date
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator


class QuickAddRequest(BaseModel):
    team_id: int
    text: str = Field(min_length=1, max_length=10_000)
    timezone: str = "Asia/Kolkata"

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError, ValueError:
            raise ValueError("Invalid timezone") from None
        return v


# What the model returns (structured output). Every field is required but may be null,
# so the model has to decide each one instead of skipping it.
class ExtractedTask(BaseModel):
    title: str
    description: str | None
    assignee_id: int | None
    project_id: int | None
    due_date: date | None
    priority: Literal["low", "medium", "high", "urgent"] | None


class ExtractedTasks(BaseModel):
    tasks: list[ExtractedTask]


# What the client gets: a draft the user reviews before anything is created
class TaskDraft(BaseModel):
    title: str
    description: str | None
    assignee_id: int | None
    project_id: int | None
    due_date: date | None
    priority: int  # 1 low … 4 urgent, like the portal


class QuickAddResponse(BaseModel):
    tasks: list[TaskDraft]
