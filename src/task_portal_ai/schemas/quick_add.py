from datetime import date
from typing import Literal

from pydantic import BaseModel

# The request is a multipart form (notes + files), see api/routes/quick_add.py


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
