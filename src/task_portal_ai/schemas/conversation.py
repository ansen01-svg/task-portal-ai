from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from task_portal_ai.schemas.action import PendingActionResponse


class ConversationTitle(BaseModel):
    title: str = Field(max_length=60, description="3-6 word title. No quotes, no trailing period.")


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str | None
    project_id: int | None
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: str
    content: str
    created_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[MessageResponse]
    # Proposed changes still waiting for Confirm / Cancel
    pending_actions: list[PendingActionResponse] = []
