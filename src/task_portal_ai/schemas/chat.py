from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    conversation_id: UUID | None = None
    message: str = Field(min_length=1, max_length=16_000)
    timezone: str = "Asia/Kolkata"
    # Starts a project assistant chat (ignored when continuing a conversation)
    project_id: int | None = None

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except ZoneInfoNotFoundError, ValueError:
            raise ValueError("Invalid timezone") from None
        return v
