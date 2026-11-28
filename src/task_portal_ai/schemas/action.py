from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class PendingActionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tool: str
    summary: str
    input: dict[str, Any]
    status: str
    result: str | None
