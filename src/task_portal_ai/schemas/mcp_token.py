from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from task_portal_ai.models.mcp_token import TokenScope


class McpTokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100, examples=["Claude Desktop on my laptop"])
    scope: TokenScope = "read"
    expires_in_days: int = Field(default=90, ge=1, le=365)


class McpTokenResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    scope: TokenScope
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    expires_at: datetime


class McpTokenCreated(McpTokenResponse):
    token: str = Field(description="Shown only once. Store it in your MCP client config.")
