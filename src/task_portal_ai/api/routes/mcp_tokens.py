from uuid import UUID

from fastapi import APIRouter, HTTPException, Response, status

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.schemas.mcp_token import McpTokenCreate, McpTokenCreated, McpTokenResponse
from task_portal_ai.services import mcp_tokens

router = APIRouter(prefix="/mcp/tokens", tags=["mcp"])


@router.post("", response_model=McpTokenCreated, status_code=status.HTTP_201_CREATED)
async def create_token(body: McpTokenCreate, user: CurrentUser, db: DbSession):
    """Creates a personal access token for Claude Desktop / Claude Code. Shown once."""
    try:
        row, token = await mcp_tokens.create(
            db, user.id, user.role, body.name, body.scope, body.expires_in_days
        )
    except mcp_tokens.TooManyTokensError:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"You already have {mcp_tokens.MAX_ACTIVE_TOKENS} tokens. Revoke one first.",
        ) from None
    return McpTokenCreated(**McpTokenResponse.model_validate(row).model_dump(), token=token)


@router.get("", response_model=list[McpTokenResponse])
async def list_tokens(user: CurrentUser, db: DbSession):
    return await mcp_tokens.list_active(db, user.id)


@router.delete("/{token_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_token(token_id: UUID, user: CurrentUser, db: DbSession) -> Response:
    if not await mcp_tokens.revoke(db, user.id, token_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Token not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
