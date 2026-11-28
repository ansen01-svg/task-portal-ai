from fastapi import APIRouter

from task_portal_ai.api.dependencies import CurrentUser
from task_portal_ai.schemas.auth import MeResponse

router = APIRouter(tags=["auth"])


@router.get("/me", response_model=MeResponse)
async def me(user: CurrentUser) -> MeResponse:
    """Who the portal cookie belongs to. Login/logout stay in the Node API."""
    return MeResponse(id=user.id, role=user.role)
