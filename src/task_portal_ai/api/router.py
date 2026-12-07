from fastapi import APIRouter, Depends

from task_portal_ai.api.dependencies import verify_origin
from task_portal_ai.api.routes import (
    actions,
    agent,
    auth,
    chat,
    conversations,
    index,
    mcp_tokens,
    quick_add,
    rules,
    suggest,
    tenders,
)

# verify_origin runs on every API request (CSRF check for cookie auth)
api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_origin)])
api_router.include_router(auth.router)
api_router.include_router(chat.router)
api_router.include_router(conversations.router)
api_router.include_router(actions.router)
api_router.include_router(index.router)
api_router.include_router(quick_add.router)
api_router.include_router(mcp_tokens.router)
api_router.include_router(agent.router)
api_router.include_router(suggest.router)
api_router.include_router(tenders.router)
api_router.include_router(rules.router)
