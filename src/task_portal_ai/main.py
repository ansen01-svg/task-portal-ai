from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from starlette.routing import Route

from task_portal_ai.api.dependencies import DbSession
from task_portal_ai.api.router import api_router
from task_portal_ai.core.config import settings
from task_portal_ai.core.logging import setup_logging
from task_portal_ai.db.database import engine
from task_portal_ai.mcp.server import McpEndpoint, session_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)
    async with session_manager.run():
        yield
    await engine.dispose()


app = FastAPI(title="Task Portal AI", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,  # the browser sends the portal cookie
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
# MCP clients (Claude Desktop / Code). Bearer personal access token, see mcp/server.py
app.router.routes.append(Route("/mcp", McpEndpoint(), methods=["GET", "POST", "DELETE"]))


@app.get("/health", tags=["health"])
async def health(db: DbSession) -> dict[str, str]:
    await db.execute(text("SELECT 1"))
    return {"status": "ok"}
