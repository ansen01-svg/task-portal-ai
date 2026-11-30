"""MCP server: the assistant's tools for Claude Desktop, Claude Code and other MCP clients.

Endpoint: POST /mcp (Streamable HTTP, stateless, JSON responses).
Auth: `Authorization: Bearer tpai_...` or `X-API-Key: tpai_...` (claude.ai connectors),
a personal access token from POST /api/v1/mcp/tokens.
The portal cookie is NOT accepted here, so a web page can't call this as a logged-in user.

For each request we mint a 5-minute portal token for the token's owner, and the tools call
Node with it exactly like the chat does. So Node decides what the user can see and change
(only their own teams), and changes are logged as that user.

Writes run directly: the MCP client asks the user to approve each tool call, and only
`read_write` tokens can see or call the write tools.
"""

import json
import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from task_portal_ai.core.security import mint_access_token
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.services import mcp_tokens, portal, tools
from task_portal_ai.services.llm import ToolSpec

logger = logging.getLogger(__name__)

INSTRUCTIONS = (
    "Tools for the Workboard task portal, acting as the signed-in user. "
    "Call get_workspace first to find team, member, status and project ids. "
    "Task codes look like CRRMS-42. Use search_tasks for questions by meaning, "
    "list_tasks for exact filters."
)


ACCOUNT_CACHE_SECONDS = 60
# user_id -> (checked at, current role or None if the account is deactivated)
_account_cache: dict[int, tuple[float, int | None]] = {}


async def current_role(user_id: int, token_role: int) -> int | None:
    """The user's current role from Node, or None if the account is deactivated.

    Node only checks a JWT's signature, but tokens here live for weeks, so we ask
    GET /auth/account (which rejects deactivated users). Cached briefly per user.
    """
    now = time.monotonic()
    cached = _account_cache.get(user_id)
    if cached and now - cached[0] < ACCOUNT_CACHE_SECONDS:
        return cached[1]
    try:
        body = await portal.request(mint_access_token(user_id, token_role), "GET", "/auth/account")
        role: int | None = int(body["data"]["role"])
    except portal.PortalError as exc:
        if exc.status not in (401, 403, 404):
            raise  # Node down etc.: don't cache, let the caller report it
        role = None
    _account_cache[user_id] = (now, role)
    return role


@dataclass(frozen=True)
class McpUser:
    user_id: int
    role: int
    can_write: bool

    def portal_token(self) -> str:
        return mint_access_token(self.user_id, self.role)


# Set per request by McpEndpoint; the SDK runs the handlers in a copy of this context.
current_user: ContextVar[McpUser | None] = ContextVar("mcp_user", default=None)


def _mcp_tool(spec: ToolSpec) -> types.Tool:
    if spec["name"] in tools.READ_TOOLS:
        return types.Tool(
            name=spec["name"],
            description=spec["description"],
            input_schema=spec["input_schema"],
            annotations=types.ToolAnnotations(read_only_hint=True, open_world_hint=False),
        )
    # Write tools: drop the chat-only "summary" field and the "confirm in the UI" note
    schema = json.loads(json.dumps(spec["input_schema"]))
    schema["properties"].pop("summary", None)
    schema["required"] = [r for r in schema.get("required", []) if r != "summary"]
    description = spec["description"].replace(
        " Needs the user's confirmation in the UI before it runs.", ""
    )
    return types.Tool(
        name=spec["name"],
        description=description + " Changes the portal as the user.",
        input_schema=schema,
        annotations=types.ToolAnnotations(
            read_only_hint=False, destructive_hint=True, open_world_hint=False
        ),
    )


READ_ONLY = [_mcp_tool(s) for s in tools.TOOLS if s["name"] in tools.READ_TOOLS]
ALL_TOOLS = [_mcp_tool(s) for s in tools.TOOLS]


def _text(text: str, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=text)], is_error=is_error)


async def list_tools(_ctx: Any, _params: Any) -> types.ListToolsResult:
    user = current_user.get()
    return types.ListToolsResult(tools=ALL_TOOLS if user and user.can_write else READ_ONLY)


async def call_tool(_ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    user = current_user.get()
    if user is None:  # McpEndpoint always sets it; defensive
        return _text("Not authenticated", is_error=True)
    name, data = params.name, dict(params.arguments or {})

    if name in tools.READ_TOOLS:
        output, is_error = await tools.run_read_tool(user.portal_token(), name, data)
        logger.info("mcp tool=%s user=%s error=%s", name, user.user_id, is_error)
        return _text(output, is_error)

    if name in tools.WRITE_TOOLS:
        if not user.can_write:
            return _text(
                "This token is read-only. Create a read_write token to make changes.", True
            )
        data.pop("summary", None)
        try:
            result = await tools.execute_write(user.portal_token(), name, data)
        except portal.PortalError as exc:
            logger.info("mcp tool=%s user=%s error=%s", name, user.user_id, exc.status)
            return _text(f"Not done. Portal error {exc.status}: {exc.message}", True)
        except (KeyError, ValueError, TypeError) as exc:
            return _text(f"Invalid input: {exc}", True)
        logger.info("mcp tool=%s user=%s done", name, user.user_id)
        return _text("Done. " + tools.to_json(result) if result else "Done.")

    return _text(f"Unknown tool: {name}", True)


server = Server(
    "workboard",
    version="0.1.0",
    instructions=INSTRUCTIONS,
    on_list_tools=list_tools,
    on_call_tool=call_tool,
)

# Stateless: every POST stands alone, so no sticky sessions and restarts lose nothing
session_manager = StreamableHTTPSessionManager(server, stateless=True, json_response=True)


def _unauthorized(message: str) -> JSONResponse:
    return JSONResponse(
        {"detail": message}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
    )


class McpEndpoint:
    """ASGI app for /mcp: checks the personal access token, then hands over to the SDK."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        headers = dict(scope.get("headers") or [])
        auth = headers.get(b"authorization", b"").decode()
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        # claude.ai custom connectors can't set Authorization, so also accept X-API-Key
        token = token or headers.get(b"x-api-key", b"").decode().strip()

        row = None
        if token:
            async with AsyncSessionLocal() as db:
                row = await mcp_tokens.verify(db, token)
        if row is None:
            response = _unauthorized(
                "Missing or invalid token. Create one at POST /api/v1/mcp/tokens."
            )
            await response(scope, receive, send)
            return

        try:
            role = await current_role(row.user_id, row.role)
        except portal.PortalError:
            response = JSONResponse({"detail": "The task portal is not reachable"}, 503)
            await response(scope, receive, send)
            return
        if role is None:
            await _unauthorized("This account is no longer active.")(scope, receive, send)
            return

        user = McpUser(user_id=row.user_id, role=role, can_write=row.scope == "read_write")
        reset = current_user.set(user)
        try:
            await session_manager.handle_request(scope, receive, send)
        finally:
            current_user.reset(reset)
