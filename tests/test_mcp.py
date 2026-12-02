"""MCP server: personal access tokens, per-user auth, read/write scopes."""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import httpx
import httpx2
import jwt
import pytest
from httpx import AsyncClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from task_portal_ai.main import app
from task_portal_ai.mcp import server as mcp_server
from task_portal_ai.services import portal
from tests.conftest import MakeClient
from tests.fake_portal import FakePortal

MCP_URL = "http://test/mcp"
Connect = Callable[..., AbstractAsyncContextManager[ClientSession]]


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture(autouse=True)
def clear_account_cache() -> None:
    mcp_server._account_cache.clear()


@pytest.fixture
def connect(monkeypatch: pytest.MonkeyPatch, fake_portal: FakePortal) -> Connect:
    """An MCP client session against the app, authenticated with the given token."""

    @asynccontextmanager
    async def _connect(token: str, header: str = "authorization") -> AsyncIterator[ClientSession]:
        # ASGITransport doesn't run the app lifespan, and a manager can only run once,
        # so each connection gets its own (started in this task)
        manager = StreamableHTTPSessionManager(
            mcp_server.server, stateless=True, json_response=True
        )
        monkeypatch.setattr(mcp_server, "session_manager", manager)
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app),
            headers={header: f"Bearer {token}" if header == "authorization" else token},
        )
        async with (
            manager.run(),
            http,
            streamable_http_client(MCP_URL, http_client=http) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session

    return _connect


async def create_token(client: AsyncClient, scope: str = "read", **extra: Any) -> dict[str, Any]:
    r = await client.post("/api/v1/mcp/tokens", json={"name": "Laptop", "scope": scope, **extra})
    assert r.status_code == 201, r.text
    return r.json()


# ---------- Token management ----------


async def test_token_is_shown_once_and_listed_without_secret(user_client: AsyncClient) -> None:
    created = await create_token(user_client)
    assert created["token"].startswith("tpai_")
    assert created["prefix"] == created["token"][:10]

    listed = (await user_client.get("/api/v1/mcp/tokens")).json()
    assert [t["id"] for t in listed] == [created["id"]]
    assert "token" not in listed[0]


async def test_tokens_are_per_user(make_client: MakeClient) -> None:
    alice, bob = make_client(1), make_client(2)
    created = await create_token(alice)
    assert (await bob.get("/api/v1/mcp/tokens")).json() == []
    assert (await bob.delete(f"/api/v1/mcp/tokens/{created['id']}")).status_code == 404


async def test_creating_needs_portal_login(client: AsyncClient, user_client: AsyncClient) -> None:
    assert (await client.post("/api/v1/mcp/tokens", json={"name": "x"})).status_code == 401
    # A personal access token can't be used to create more tokens
    token = (await create_token(user_client))["token"]
    r = await client.post(
        "/api/v1/mcp/tokens", json={"name": "x"}, headers={"Authorization": f"Bearer {token}"}
    )
    assert r.status_code == 401


# ---------- /mcp auth ----------


@pytest.mark.parametrize("header", [None, "Bearer nope", "Bearer tpai_not-a-real-token"])
async def test_mcp_rejects_missing_or_bad_token(client: AsyncClient, header: str | None) -> None:
    headers = {"Authorization": header} if header else {}
    r = await client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers=headers
    )
    assert r.status_code == 401


async def test_mcp_ignores_the_portal_cookie(client: AsyncClient, make_token) -> None:
    client.cookies.set("access_token", make_token(user_id=1))
    r = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert r.status_code == 401


async def test_revoked_token_stops_working(user_client: AsyncClient, connect: Connect) -> None:
    created = await create_token(user_client)
    async with connect(created["token"]) as session:
        await session.list_tools()

    r = await user_client.delete(f"/api/v1/mcp/tokens/{created['id']}")
    assert r.status_code == 204
    r = await user_client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Authorization": f"Bearer {created['token']}"},
    )
    assert r.status_code == 401


# ---------- Tools ----------


async def test_read_token_lists_only_read_tools(user_client: AsyncClient, connect: Connect) -> None:
    token = (await create_token(user_client, "read"))["token"]
    async with connect(token) as session:
        names = {t.name for t in (await session.list_tools()).tools}
    assert names == {
        "get_workspace",
        "list_tasks",
        "get_task",
        "search_tasks",
        "get_workload",
        "search_docs",
        "get_doc",
        "search_files",
        "list_epics",
        "list_project_files",
        "read_project_file",
    }


async def test_write_tools_have_no_summary_field(
    user_client: AsyncClient, connect: Connect
) -> None:
    token = (await create_token(user_client, "read_write"))["token"]
    async with connect(token) as session:
        listed = {t.name: t for t in (await session.list_tools()).tools}
    create = listed["create_task"]
    assert "summary" not in create.input_schema["properties"]
    assert create.input_schema["required"] == ["title"]
    assert create.annotations and create.annotations.destructive_hint
    assert listed["get_task"].annotations and listed["get_task"].annotations.read_only_hint


async def test_read_tool_calls_node_as_the_token_owner(
    make_client: MakeClient, connect: Connect, fake_portal: FakePortal
) -> None:
    token = (await create_token(make_client(42)))["token"]
    async with connect(token) as session:
        result = await session.call_tool("get_task", {"task": "CRRMS-42"})

    assert not result.is_error
    task = json.loads(result.content[0].text)  # type: ignore[union-attr]
    assert task["task_code"] == "CRRMS-42"
    assert "9876543210" not in result.content[0].text  # type: ignore[union-attr]

    # Node got a fresh portal token for user 42, not the personal access token
    bearer = fake_portal.requests[-1].headers["authorization"][7:]
    payload = jwt.decode(bearer, options={"verify_signature": False})
    assert payload["id"] == 42
    assert payload["exp"] - payload["iat"] <= 300


async def test_read_token_cannot_write(
    user_client: AsyncClient, connect: Connect, fake_portal: FakePortal
) -> None:
    token = (await create_token(user_client, "read"))["token"]
    async with connect(token) as session:
        result = await session.call_tool("create_task", {"project_id": 3, "title": "x"})
    assert result.is_error
    assert not any(r.method == "POST" for r in fake_portal.requests)


async def test_read_write_token_writes(
    user_client: AsyncClient, connect: Connect, fake_portal: FakePortal
) -> None:
    token = (await create_token(user_client, "read_write"))["token"]
    async with connect(token) as session:
        result = await session.call_tool("create_task", {"project_id": 3, "title": "Write tests"})
    assert not result.is_error
    assert "CRRMS-43" in result.content[0].text  # type: ignore[union-attr]
    post = next(r for r in fake_portal.requests if r.method == "POST")
    assert json.loads(post.content) == {"project_id": 3, "title": "Write tests"}


async def test_portal_errors_come_back_as_tool_errors(
    user_client: AsyncClient, connect: Connect, fake_portal: FakePortal
) -> None:
    fake_portal.fail_with = (403, "Only leads can change deadlines")
    token = (await create_token(user_client, "read_write"))["token"]
    async with connect(token) as session:
        result = await session.call_tool("change_deadline", {"task_id": 7, "due_date": None})
    assert result.is_error
    assert "Only leads" in result.content[0].text  # type: ignore[union-attr]


async def test_deactivated_user_is_rejected(
    make_client: MakeClient, fake_portal: FakePortal
) -> None:
    token = (await create_token(make_client(9)))["token"]
    fake_portal.deactivated.add(9)
    r = await make_client(9).post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r.status_code == 401
    assert "no longer active" in r.text


async def test_uses_the_current_role_from_node(
    make_client: MakeClient, connect: Connect, fake_portal: FakePortal
) -> None:
    token = (await create_token(make_client(42)))["token"]  # created as role 1
    fake_portal.roles[42] = 2  # since demoted
    async with connect(token) as session:
        await session.call_tool("get_task", {"task": "7"})
    bearer = fake_portal.requests[-1].headers["authorization"][7:]
    assert jwt.decode(bearer, options={"verify_signature": False})["role"] == 2


async def test_token_also_works_in_x_api_key(user_client: AsyncClient, connect: Connect) -> None:
    # claude.ai custom connectors can't set Authorization
    token = (await create_token(user_client))["token"]
    async with connect(token, "x-api-key") as session:
        assert (await session.list_tools()).tools
