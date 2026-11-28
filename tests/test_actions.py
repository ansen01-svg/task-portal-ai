"""Write tools must never run without the user's Confirm click."""

from typing import Any

import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.api.routes import chat as chat_route
from task_portal_ai.services import chat as chat_service
from task_portal_ai.services import portal
from task_portal_ai.services.llm import LLMResponse, ToolCall
from tests.conftest import MakeClient
from tests.fake_portal import FakePortal
from tests.test_chat import URL, parse_sse

CREATE = ToolCall(
    id="t1",
    name="create_task",
    input={"project_id": 3, "title": "Write tests", "priority": "high", "summary": "Create task"},
)


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[Any]]:
    """Fake model: calls `create_task` on the first message, then just answers."""
    histories: list[list[Any]] = []

    async def fake_stream_chat(history, *, model, system, tools, run_tool):
        histories.append(list(history))
        if len(histories) > 1:
            yield LLMResponse("Ok.", model, 1, 1, "end_turn")
            return
        yield CREATE
        output, is_error = await run_tool(CREATE)
        yield "Please confirm."
        yield LLMResponse(
            text="Please confirm.",
            model=model,
            input_tokens=10,
            output_tokens=5,
            stop_reason="end_turn",
            tool_messages=[
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": CREATE.id, "name": CREATE.name, "input": CREATE.input}],
                },
                {
                    "role": "tool",
                    "results": [{"tool_call_id": "t1", "content": output, "is_error": is_error}],
                },
                {"role": "assistant", "content": "Please confirm."},
            ],
        )

    async def fake_title(_message: str) -> None:
        return None

    monkeypatch.setattr(chat_route, "stream_chat", fake_stream_chat)
    monkeypatch.setattr(chat_service, "generate_title", fake_title)
    return histories


async def propose(c: AsyncClient) -> tuple[str, dict[str, Any]]:
    r = await c.post(URL, json={"message": "Add a task to write tests"})
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["start", "tool", "confirm", "delta", "done"]
    return events[0][1]["conversation_id"], events[2][1]


async def test_write_waits_for_confirmation(
    user_client: AsyncClient, fake_portal: FakePortal, model_calls: list[list[Any]]
) -> None:
    conversation_id, action = await propose(user_client)

    assert action["tool"] == "create_task"
    assert action["summary"] == "Create task"
    assert "summary" not in action["input"]
    # Nothing was written to the portal yet
    assert [r.method for r in fake_portal.requests] == []

    r = await user_client.get(f"/api/v1/conversations/{conversation_id}")
    assert [a["id"] for a in r.json()["pending_actions"]] == [action["id"]]

    r = await user_client.post(f"/api/v1/actions/{action['id']}/confirm")
    assert r.status_code == 200
    assert r.json()["status"] == "done"

    request = fake_portal.last("POST", "/tasks")
    assert FakePortal.body(request) == {"project_id": 3, "title": "Write tests", "priority": 3}

    r = await user_client.get(f"/api/v1/conversations/{conversation_id}")
    detail = r.json()
    assert detail["messages"][-1]["content"] == "✅ Done: Create task (CRRMS-43)"
    assert detail["pending_actions"] == []

    # Double click: runs only once
    r = await user_client.post(f"/api/v1/actions/{action['id']}/confirm")
    assert r.status_code == 409
    assert len([r for r in fake_portal.requests if r.method == "POST"]) == 1


async def test_cancel(
    user_client: AsyncClient, fake_portal: FakePortal, model_calls: list[list[Any]]
) -> None:
    conversation_id, action = await propose(user_client)
    r = await user_client.post(f"/api/v1/actions/{action['id']}/cancel")
    assert r.json()["status"] == "cancelled"
    assert fake_portal.requests == []

    # The next turn tells the model what happened
    await user_client.post(URL, json={"message": "ok", "conversation_id": conversation_id})
    contents = [m.get("content") for m in model_calls[-1]]
    assert "Cancelled: Create task" in contents


async def test_portal_refusal_is_reported(
    user_client: AsyncClient, fake_portal: FakePortal, model_calls: list[list[Any]]
) -> None:
    _, action = await propose(user_client)
    fake_portal.fail_with = (403, "Only a team lead can assign to others")

    r = await user_client.post(f"/api/v1/actions/{action['id']}/confirm")
    body = r.json()
    assert body["status"] == "failed"
    assert body["result"] == "❌ Not done: Create task. Only a team lead can assign to others"


async def test_other_user_cannot_confirm(
    user_client: AsyncClient,
    make_client: MakeClient,
    fake_portal: FakePortal,
    model_calls: list[list[Any]],
) -> None:
    _, action = await propose(user_client)
    other = make_client(2)
    assert (await other.post(f"/api/v1/actions/{action['id']}/confirm")).status_code == 404
    assert (await other.post(f"/api/v1/actions/{action['id']}/cancel")).status_code == 404
    assert fake_portal.requests == []


async def test_tool_exchange_replayed(
    user_client: AsyncClient, fake_portal: FakePortal, model_calls: list[list[Any]]
) -> None:
    conversation_id, _ = await propose(user_client)
    await user_client.post(URL, json={"message": "thanks", "conversation_id": conversation_id})
    roles = [m["role"] for m in model_calls[-1]]
    assert roles == ["user", "assistant", "tool", "assistant", "user"]
