import json

import httpx
import pytest

from task_portal_ai.services import portal, tools
from task_portal_ai.services.llm import ChatMessage, to_provider
from task_portal_ai.services.redact import redact
from tests.fake_portal import FakePortal

TOKEN = "user-token"


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("call 9876543210 now", "call [phone] now"),
        ("+91 98765 43210", "[phone]"),
        ("mail a.b@example.co.in", "mail [email]"),
        (
            "CRRMS-42 due 2026-12-01, 3 tasks, id 1234567",
            "CRRMS-42 due 2026-12-01, 3 tasks, id 1234567",
        ),
    ],
)
def test_redact(text: str, expected: str) -> None:
    assert redact(text) == expected


async def test_get_workspace_drops_phone_numbers(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(TOKEN, "get_workspace", {})
    assert not is_error
    team = json.loads(output)["teams"][0]
    assert team["members"] == [{"user_id": 1, "name": "Ansen", "role": "lead"}]
    assert team["statuses"] == [{"id": 11, "name": "Done", "category": "done"}]
    assert team["projects"] == [{"id": 3, "code": "CRRMS", "name": "CRRMS"}]
    assert "9876543210" not in output
    # Calls Node as the user
    assert fake_portal.requests[0].headers["authorization"] == f"Bearer {TOKEN}"


async def test_list_tasks_maps_filters(fake_portal: FakePortal) -> None:
    output, _ = await tools.run_read_tool(
        TOKEN, "list_tasks", {"assignee": "me", "overdue": True, "status": "in_progress"}
    )
    request = fake_portal.last("GET", "/tasks/my")
    assert request.url.params["overdue"] == "true"
    assert request.url.params["category"] == "2"
    task = json.loads(output)["tasks"][0]
    assert task["task_code"] == "CRRMS-42"
    assert task["status"] == "in_progress"
    assert task["priority"] == "high"
    assert task["is_overdue"] is True


async def test_get_task_by_code_redacts_contacts(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(TOKEN, "get_task", {"task": "crrms-42"})
    assert not is_error
    data = json.loads(output)
    assert data["id"] == 7
    assert data["description"] == "Call Ravi on [phone] or mail [email]"
    assert data["comments"][0]["text"] == "Any update?"


async def test_portal_error_goes_back_to_model(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(TOKEN, "get_task", {"task": "NOPE-1"})
    assert is_error
    assert "No project with code NOPE" in output


def test_to_provider_converts_tool_exchange() -> None:
    history: list[ChatMessage] = [
        {"role": "user", "content": "My tasks?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{"id": "t1", "name": "list_tasks", "input": {"assignee": "me"}}],
        },
        {"role": "tool", "results": [{"tool_call_id": "t1", "content": "[]", "is_error": False}]},
        {"role": "assistant", "content": "None."},
    ]
    out = to_provider(history)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]
    assert out[1]["content"][1] == {  # type: ignore[index]
        "type": "tool_use",
        "id": "t1",
        "name": "list_tasks",
        "input": {"assignee": "me"},
    }
    assert out[2]["content"][0]["tool_use_id"] == "t1"  # type: ignore[index]


async def test_get_workload_counts_per_person(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(
        TOKEN, "get_workload", {"today": "2026-11-15", "team_id": 1}
    )
    assert not is_error
    request = fake_portal.last("GET", "/tasks")
    assert request.url.params["open"] == "true"
    assert request.url.params["team_id"] == "1"
    result = json.loads(output)
    assert result["open_tasks"] == 1
    # CRRMS-42: assigned to Ansen, overdue, due 2026-11-20 (within 7 days), high priority
    assert result["people"] == [
        {
            "assignee_id": 1,
            "name": "Ansen",
            "open": 1,
            "overdue": 1,
            "due_next_7_days": 1,
            "high_or_urgent": 1,
        }
    ]
