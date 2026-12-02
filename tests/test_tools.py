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


async def test_workspace_and_tasks_include_labels(fake_portal: FakePortal) -> None:
    output, _ = await tools.run_read_tool(TOKEN, "get_workspace", {})
    team = json.loads(output)["teams"][0]
    # Inactive labels are left out
    assert [label["name"] for label in team["labels"]] == ["backend", "billing", "ui"]

    output, _ = await tools.run_read_tool(TOKEN, "list_tasks", {"label_id": 21})
    assert fake_portal.last("GET", "/tasks").url.params["label_id"] == "21"
    task = json.loads(output)["tasks"][0]
    assert task["labels"] == ["backend"]
    assert task["is_blocked"] is True


async def test_get_task_includes_links_and_watchers(fake_portal: FakePortal) -> None:
    output, _ = await tools.run_read_tool(TOKEN, "get_task", {"task": "7"})
    data = json.loads(output)
    assert data["watchers"] == ["Ansen"]
    assert data["links"] == [
        {
            "link": "is blocked by",
            "task_id": 9,
            "task_code": "CRRMS-40",
            "title": "Set up DB",
            "status": "in_progress",
        }
    ]


async def test_label_and_link_writes(fake_portal: FakePortal) -> None:
    await tools.execute_write(TOKEN, "set_labels", {"task_id": 7, "label_ids": [21, 22]})
    assert FakePortal.body(fake_portal.last("PUT", "/tasks/7/labels")) == {"label_ids": [21, 22]}

    await tools.execute_write(
        TOKEN, "link_tasks", {"task_id": 7, "link": "duplicates", "other_task": "CRRMS-40"}
    )
    body = FakePortal.body(fake_portal.last("POST", "/tasks/7/links"))
    assert body == {"task_ref": "CRRMS-40", "type": 3}


async def test_epic_tools(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(TOKEN, "list_epics", {"project_id": 3})
    assert not is_error
    epics = json.loads(output)["epics"]
    assert [(e["name"], e["status"]) for e in epics] == [
        ("Renewals revamp", "open"),
        ("Old work", "done"),
        ("Login", "open"),
    ]
    assert (epics[0]["done_tasks"], epics[0]["total_tasks"]) == (1, 4)

    output, _ = await tools.run_read_tool(TOKEN, "list_tasks", {"epic_id": 31})
    assert fake_portal.last("GET", "/tasks").url.params["epic_id"] == "31"
    assert "epic_name" in json.loads(output)["tasks"][0]

    await tools.execute_write(TOKEN, "set_epic", {"task_id": 7, "epic_id": 31})
    assert FakePortal.body(fake_portal.last("PUT", "/tasks/7/epic")) == {"epic_id": 31}
    await tools.execute_write(TOKEN, "set_epic", {"task_id": 7, "epic_id": None})
    assert FakePortal.body(fake_portal.last("PUT", "/tasks/7/epic")) == {"epic_id": None}

    body = tools._create_body({"title": "x", "project_id": 3, "epic_id": 31})
    assert body["epic_id"] == 31
