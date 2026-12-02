"""Kickoff agent: the model only reads and proposes; plain code checks and creates."""

import asyncio
from datetime import date
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import update

from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.main import app
from task_portal_ai.models import AgentRun
from task_portal_ai.schemas.agent import ApprovedTask, KickoffPlan, PlannedTask
from task_portal_ai.services import agent, llm, portal
from task_portal_ai.services.llm import LLMResponse, ToolCall
from tests.conftest import ORIGIN, MakeClient, MakeToken
from tests.fake_portal import FakePortal
from tests.test_chat import parse_sse

URL = "/api/v1/agent/runs"
TODAY = "2026-11-30"  # a Monday
START = {
    "team_id": 1,
    "project_id": 3,
    "goal": "Launch the renewals portal",
    "end_date": "2026-12-20",
    "today": TODAY,
}
READ_ONLY = {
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


def task(title: str, assignee_id: int | None = None, **fields: Any) -> PlannedTask:
    values: dict[str, Any] = {
        "title": title,
        "description": None,
        "assignee_id": assignee_id,
        "due_date": date(2026, 12, 3),
        "priority": "medium",
        "type_id": None,
        "reason": "Needed for launch",
    }
    return PlannedTask(**{**values, **fields})


class ScriptedModel:
    """Fake LLM: runs the scripted tool calls, then returns the scripted plans in order."""

    def __init__(self) -> None:
        self.calls = [
            ToolCall("c1", "get_workspace", {}),
            ToolCall("c2", "get_workload", {"today": TODAY, "team_id": 1}),
        ]
        self.plans: list[Any] = []  # KickoffPlan or RebalancePlan
        self.plan_requests: list[list[Any]] = []  # messages sent for each plan
        self.tool_outputs: list[str] = []
        self.gather_kwargs: dict[str, Any] = {}
        self.input_tokens = 1000
        self.before_tool: Any = None  # optional async hook, run before each tool

    async def stream_chat(self, messages, *, model, system, tools, run_tool, max_rounds):
        self.gather_kwargs = {"tools": [t["name"] for t in tools], "max_rounds": max_rounds}
        for call in self.calls:
            if self.before_tool:
                await self.before_tool()
            yield call
            output, _ = await run_tool(call)
            self.tool_outputs.append(output)
        yield LLMResponse("- Ravi has room this week", model, self.input_tokens, 50, "end_turn")

    async def generate_structured(self, messages, *, output_type, model, system, max_tokens, usage):
        self.plan_requests.append(messages)
        usage.input_tokens += 500
        usage.output_tokens += 200
        return self.plans.pop(0)


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    fake.members.append({"user_id": 2, "name": "Ravi", "role": 2, "phone": "9123456780"})
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    fake = ScriptedModel()
    monkeypatch.setattr(llm, "stream_chat", fake.stream_chat)
    monkeypatch.setattr(llm, "generate_structured", fake.generate_structured)
    return fake


@pytest.fixture
async def member_client(make_token: MakeToken):
    """User 2: a plain member (portal role 2, team role member)."""
    async with AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers={"Origin": ORIGIN}
    ) as c:
        c.cookies.set("access_token", make_token(user_id=2, role=2))
        yield c


async def start(c: AsyncClient, **changes: Any) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    r = await c.post(URL, json={**START, **changes})
    assert r.status_code == 200, r.text
    events = parse_sse(r.text)
    assert events[0][0] == "run"
    return events[0][1]["id"], events


def plan_of(events: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    return next(data["plan"] for name, data in events if name == "plan")


def posts(fake: FakePortal) -> list[dict[str, Any]]:
    return [FakePortal.body(r) for r in fake.requests if r.method == "POST"]


async def test_plan_then_approve_creates_tasks(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [
        KickoffPlan(
            summary="Set up, then launch.",
            tasks=[
                task("Set up the repo", 2, type_id=5),
                task("Write launch checklist", 1, priority="high"),
            ],
        )
    ]
    run_id, events = await start(user_client)

    assert [name for name, _ in events] == ["run", "step", "step", "step", "step", "plan", "done"]
    steps = [data["text"] for name, data in events if name == "step"]
    assert steps == [
        "Checked the team, members and projects",
        "Checked who is busy",
        "Drafting the plan",
        "Checking the plan",
    ]
    plan = plan_of(events)
    assert [t["title"] for t in plan["tasks"]] == ["Set up the repo", "Write launch checklist"]
    assert plan["problems"] == []
    assert events[-1][1] == {"status": "awaiting_approval"}
    # Gathering offers read tools only, with the agent's round budget
    assert set(model.gather_kwargs["tools"]) == READ_ONLY
    assert model.gather_kwargs["max_rounds"] == agent.MAX_GATHER_ROUNDS
    # The plan prompt has the team's facts and the gathered notes, not phone numbers
    prompt = model.plan_requests[0][0]["content"]
    assert '"name": "Ravi"' in prompt and "Ravi has room" in prompt
    assert "9123456780" not in prompt
    # Nothing was written yet
    assert posts(fake_portal) == []

    r = await user_client.get(f"{URL}/{run_id}")
    saved = r.json()
    assert saved["status"] == "awaiting_approval"
    assert len(saved["steps"]) == 4
    assert saved["plan"] == plan
    assert float(saved["cost_usd"]) > 0

    r = await user_client.post(f"{URL}/{run_id}/approve", json={"tasks": plan["tasks"]})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done"
    assert body["results"] == [
        {"index": 0, "status": "created", "task_code": "CRRMS-43"},
        {"index": 1, "status": "created", "task_code": "CRRMS-44"},
    ]
    assert posts(fake_portal) == [
        {
            "project_id": 3,
            "title": "Set up the repo",
            "priority": 2,
            "assignee_id": 2,
            "due_date": "2026-12-03",
            "type_id": 5,
        },
        {
            "project_id": 3,
            "title": "Write launch checklist",
            "priority": 3,
            "assignee_id": 1,
            "due_date": "2026-12-03",
        },
    ]

    # Double click: runs only once
    r = await user_client.post(f"{URL}/{run_id}/approve", json={"tasks": plan["tasks"]})
    assert r.status_code == 409
    assert len(posts(fake_portal)) == 2


async def test_fix_pass_repairs_an_invalid_assignee(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [
        KickoffPlan(summary="s", tasks=[task("Set up the repo", 999)]),
        KickoffPlan(summary="s", tasks=[task("Set up the repo", 2)]),
    ]
    _, events = await start(user_client)

    assert "Fixing 1 problem(s)" in [data["text"] for name, data in events if name == "step"]
    fix_request = model.plan_requests[1][-1]["content"]
    assert "Task 1 ('Set up the repo') is assigned to someone not in the team" in fix_request
    plan = plan_of(events)
    assert plan["tasks"][0]["assignee_id"] == 2
    assert plan["problems"] == []


async def test_still_invalid_after_fix_is_dropped_or_cleared(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    bad = KickoffPlan(
        summary="s",
        tasks=[
            task("Fix renewal fee"),  # already open in the project
            task("Book venue", 999, type_id=42, due_date=date(2026, 12, 31)),
        ],
    )
    model.plans = [bad, bad]
    _, events = await start(user_client)

    plan = plan_of(events)
    assert plan["tasks"] == [
        {
            "title": "Book venue",
            "description": None,
            "assignee_id": None,
            "due_date": None,  # after the end date
            "priority": "medium",
            "type_id": None,
            "reason": "Needed for launch",
        }
    ]
    assert plan["problems"] == [
        "Fix renewal fee repeats a task that is already open, so I removed it.",
        "Book venue is assigned to someone not in the team, so I left it unassigned.",
        "Book venue has a task type this team doesn't have, so I cleared the type.",
        "Book venue is due after the end date, so I cleared the due date.",
    ]
    assert "999" not in str(plan) and "42" not in str(plan)


async def test_no_more_than_four_new_tasks_per_person_per_week(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    busy = KickoffPlan(summary="s", tasks=[task(f"Step {n}", 2) for n in range(5)])
    model.plans = [busy, busy]
    _, events = await start(user_client)

    plan = plan_of(events)
    assert [t["assignee_id"] for t in plan["tasks"]] == [2, 2, 2, 2, None]
    assert plan["problems"] == [
        "Step 4 gives Ravi more than 4 new tasks due in the same week, so I left it unassigned."
    ]


async def test_member_can_only_assign_themselves(
    member_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    others = KickoffPlan(summary="s", tasks=[task("Write docs", 1), task("Test it", 2)])
    model.plans = [others, others]
    run_id, events = await start(member_client)

    plan = plan_of(events)
    assert [t["assignee_id"] for t in plan["tasks"]] == [None, 2]
    assert "only leads can" in plan["problems"][0]

    # The client's copy is checked again: assigning to someone else is skipped
    tasks = [{"title": "Write docs", "assignee_id": 1}, {"title": "Test it", "assignee_id": 2}]
    r = await member_client.post(f"{URL}/{run_id}/approve", json={"tasks": tasks})
    results = r.json()["results"]
    assert results[0]["status"] == "skipped"
    assert "only leads can" in results[0]["error"]
    assert results[1] == {"index": 1, "status": "created", "task_code": "CRRMS-43"}
    assert [p["title"] for p in posts(fake_portal)] == ["Test it"]


async def test_tool_budget_stops_gathering(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.calls = [ToolCall(f"c{n}", "list_tasks", {"open": True}) for n in range(30)]
    model.plans = [KickoffPlan(summary="s", tasks=[])]
    _, events = await start(user_client)

    tool_steps = [d for name, d in events if name == "step" and d["kind"] == "tool"]
    assert len(tool_steps) == agent.MAX_TOOL_CALLS
    assert model.tool_outputs[agent.MAX_TOOL_CALLS :] == [agent.BUDGET_USED] * 10
    # 1 lookup for the checks + one per allowed tool call
    task_lookups = [r for r in fake_portal.requests if r.url.path == "/tasks"]
    assert len(task_lookups) == 1 + agent.MAX_TOOL_CALLS


async def test_cost_cap_fails_the_run(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.input_tokens = 1_000_000  # $2 at Sonnet prices
    run_id, events = await start(user_client)

    assert events[-2] == (
        "error",
        {"detail": "This run reached its cost limit ($0.50). Try a narrower goal."},
    )
    assert events[-1] == ("done", {"status": "failed"})
    assert model.plan_requests == []
    saved = (await user_client.get(f"{URL}/{run_id}")).json()
    assert saved["status"] == "failed"
    assert "cost limit" in saved["error"]


async def test_timeout_fails_the_run(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    model: ScriptedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent, "TIMEOUT_SECONDS", 0.05)
    model.before_tool = lambda: asyncio.sleep(1)
    run_id, events = await start(user_client)

    assert events[-1] == ("done", {"status": "failed"})
    saved = (await user_client.get(f"{URL}/{run_id}")).json()
    assert saved["status"] == "failed"
    assert "took longer" in saved["error"]


async def test_cancel_while_gathering_stops_the_run(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    async def cancel_all() -> None:
        async with AsyncSessionLocal() as db:
            await db.execute(update(AgentRun).values(status="cancelled"))
            await db.commit()

    model.before_tool = cancel_all
    run_id, events = await start(user_client)

    assert [name for name, _ in events] == ["run", "done"]
    assert events[-1][1] == {"status": "cancelled"}
    assert model.plan_requests == []
    assert (await user_client.get(f"{URL}/{run_id}")).json()["status"] == "cancelled"


async def test_cancel_a_plan(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [KickoffPlan(summary="s", tasks=[task("Set up the repo")])]
    run_id, _ = await start(user_client)

    r = await user_client.post(f"{URL}/{run_id}/cancel")
    assert r.json()["status"] == "cancelled"
    approve = {"tasks": [{"title": "Set up the repo"}]}
    assert (await user_client.post(f"{URL}/{run_id}/approve", json=approve)).status_code == 409
    assert (await user_client.post(f"{URL}/{run_id}/cancel")).status_code == 409
    assert posts(fake_portal) == []


async def test_partial_failure_is_recorded_per_task(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [KickoffPlan(summary="s", tasks=[task("Set up the repo"), task("Broken")])]
    run_id, events = await start(user_client)
    fake_portal.fail_titles = {"Broken"}

    tasks = plan_of(events)["tasks"]
    r = await user_client.post(f"{URL}/{run_id}/approve", json={"tasks": tasks})
    body = r.json()
    assert body["status"] == "done"
    assert body["results"] == [
        {"index": 0, "status": "created", "task_code": "CRRMS-43"},
        {"index": 1, "status": "failed", "error": "Could not create"},
    ]


async def test_other_user_cannot_see_or_approve(
    user_client: AsyncClient,
    make_client: MakeClient,
    fake_portal: FakePortal,
    model: ScriptedModel,
) -> None:
    model.plans = [KickoffPlan(summary="s", tasks=[task("Set up the repo")])]
    run_id, _ = await start(user_client)

    other = make_client(2)
    approve = {"tasks": [{"title": "Set up the repo"}]}
    assert (await other.get(f"{URL}/{run_id}")).status_code == 404
    assert (await other.post(f"{URL}/{run_id}/approve", json=approve)).status_code == 404
    assert (await other.post(f"{URL}/{run_id}/cancel")).status_code == 404
    assert posts(fake_portal) == []


async def test_unknown_team_or_project_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    assert (await user_client.post(URL, json={**START, "team_id": 9})).status_code == 404
    assert (await user_client.post(URL, json={**START, "project_id": 99})).status_code == 404
    assert model.gather_kwargs == {}


async def test_needs_login(client: AsyncClient) -> None:
    assert (await client.post(URL, json=START)).status_code == 401


async def test_kickoff_context_checks_the_epic(fake_portal: FakePortal) -> None:
    from task_portal_ai.core.security import PortalUser
    from task_portal_ai.services import kickoff

    user = PortalUser(id=1, role=2, token="user-token")
    ctx = await kickoff.load_context(user, 1, 3, date(2026, 12, 2), None, 31)
    assert ctx.epic is not None and ctx.epic["name"] == "Renewals revamp"
    data = kickoff._create_input(ApprovedTask(title="Send reminders"), ctx)
    assert data["epic_id"] == 31 and data["project_id"] == 3

    with pytest.raises(kickoff.NotFoundError):
        await kickoff.load_context(user, 1, 3, date(2026, 12, 2), None, 999)
