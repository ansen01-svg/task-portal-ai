"""Rebalance agent: the model proposes reassignments; plain code checks and moves the tasks."""

from typing import Any

import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.main import app
from task_portal_ai.schemas.agent import PlannedMove, RebalancePlan
from task_portal_ai.services import llm, portal, rebalance
from tests.conftest import ORIGIN, MakeClient, MakeToken
from tests.fake_portal import TASK, FakePortal, _user_id
from tests.test_agent import TODAY, ScriptedModel
from tests.test_chat import parse_sse

URL = "/api/v1/agent/runs"
START = {"kind": "rebalance", "team_id": 1, "goal": "Nomita is on leave next week", "today": TODAY}
ANSEN, RAVI, NOMITA = 1, 2, 3


def open_task(task_id: int, title: str, assignee_id: int | None) -> dict[str, Any]:
    return {
        **TASK,
        "id": task_id,
        "task_code": f"CRRMS-{task_id}",
        "title": title,
        "assignee_id": assignee_id,
        "is_overdue": 0,
    }


def move(task_id: int, from_user_id: int, to_user_id: int, **fields: Any) -> PlannedMove:
    values: dict[str, Any] = {
        "task_id": task_id,
        "task_code": f"CRRMS-{task_id}",
        "title": f"Task {task_id}",
        "from_user_id": from_user_id,
        "to_user_id": to_user_id,
        "reason": "Has room",
    }
    return PlannedMove(**{**values, **fields})


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    """Ansen (lead) has 1 open task, Nomita 3, Ravi none."""
    fake = FakePortal()
    fake.members += [
        {"user_id": RAVI, "name": "Ravi", "role": 2, "phone": "9123456780"},
        {"user_id": NOMITA, "name": "Nomita", "role": 2, "phone": "9000000003"},
    ]
    fake.tasks += [
        open_task(21, "Task 21", NOMITA),
        open_task(22, "Task 22", NOMITA),
        open_task(23, "Task 23", NOMITA),
    ]
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
    fake = ScriptedModel()
    monkeypatch.setattr(llm, "stream_chat", fake.stream_chat)
    monkeypatch.setattr(llm, "generate_structured", fake.generate_structured)
    return fake


@pytest.fixture
async def make_role_client(make_token: MakeToken):
    """A client for a portal user with a given portal role (2 = normal user)."""
    clients: list[AsyncClient] = []

    def _make(user_id: int, role: int) -> AsyncClient:
        c = AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Origin": ORIGIN},
        )
        c.cookies.set("access_token", make_token(user_id=user_id, role=role))
        clients.append(c)
        return c

    yield _make
    for c in clients:
        await c.aclose()


async def start(c: AsyncClient, **changes: Any) -> tuple[str, list[tuple[str, dict[str, Any]]]]:
    r = await c.post(URL, json={**START, **changes})
    assert r.status_code == 200, r.text
    events = parse_sse(r.text)
    return events[0][1]["id"], events


def plan_of(events: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    return next(data["plan"] for name, data in events if name == "plan")


def assigns(fake: FakePortal) -> list[tuple[str, Any]]:
    return [(r.url.path, FakePortal.body(r)) for r in fake.requests if r.method == "PATCH"]


def approved(plan: dict[str, Any]) -> list[dict[str, Any]]:
    keys = ("task_id", "from_user_id", "to_user_id")
    return [{k: m[k] for k in keys} for m in plan["moves"]]


async def test_plan_then_approve_moves_tasks(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [
        RebalancePlan(
            summary="Move Nomita's work while she is away.",
            moves=[move(21, NOMITA, RAVI, title="Wrong title"), move(22, NOMITA, ANSEN)],
        )
    ]
    run_id, events = await start(user_client)

    assert [name for name, _ in events] == ["run", "step", "step", "step", "step", "plan", "done"]
    # Read tools only, and no search for this job
    assert set(model.gather_kwargs["tools"]) == rebalance.READ_TOOLS
    prompt = model.plan_requests[0][0]["content"]
    assert "Nomita is on leave next week" in prompt and '"open": 3' in prompt
    assert "9000000003" not in prompt

    plan = plan_of(events)
    assert plan["problems"] == []
    assert plan["moves"][0] == {
        "task_id": 21,
        "task_code": "CRRMS-21",
        "title": "Task 21",  # from Node, not the model
        "from_user_id": NOMITA,
        "to_user_id": RAVI,
        "reason": "Has room",
    }
    assert assigns(fake_portal) == []  # nothing changed yet

    r = await user_client.post(f"{URL}/{run_id}/approve", json={"moves": approved(plan)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["kind"] == "rebalance" and body["project_id"] is None
    assert body["status"] == "done"
    assert body["results"] == [
        {"index": 0, "status": "moved", "task_code": "CRRMS-21"},
        {"index": 1, "status": "moved", "task_code": "CRRMS-22"},
    ]
    assert assigns(fake_portal) == [
        ("/tasks/21/assign", {"assignee_id": RAVI}),
        ("/tasks/22/assign", {"assignee_id": ANSEN}),
    ]
    # Moved as the approving user
    assert _user_id(fake_portal.last("PATCH", "/tasks/21/assign")) == ANSEN


async def test_double_approve_is_409(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [RebalancePlan(summary="s", moves=[move(21, NOMITA, RAVI)])]
    run_id, events = await start(user_client)
    moves = approved(plan_of(events))

    assert (await user_client.post(f"{URL}/{run_id}/approve", json={"moves": moves})).is_success
    r = await user_client.post(f"{URL}/{run_id}/approve", json={"moves": moves})
    assert r.status_code == 409
    assert len(assigns(fake_portal)) == 1


async def test_members_cannot_rebalance(
    make_role_client: Any, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    member = make_role_client(RAVI, 2)
    r = await member.post(URL, json=START)
    assert r.status_code == 403
    assert r.json()["detail"] == "Only team leads can rebalance the team's work"
    assert model.gather_kwargs == {}  # the model never ran

    # A team lead who is not a portal admin can
    fake_portal.members[2]["role"] = 1  # Nomita leads the team
    model.plans = [RebalancePlan(summary="Balanced already.", moves=[])]
    _, events = await start(make_role_client(NOMITA, 2))
    assert plan_of(events)["moves"] == []


async def test_bad_moves_are_fixed_or_removed(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    model: ScriptedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rebalance, "MIN_LOAD_CAP", 3)  # busiest now (Nomita) has 3
    bad = RebalancePlan(
        summary="s",
        moves=[
            move(99, NOMITA, RAVI),  # no such open task
            move(7, NOMITA, RAVI),  # task 7 is Ansen's
            move(21, NOMITA, NOMITA),  # to the same person
            move(21, NOMITA, 42),  # not in the team
            move(22, NOMITA, ANSEN),
            move(22, NOMITA, RAVI),  # moved twice
            move(23, NOMITA, ANSEN),
            move(7, ANSEN, NOMITA),  # fine: Ansen 3 → 2, Nomita 1 → 2 after the moves above
        ],
    )
    model.plans = [bad, bad]
    _, events = await start(user_client)

    fix_request = model.plan_requests[1][-1]["content"]
    assert "Move 1 ('CRRMS-99 Task 99') is not an open task in this team." in fix_request
    assert "Fixing 5 problem(s)" in [d["text"] for n, d in events if n == "step"]

    plan = plan_of(events)
    assert [(m["task_id"], m["to_user_id"]) for m in plan["moves"]] == [
        (22, ANSEN),
        (23, ANSEN),
        (7, NOMITA),
    ]
    assert plan["problems"] == [
        "CRRMS-99 Task 99 is not an open task in this team, so I removed it.",
        "CRRMS-7 Task 7 is not assigned to Nomita now, so I removed it.",
        "CRRMS-21 Task 21 would go to the person who already has it, so I removed it.",
        "CRRMS-21 Task 21 would go to someone who is not an active member of the team, "
        "so I removed it.",
        "CRRMS-22 Task 22 is moved twice, so I removed it.",
    ]


async def test_overloading_someone_is_removed(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    model: ScriptedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rebalance, "MIN_LOAD_CAP", 2)  # cap = 3 (Nomita's load)
    fake_portal.tasks.append(open_task(24, "Task 24", RAVI))  # Ravi has 1
    heavy = RebalancePlan(
        summary="s", moves=[move(21, NOMITA, RAVI), move(22, NOMITA, RAVI), move(23, NOMITA, RAVI)]
    )
    model.plans = [heavy, heavy]
    _, events = await start(user_client)

    plan = plan_of(events)
    assert [m["task_id"] for m in plan["moves"]] == [21, 22]
    assert plan["problems"] == [
        "CRRMS-23 Task 23 would give Ravi more than 3 open tasks, so I removed it."
    ]


async def test_approve_skips_a_task_reassigned_meanwhile(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [
        RebalancePlan(summary="s", moves=[move(21, NOMITA, RAVI), move(22, NOMITA, RAVI)])
    ]
    run_id, events = await start(user_client)
    fake_portal.tasks[1]["assignee_id"] = ANSEN  # someone moved task 21 by hand

    r = await user_client.post(f"{URL}/{run_id}/approve", json={"moves": approved(plan_of(events))})
    assert r.json()["results"] == [
        {
            "index": 0,
            "status": "skipped",
            "task_code": "CRRMS-21",
            "error": "This task is not assigned to Nomita now",
        },
        {"index": 1, "status": "moved", "task_code": "CRRMS-22"},
    ]
    assert assigns(fake_portal) == [("/tasks/22/assign", {"assignee_id": RAVI})]


async def test_failed_move_is_recorded(
    user_client: AsyncClient, fake_portal: FakePortal, model: ScriptedModel
) -> None:
    model.plans = [RebalancePlan(summary="s", moves=[move(21, NOMITA, RAVI)])]
    run_id, events = await start(user_client)
    fake_portal.fail_with = (403, "Only leads can assign tasks")

    r = await user_client.post(f"{URL}/{run_id}/approve", json={"moves": approved(plan_of(events))})
    assert r.json()["results"] == [
        {
            "index": 0,
            "status": "failed",
            "task_code": "CRRMS-21",
            "error": "Only leads can assign tasks",
        }
    ]


async def test_approve_body_must_match_the_run(
    user_client: AsyncClient,
    make_client: MakeClient,
    fake_portal: FakePortal,
    model: ScriptedModel,
) -> None:
    model.plans = [RebalancePlan(summary="s", moves=[move(21, NOMITA, RAVI)])]
    run_id, _ = await start(user_client)
    moves = [{"task_id": 21, "from_user_id": NOMITA, "to_user_id": RAVI}]

    # Tasks for a rebalance run, neither list, or both: refused
    tasks = {"tasks": [{"title": "Set up the repo"}]}
    assert (await user_client.post(f"{URL}/{run_id}/approve", json=tasks)).status_code == 409
    assert (await user_client.post(f"{URL}/{run_id}/approve", json={})).status_code == 422
    both = {**tasks, "moves": moves}
    assert (await user_client.post(f"{URL}/{run_id}/approve", json=both)).status_code == 422
    # Someone else's run
    other = make_client(RAVI)
    r = await other.post(f"{URL}/{run_id}/approve", json={"moves": moves})
    assert r.status_code == 404
    assert assigns(fake_portal) == []


async def test_kickoff_still_needs_a_goal(user_client: AsyncClient) -> None:
    body = {"kind": "kickoff", "team_id": 1, "goal": "  ", "today": TODAY}
    assert (await user_client.post(URL, json=body)).status_code == 422
