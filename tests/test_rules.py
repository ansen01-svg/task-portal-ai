"""Words to an automation rule: the model drafts, code keeps only the team's own ids."""

import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.rules import RuleDraft
from task_portal_ai.services import llm, portal
from task_portal_ai.services.rules import build_definition

STATUSES = {1, 2, 3}
MEMBERS = {10, 11}
LABELS = {5}


def draft(**changes) -> RuleDraft:
    base = {
        "name": "Rule",
        "problem": "",
        "overdue_days_min": 0,
        "due_within_days": 0,
        "unassigned": False,
        "assignee_id": 0,
        "assignee_open_min": 0,
        "status_ids": [],
        "priority_min": 0,
        "label_id": 0,
        "action_type": "none",
        "action_user_id": 0,
        "action_days": 0,
        "action_status_id": 0,
        "action_message": "",
    }
    return RuleDraft(**{**base, **changes})


def test_overload_rule_maps_cleanly() -> None:
    definition, problem = build_definition(
        draft(assignee_open_min=8, overdue_days_min=3, action_type="assign_least_loaded"),
        STATUSES,
        MEMBERS,
        LABELS,
    )
    assert problem is None
    assert definition == {
        "conditions": {"overdue_days_min": 3, "assignee_open_min": 8},
        "action": {"type": "assign_least_loaded"},
    }


def test_unused_values_are_dropped() -> None:
    definition, _ = build_definition(
        draft(unassigned=True, action_type="assign_user", action_user_id=11, action_days=4),
        STATUSES,
        MEMBERS,
        LABELS,
    )
    assert definition == {
        "conditions": {"unassigned": True},
        "action": {"type": "assign_user", "user_id": 11},
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"overdue_days_min": 2, "action_type": "assign_user", "action_user_id": 99},
        {"overdue_days_min": 2, "assignee_id": 99, "action_type": "notify", "action_message": "x"},
        {"status_ids": [1, 9], "action_type": "notify", "action_message": "x"},
        {"label_id": 9, "action_type": "notify", "action_message": "x"},
        {"overdue_days_min": 2, "action_type": "change_status", "action_status_id": 9},
        {"overdue_days_min": 2, "action_type": "postpone_deadline", "action_days": 0},
        {"overdue_days_min": 2, "action_type": "postpone_deadline", "action_days": 31},
        {"overdue_days_min": 2, "action_type": "notify", "action_message": "  "},
        # No condition would hit every open task
        {"action_type": "assign_least_loaded"},
        # The model says it cannot
        {"problem": "Prices are not something a rule can set.", "action_type": "none"},
    ],
)
def test_ids_outside_the_team_and_gaps_are_problems(changes: dict) -> None:
    definition, problem = build_definition(draft(**changes), STATUSES, MEMBERS, LABELS)
    assert definition is None
    assert problem


def test_notify_message_is_cut_to_200_characters() -> None:
    definition, _ = build_definition(
        draft(overdue_days_min=1, action_type="notify", action_message="a" * 500),
        STATUSES,
        MEMBERS,
        LABELS,
    )
    assert definition is not None
    assert len(definition["action"]["message"]) == 200


def portal_handler(admin: bool):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/admin/rules"):
            if not admin:
                return httpx.Response(403, json={"message": "Admin access required"})
            return httpx.Response(200, json={"data": []})
        if path.endswith("/task-statuses"):
            return httpx.Response(
                200, json={"data": [{"id": 1, "name": "To Do", "category": 1, "is_active": 1}]}
            )
        if path.endswith("/members"):
            return httpx.Response(
                200, json={"data": [{"user_id": 10, "name": "Anil", "phone": "9876543210"}]}
            )
        if path.endswith("/labels"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404, json={"message": "Not found"})

    return handler


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def fake_generate(messages, *, output_type, **_kwargs):
        seen.append(messages[0]["content"])
        return draft(
            name="Move overdue work",
            overdue_days_min=3,
            action_type="assign_user",
            action_user_id=10,
        )

    monkeypatch.setattr(llm, "generate_structured", fake_generate)
    return seen


async def test_parse_returns_rule_without_saving(
    user_client: AsyncClient, monkeypatch: pytest.MonkeyPatch, prompts: list[str]
) -> None:
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(portal_handler(True)))
    r = await user_client.post(
        "/api/v1/rules/parse",
        json={"team_id": 1, "text": "Give tasks overdue by 3 days to Anil"},
    )
    assert r.status_code == 200
    assert r.json() == {
        "name": "Move overdue work",
        "definition": {
            "conditions": {"overdue_days_min": 3},
            "action": {"type": "assign_user", "user_id": 10},
        },
        "problem": None,
    }
    # The model sees names and ids, never phone numbers
    assert "Anil" in prompts[0] and "9876543210" not in prompts[0]


async def test_parse_is_for_admins_only(
    user_client: AsyncClient, monkeypatch: pytest.MonkeyPatch, prompts: list[str]
) -> None:
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(portal_handler(False)))
    r = await user_client.post(
        "/api/v1/rules/parse", json={"team_id": 1, "text": "Give overdue tasks to Anil"}
    )
    assert r.status_code == 403
    assert prompts == []
