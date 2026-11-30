from datetime import date
from typing import Any

import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.quick_add import ExtractedTask, ExtractedTasks
from task_portal_ai.services import llm, portal
from task_portal_ai.services import quick_add as quick_add_service
from tests.fake_portal import FakePortal

URL = "/api/v1/quick-add"


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake model: returns one good task and one with ids that don't exist."""
    seen: list[str] = []

    async def fake_generate(messages, *, output_type, model, system, max_tokens):
        seen.append(messages[0]["content"])
        return ExtractedTasks(
            tasks=[
                ExtractedTask(
                    title="  Send renewal invoice  ",
                    description="Vendor asked twice",
                    assignee_id=1,
                    project_id=3,
                    due_date=date(2026, 12, 4),
                    priority="high",
                ),
                ExtractedTask(
                    title="Book venue",
                    description=None,
                    assignee_id=999,  # not a member
                    project_id=999,  # not a project of this team
                    due_date=None,
                    priority=None,
                ),
                ExtractedTask(
                    title="   ",
                    description=None,
                    assignee_id=None,
                    project_id=None,
                    due_date=None,
                    priority=None,
                ),
            ]
        )

    monkeypatch.setattr(quick_add_service.llm, "generate_structured", fake_generate)
    return seen


async def test_quick_add_returns_checked_drafts(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"team_id": 1, "text": "Ansen: invoice by Fri"})
    assert response.status_code == 200
    assert response.json()["tasks"] == [
        {
            "title": "Send renewal invoice",
            "description": "Vendor asked twice",
            "assignee_id": 1,
            "project_id": 3,
            "due_date": "2026-12-04",
            "priority": 3,
        },
        {
            "title": "Book venue",
            "description": None,
            "assignee_id": None,
            "project_id": None,
            "due_date": None,
            "priority": 2,
        },
    ]
    # The model sees the team's members and projects, not phone numbers
    assert '"name": "Ansen"' in prompts[0]
    assert "CRRMS" in prompts[0]
    assert "9876543210" not in prompts[0]
    # Nothing is written to the portal
    assert all(r.method == "GET" for r in fake_portal.requests)


async def test_quick_add_other_team_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"team_id": 2, "text": "anything"})
    assert response.status_code == 404
    assert prompts == []  # the model is never called


async def test_quick_add_model_error_is_502(
    user_client: AsyncClient, fake_portal: FakePortal, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing(*_args: Any, **_kwargs: Any) -> None:
        raise llm.LLMError("boom")

    monkeypatch.setattr(quick_add_service.llm, "generate_structured", failing)
    response = await user_client.post(URL, json={"team_id": 1, "text": "anything"})
    assert response.status_code == 502


async def test_quick_add_needs_login(client: AsyncClient) -> None:
    response = await client.post(URL, json={"team_id": 1, "text": "anything"})
    assert response.status_code == 401
