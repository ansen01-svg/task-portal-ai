"""AI suggestions on one task: labels (model) and likely duplicates (search)."""

import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.services import embeddings, llm, portal
from task_portal_ai.services.suggest import LabelPick
from tests.fake_portal import TASK, FakePortal
from tests.test_search import KEY, FakeVoyage, full_task


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def voyage(monkeypatch: pytest.MonkeyPatch) -> FakeVoyage:
    fake = FakeVoyage()
    monkeypatch.setattr(embeddings, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fake model: picks billing (22), the label already on the task (21) and a made-up id."""
    seen: list[str] = []

    async def fake_generate(messages, *, output_type, model, system, max_tokens):
        seen.append(messages[0]["content"])
        return LabelPick(label_ids=[22, 21, 999])

    monkeypatch.setattr(llm, "generate_structured", fake_generate)
    return seen


async def test_suggest_labels_keeps_only_offered_ids(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    r = await user_client.post("/api/v1/tasks/7/suggest-labels")
    assert r.status_code == 200
    assert r.json() == {"labels": [{"id": 22, "name": "billing", "color": "gold"}]}
    # Offers only active labels not on the task yet, and no contact details
    assert '"billing"' in prompts[0] and '"ui"' in prompts[0]
    assert '"old"' not in prompts[0] and '"id": 21' not in prompts[0]
    assert "9876543210" not in prompts[0]


async def test_suggest_labels_unknown_task(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    r = await user_client.post("/api/v1/tasks/404/suggest-labels")
    assert r.status_code == 404
    assert prompts == []


async def test_find_duplicates_skips_self_and_linked(
    client: AsyncClient,
    user_client: AsyncClient,
    fake_portal: FakePortal,
    voyage: FakeVoyage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Titles only, so the fake reranker's word overlap decides
    monkeypatch.setitem(TASK, "description", "")
    fake_portal.full_tasks = {
        task_id: full_task(task_id, team_id, code, title, description="")
        for task_id, team_id, code, title in [
            (7, 1, "CRRMS-42", "Fix renewal fee"),
            (8, 1, "CRRMS-43", "Renewal fee is wrong, fix it"),
            (9, 1, "CRRMS-40", "Fix renewal fee rounding"),  # already linked
            (10, 1, "CRRMS-45", "Login page layout"),
            (11, 2, "OPS-1", "Fix renewal fee"),  # another team
        ]
    }
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert r.json()["indexed"] == 5

    r = await user_client.get("/api/v1/tasks/7/duplicates")
    assert r.status_code == 200
    assert [t["task_code"] for t in r.json()["tasks"]] == ["CRRMS-43"]
