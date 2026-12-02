"""RAG: indexing tasks from Node and search_tasks limited to the user's teams."""

import json
import re
import zlib
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import TaskChunk
from task_portal_ai.services import embeddings, portal, tools
from tests.fake_portal import TASK, FakePortal

KEY = {"X-Internal-Key": "test-internal-key"}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def fake_vector(text: str) -> list[float]:
    """Bag of words: texts sharing words are close."""
    vector = [0.0] * embeddings.EMBEDDING_DIM
    vector[0] = 0.1  # never all zeros
    for word in words(text):
        vector[zlib.crc32(word.encode()) % (embeddings.EMBEDDING_DIM - 1) + 1] += 1.0
    return vector


class FakeVoyage:
    def __init__(self) -> None:
        self.embedded: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            self.embedded += payload["input"]
            data = [
                {"index": i, "embedding": fake_vector(t)} for i, t in enumerate(payload["input"])
            ]
            return httpx.Response(200, json={"data": data})
        query = words(payload["query"])
        scores = [len(query & words(d)) / (len(query) or 1) for d in payload["documents"]]
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[: payload["top_k"]]
        return httpx.Response(
            200, json={"data": [{"index": i, "relevance_score": scores[i]} for i in order]}
        )


def full_task(task_id: int, team_id: int, code: str, title: str, **extra: Any) -> dict[str, Any]:
    return {
        **TASK,
        "id": task_id,
        "team_id": team_id,
        "task_code": code,
        "title": title,
        "comments": [],
        "attachments": [],
        **extra,
    }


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


async def chunks_of(task_id: int) -> list[TaskChunk]:
    async with AsyncSessionLocal() as db:
        return list((await db.scalars(select(TaskChunk).where(TaskChunk.task_id == task_id))).all())


async def test_index_needs_internal_key(client: AsyncClient) -> None:
    r = await client.post("/api/v1/index/task/7")
    assert r.status_code == 401
    r = await client.post("/api/v1/index/task/7", headers={"X-Internal-Key": "wrong"})
    assert r.status_code == 401


async def test_index_task_strips_contacts_and_skips_unchanged(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    fake_portal.full_tasks[7] = full_task(
        7,
        1,
        "CRRMS-42",
        "Fix renewal fee",
        comments=[{"user_name": "Lead", "comment": "Use the 2025 rate", "created_at": "2026"}],
        attachments=[{"file_name": "fees.pdf"}],
    )

    r = await client.post("/api/v1/index/task/7", headers=KEY)
    assert r.json() == {"result": "indexed"}
    chunks = await chunks_of(7)
    assert [c.task_code for c in chunks] == ["CRRMS-42"]
    content = chunks[0].content
    assert content.startswith("CRRMS-42: Fix renewal fee")
    assert "Use the 2025 rate" in content and "fees.pdf" in content
    # Contact details never reach Voyage or the index
    assert "9876543210" not in content and "ravi@example.com" not in content
    assert all("9876543210" not in t for t in voyage.embedded)
    # Node was called with the internal key, not a user token
    request = fake_portal.requests[-1]
    assert "authorization" not in request.headers

    r = await client.post("/api/v1/index/task/7", headers=KEY)
    assert r.json() == {"result": "unchanged"}
    assert len(voyage.embedded) == 1


async def test_deleted_task_is_removed(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    fake_portal.full_tasks[7] = full_task(7, 1, "CRRMS-42", "Fix renewal fee")
    await client.post("/api/v1/index/task/7", headers=KEY)

    del fake_portal.full_tasks[7]
    r = await client.post("/api/v1/index/task/7", headers=KEY)
    assert r.json() == {"result": "deleted"}
    assert await chunks_of(7) == []


async def test_index_all(client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage) -> None:
    fake_portal.full_tasks[7] = full_task(7, 1, "CRRMS-42", "Fix renewal fee")
    fake_portal.full_tasks[9] = full_task(9, 1, "CRRMS-44", "Login page")
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert r.json() == {
        "indexed": 2,
        "unchanged": 0,
        "deleted": 0,
        "failed": 0,
        "docs_indexed": 0,
        "docs_unchanged": 0,
        "docs_deleted": 0,
        "files_indexed": 0,
        "files_unchanged": 0,
        "files_skipped": 0,
        "files_deleted": 0,
        "files_failed": 0,
    }

    del fake_portal.full_tasks[9]  # deleted in the portal
    r = await client.post("/api/v1/index/all", headers=KEY)
    result = r.json()
    assert (result["indexed"], result["unchanged"], result["deleted"]) == (0, 1, 1)
    assert await chunks_of(9) == []


async def test_search_only_returns_the_users_teams(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    fake_portal.full_tasks[7] = full_task(7, 1, "CRRMS-42", "Fix renewal fee calculation")
    fake_portal.full_tasks[8] = full_task(8, 1, "CRRMS-43", "Login page layout")
    # Team 2: the user (fake /teams = team 1 only) must never see it
    fake_portal.full_tasks[9] = full_task(9, 2, "HR-1", "Renewal fee policy")
    await client.post("/api/v1/index/all", headers=KEY)

    output, is_error = await tools.run_read_tool(
        "user-token", "search_tasks", {"query": "renewal fee"}
    )
    assert not is_error
    results = json.loads(output)["results"]
    assert results[0]["task_code"] == "CRRMS-42"
    assert "HR-1" not in output
    assert fake_portal.last("GET", "/teams").headers["authorization"] == "Bearer user-token"


async def test_search_reports_voyage_down(
    fake_portal: FakePortal, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embeddings, "transport", httpx.MockTransport(lambda r: httpx.Response(401)))
    output, is_error = await tools.run_read_tool("user-token", "search_tasks", {"query": "x"})
    assert is_error
    assert "not available" in output
