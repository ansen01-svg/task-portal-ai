"""Project assistant: doc indexing and search, project-scoped chat, get_doc."""

import json
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from task_portal_ai.api.routes import chat as chat_route
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import DocChunk
from task_portal_ai.services import chat as chat_service
from task_portal_ai.services import embeddings, portal, tools
from task_portal_ai.services.llm import LLMResponse
from tests.fake_portal import FakePortal
from tests.test_chat import parse_sse
from tests.test_search import KEY, FakeVoyage

TOKEN = "user-token"


def full_doc(
    doc_id: int, project_id: int, title: str, content: str, team_id: int = 1
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "project_id": project_id,
        "team_id": team_id,
        "project_code": "CRRMS" if project_id == 3 else "OPS",
        "project_name": "CRRMS" if project_id == 3 else "Ops",
        "title": title,
        "content": content,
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


async def doc_ids() -> set[int]:
    async with AsyncSessionLocal() as db:
        return {c.doc_id for c in (await db.scalars(select(DocChunk))).all()}


async def test_index_doc_search_and_delete(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    fake_portal.full_docs = {
        5: full_doc(5, 3, "Fee rules", "Renewal fee is 500 rupees. Call 9876543210."),
        6: full_doc(6, 4, "Deploy notes", "Renewal fee deploy steps use docker"),
        7: full_doc(7, 9, "Other team", "Renewal fee secret", team_id=2),
    }
    for doc_id in (5, 6, 7):
        r = await client.post(f"/api/v1/index/doc/{doc_id}", headers=KEY)
        assert r.json() == {"result": "indexed"}
    assert all("9876543210" not in t for t in voyage.embedded)  # contacts never leave
    r = await client.post("/api/v1/index/doc/5", headers=KEY)
    assert r.json() == {"result": "unchanged"}

    # The user is only in team 1; project_id narrows to one project
    output, is_error = await tools.run_read_tool(TOKEN, "search_docs", {"query": "renewal fee"})
    assert not is_error
    assert {h["doc_id"] for h in json.loads(output)["results"]} == {5, 6}
    output, _ = await tools.run_read_tool(
        TOKEN, "search_docs", {"query": "renewal fee", "project_id": 3}
    )
    hits = json.loads(output)["results"]
    assert [(h["doc_id"], h["project_code"], h["title"]) for h in hits] == [
        (5, "CRRMS", "Fee rules")
    ]

    del fake_portal.full_docs[5]
    r = await client.post("/api/v1/index/doc/5", headers=KEY)
    assert r.json() == {"result": "deleted"}
    assert await doc_ids() == {6, 7}


async def test_index_all_includes_docs(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    fake_portal.full_docs = {5: full_doc(5, 3, "Fee rules", "Renewal fee is 500")}
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert r.json()["docs_indexed"] == 1
    del fake_portal.full_docs[5]
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert r.json()["docs_deleted"] == 1
    assert await doc_ids() == set()


async def test_get_doc_is_capped(fake_portal: FakePortal) -> None:
    output, is_error = await tools.run_read_tool(TOKEN, "get_doc", {"project_id": 3, "doc_id": 5})
    assert not is_error
    doc = json.loads(output)
    assert doc["title"] == "Fee rules"
    assert len(doc["content"]) == tools.DOC_CHARS_MAX and doc["truncated"] is True


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Fake model that calls search_docs asking for another project."""
    calls: list[dict[str, Any]] = []

    async def fake_stream_chat(history, *, model, system, tools, run_tool, **_kwargs):
        from task_portal_ai.services.llm import ToolCall

        call = ToolCall(id="t1", name="search_docs", input={"query": "fee", "project_id": 99})
        yield call
        await run_tool(call)
        calls.append({"system": system})
        yield LLMResponse(
            text="ok", model=model, input_tokens=1, output_tokens=1, stop_reason="end_turn"
        )

    async def fake_title(_message: str) -> str:
        return "T"

    monkeypatch.setattr(chat_route, "stream_chat", fake_stream_chat)
    monkeypatch.setattr(chat_service, "generate_title", fake_title)
    return calls


async def test_project_chat_is_scoped(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    seen: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searched: list[dict[str, Any]] = []

    async def fake_run(token: str, name: str, data: dict[str, Any]) -> tuple[str, bool]:
        searched.append(data)
        return "{}", False

    monkeypatch.setattr(tools, "run_read_tool", fake_run)

    r = await user_client.post("/api/v1/chat/stream", json={"message": "fee?", "project_id": 3})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert events[-1][0] == "done"
    assert "CRRMS" in seen[0]["system"] and "project_id 3" in seen[0]["system"]
    assert "Renewals system" in seen[0]["system"]
    assert searched == [{"query": "fee", "project_id": 3}]  # the model's 99 was overridden

    # Project chats stay out of the general list, and show in the project's own list
    assert (await user_client.get("/api/v1/conversations")).json() == []
    listed = (await user_client.get("/api/v1/conversations?project_id=3")).json()
    assert [c["project_id"] for c in listed] == [3]

    # Continuing keeps the project, even if the request says another one
    conversation_id = events[0][1]["conversation_id"]
    r = await user_client.post(
        "/api/v1/chat/stream",
        json={"message": "more", "conversation_id": conversation_id, "project_id": 4},
    )
    assert "project_id 3" in seen[1]["system"]


async def test_project_chat_unknown_project(
    user_client: AsyncClient, fake_portal: FakePortal, seen: list[dict[str, Any]]
) -> None:
    r = await user_client.post("/api/v1/chat/stream", json={"message": "hi", "project_id": 99})
    assert r.status_code == 404
