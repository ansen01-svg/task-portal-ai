import io
from datetime import date
from typing import Any

import docx
import httpx
import pypdf
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.quick_add import ExtractedTask, ExtractedTasks
from task_portal_ai.services import llm, portal
from task_portal_ai.services import quick_add as quick_add_service
from tests.fake_portal import FakePortal

URL = "/api/v1/quick-add"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20


def make_pdf(pages: int) -> bytes:
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_docx(text: str) -> bytes:
    document = docx.Document()
    document.add_paragraph(text)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


class FakeModel:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.attachments: list[list[llm.Attachment]] = []


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """Fake model: returns one good task, one with ids that don't exist, one blank."""
    fake = FakeModel()

    async def fake_generate(messages, *, output_type, model, system, max_tokens, attachments):
        fake.prompts.append(messages[0]["content"])
        fake.attachments.append(attachments or [])
        empty: dict[str, Any] = {
            "description": None,
            "assignee_id": None,
            "project_id": None,
            "due_date": None,
            "priority": None,
        }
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
                    **{**empty, "title": "Book venue", "assignee_id": 999, "project_id": 999}
                ),
                ExtractedTask(**{**empty, "title": "   "}),
            ]
        )

    monkeypatch.setattr(quick_add_service.llm, "generate_structured", fake_generate)
    return fake


async def test_quick_add_returns_checked_drafts(
    user_client: AsyncClient, fake_portal: FakePortal, model: FakeModel
) -> None:
    response = await user_client.post(URL, data={"team_id": "1", "text": "Ansen: invoice by Fri"})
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
            "assignee_id": None,  # 999 is not a member
            "project_id": None,  # 999 is not a project of this team
            "due_date": None,
            "priority": 2,
        },
    ]
    # The model sees the team's members and projects, not phone numbers
    assert '"name": "Ansen"' in model.prompts[0]
    assert "CRRMS" in model.prompts[0]
    assert "9876543210" not in model.prompts[0]
    # Nothing is written to the portal
    assert all(r.method == "GET" for r in fake_portal.requests)


async def test_pdf_and_image_go_to_the_model(
    user_client: AsyncClient, fake_portal: FakePortal, model: FakeModel
) -> None:
    files = [
        ("files", ("minutes.pdf", make_pdf(2), "application/pdf")),
        ("files", ("board.png", PNG, "image/png")),
    ]
    response = await user_client.post(URL, data={"team_id": "1"}, files=files)
    assert response.status_code == 200
    assert [a.media_type for a in model.attachments[0]] == ["application/pdf", "image/png"]


async def test_docx_text_goes_into_the_notes(
    user_client: AsyncClient, fake_portal: FakePortal, model: FakeModel
) -> None:
    files = [("files", ("plan.docx", make_docx("Ravi to call the vendor"), "application/x"))]
    response = await user_client.post(URL, data={"team_id": "1"}, files=files)
    assert response.status_code == 200
    assert '<file name="plan.docx">' in model.prompts[0]
    assert "Ravi to call the vendor" in model.prompts[0]
    assert model.attachments[0] == []


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([("files", ("big.pdf", make_pdf(21), "application/pdf"))], "more than 20 pages"),
        ([("files", ("notes.txt", b"hello", "image/png"))], "only PDF"),  # type by content
        ([("files", ("fake.pdf", b"%PDF-broken", "application/pdf"))], "could not be read"),
        ([("files", (f"{i}.png", PNG, "image/png")) for i in range(4)], "Up to 3 files"),
    ],
)
async def test_bad_files_are_rejected(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    model: FakeModel,
    files: list[Any],
    message: str,
) -> None:
    response = await user_client.post(URL, data={"team_id": "1"}, files=files)
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert model.prompts == []


async def test_needs_notes_or_a_file(
    user_client: AsyncClient, fake_portal: FakePortal, model: FakeModel
) -> None:
    response = await user_client.post(URL, data={"team_id": "1", "text": "   "})
    assert response.status_code == 400
    assert model.prompts == []


async def test_quick_add_other_team_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, model: FakeModel
) -> None:
    response = await user_client.post(URL, data={"team_id": "2", "text": "anything"})
    assert response.status_code == 404
    assert model.prompts == []


async def test_quick_add_model_error_is_502(
    user_client: AsyncClient, fake_portal: FakePortal, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def failing(*_args: Any, **_kwargs: Any) -> None:
        raise llm.LLMError("boom")

    monkeypatch.setattr(quick_add_service.llm, "generate_structured", failing)
    response = await user_client.post(URL, data={"team_id": "1", "text": "anything"})
    assert response.status_code == 502


async def test_quick_add_needs_login(client: AsyncClient) -> None:
    response = await client.post(URL, data={"team_id": "1", "text": "anything"})
    assert response.status_code == 401
