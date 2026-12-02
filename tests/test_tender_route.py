import io

import docx
import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.tender import TenderDetails, empty_details
from task_portal_ai.services import portal, tender_extract
from tests.fake_portal import FakePortal

URL = "/api/v1/tenders/extract"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 20


def make_docx(text: str) -> bytes:
    document = docx.Document()
    document.add_paragraph(text)
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replaces the model call; records the file names it was given."""
    calls: list[list[str]] = []

    async def fake_extract(files, usage=None) -> TenderDetails:
        calls.append([name for name, _ in files])
        return empty_details().model_copy(update={"title": "Property tax tender"})

    monkeypatch.setattr(tender_extract, "extract_tender", fake_extract)
    return calls


async def test_extract_reads_project_files(
    user_client: AsyncClient, fake_portal: FakePortal, seen: list[list[str]]
) -> None:
    fake_portal.files = {1: ("tender.docx", make_docx("EMD is 10 lakh")), 2: ("logo.png", PNG)}
    response = await user_client.post(URL, json={"project_id": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["details"]["title"] == "Property tax tender"
    assert body["details"]["deliverables"] == []
    assert body["files_used"] == ["tender.docx"]
    assert [s["name"] for s in body["files_skipped"]] == ["logo.png"]
    assert seen == [["tender.docx"]]


async def test_extract_only_chosen_files(
    user_client: AsyncClient, fake_portal: FakePortal, seen: list[list[str]]
) -> None:
    fake_portal.files = {1: ("a.docx", make_docx("A")), 2: ("b.docx", make_docx("B"))}
    response = await user_client.post(URL, json={"project_id": 3, "file_ids": [2]})
    assert response.status_code == 200
    assert seen == [["b.docx"]]


async def test_extract_unknown_file_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, seen: list[list[str]]
) -> None:
    fake_portal.files = {1: ("a.docx", make_docx("A"))}
    response = await user_client.post(URL, json={"project_id": 3, "file_ids": [1, 99]})
    assert response.status_code == 404
    assert seen == []


async def test_extract_nothing_readable_is_400(
    user_client: AsyncClient, fake_portal: FakePortal, seen: list[list[str]]
) -> None:
    fake_portal.files = {1: ("logo.png", PNG)}
    response = await user_client.post(URL, json={"project_id": 3})
    assert response.status_code == 400
    assert seen == []


async def test_extract_too_many_files_is_413(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    seen: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tender_extract, "MAX_FILES", 1)
    fake_portal.files = {1: ("a.docx", make_docx("A")), 2: ("b.docx", make_docx("B"))}
    response = await user_client.post(URL, json={"project_id": 3})
    assert response.status_code == 413
    assert seen == []


async def test_extract_too_long_is_413(
    user_client: AsyncClient,
    fake_portal: FakePortal,
    seen: list[list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tender_extract, "MAX_TOTAL_CHARS", 5)
    fake_portal.files = {1: ("a.docx", make_docx("a long enough paragraph"))}
    response = await user_client.post(URL, json={"project_id": 3})
    assert response.status_code == 413
    assert seen == []
