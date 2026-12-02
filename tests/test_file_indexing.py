"""Project files in the search index: text and scanned PDFs, Word, images skipped, search_files."""

import io
import json
from typing import Any

import docx
import httpx
import pypdf
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import FileChunk
from task_portal_ai.services import embeddings, file_indexing, llm, portal, tools
from tests.fake_portal import FakePortal
from tests.test_search import FakeVoyage

KEY = {"X-Internal-Key": "test-internal-key"}
TOKEN = "user-token"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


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
def vision_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fake vision model: answers with a marked transcription of the pages it was given."""
    calls: list[int] = []

    async def fake_read(attachments: list[llm.Attachment], instruction: str, **_kwargs: Any) -> str:
        pages = len(pypdf.PdfReader(io.BytesIO(attachments[0].data)).pages)
        calls.append(pages)
        return "\n".join(
            f"[[PAGE {k}]]\nScanned clause {k} about the bid security" for k in range(1, pages + 1)
        )

    monkeypatch.setattr(llm, "read_attachments", fake_read)
    return calls


def text_pdf(pages: list[str]) -> bytes:
    """A real PDF whose pages hold the given text (so pypdf can read it back)."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    for i, text in enumerate(pages):
        page_id, content_id = 3 + 2 * i, 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {3 + 2 * len(pages)} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        assert page_id == 3 + 2 * i
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def blank_pdf(pages: int) -> bytes:
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def add_file(fake: FakePortal, file_id: int, name: str, data: bytes, **meta: Any) -> None:
    fake.files[file_id] = (name, data)
    fake.file_meta[file_id] = {
        "id": file_id,
        "project_id": 3,
        "team_id": 1,
        "project_code": "CRRMS",
        "project_name": "CRRMS",
        "file_name": name,
        "mime_type": "application/pdf",
        "size": len(data),
        **meta,
    }


async def stored(file_id: int) -> list[FileChunk]:
    async with AsyncSessionLocal() as db:
        rows = await db.scalars(select(FileChunk).where(FileChunk.file_id == file_id))
        return list(rows)


async def search(query: str, **extra: Any) -> list[dict[str, Any]]:
    output, is_error = await tools.run_read_tool(TOKEN, "search_files", {"query": query, **extra})
    assert not is_error
    return json.loads(output)["results"]


def test_split_marked_pages() -> None:
    answer = "[[PAGE 1]]\nFirst\n[[PAGE 2]]\n[[blank]]\n[[PAGE 3]]\nThird"
    assert file_indexing.split_marked_pages(answer, [10, 11, 12]) == {10: "First", 12: "Third"}
    assert file_indexing.split_marked_pages("No markers", [7, 8]) == {7: "No markers"}


async def test_text_pdf_is_indexed_per_page_and_cited(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage, vision_calls: list[int]
) -> None:
    add_file(
        fake_portal,
        1,
        "tender.pdf",
        text_pdf(
            [
                "Eligibility: bidder must have turnover of 5 crore in the last three years",
                "Earnest money deposit EMD is 2 lakh payable by demand draft before submission",
            ]
        ),
    )
    r = await client.post("/api/v1/index/file/1", headers=KEY)
    assert r.json() == {"result": "indexed"}
    assert vision_calls == []  # text pages never go to the model
    assert {c.page for c in await stored(1)} == {1, 2}

    hits = await search("earnest money deposit")
    assert (hits[0]["file_name"], hits[0]["page"]) == ("tender.pdf", 2)
    assert "EMD" in hits[0]["snippet"]

    downloads = [r for r in fake_portal.requests if r.url.path.endswith("/download")]
    r = await client.post("/api/v1/index/file/1", headers=KEY)
    assert r.json() == {"result": "unchanged"}
    assert [r for r in fake_portal.requests if r.url.path.endswith("/download")] == downloads


async def test_scanned_pages_are_read_by_the_vision_model_in_batches(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage, vision_calls: list[int]
) -> None:
    add_file(fake_portal, 2, "scan.pdf", blank_pdf(7))
    r = await client.post("/api/v1/index/file/2", headers=KEY)
    assert r.json() == {"result": "indexed"}
    assert vision_calls == [5, 2]
    assert {c.page for c in await stored(2)} == set(range(1, 8))


async def test_word_file_has_no_page_numbers(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("Scope of work: supply of enzyme drums to all store rooms")
    document.save(buffer)
    add_file(fake_portal, 3, "scope.docx", buffer.getvalue(), mime_type="application/docx")
    r = await client.post("/api/v1/index/file/3", headers=KEY)
    assert r.json() == {"result": "indexed"}
    hits = await search("enzyme drums")
    assert (hits[0]["file_name"], hits[0]["page"]) == ("scope.docx", None)


async def test_images_and_empty_files_are_skipped(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    add_file(fake_portal, 4, "plan.png", PNG, mime_type="image/png")
    add_file(fake_portal, 5, "empty.txt", b"   ", mime_type="text/plain")
    for file_id in (4, 5):
        r = await client.post(f"/api/v1/index/file/{file_id}", headers=KEY)
        assert r.json() == {"result": "skipped"}
    assert await stored(4) == [] and await stored(5) == []


async def test_contacts_never_reach_voyage(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    add_file(
        fake_portal,
        6,
        "notes.txt",
        b"Contact Ravi on 9876543210 or ravi@example.com for the bid",
        mime_type="text/plain",
    )
    await client.post("/api/v1/index/file/6", headers=KEY)
    assert voyage.embedded
    assert all("9876543210" not in t and "ravi@example.com" not in t for t in voyage.embedded)


async def test_deleted_file_is_removed(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    add_file(
        fake_portal,
        7,
        "old.txt",
        b"Old bid rules that no longer apply to anyone at all",
        mime_type="text/plain",
    )
    await client.post("/api/v1/index/file/7", headers=KEY)
    assert await stored(7)
    del fake_portal.file_meta[7]
    r = await client.post("/api/v1/index/file/7", headers=KEY)
    assert r.json() == {"result": "deleted"}
    assert await stored(7) == []


async def test_search_files_stays_in_the_users_teams_and_project(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    add_file(
        fake_portal,
        8,
        "fees.txt",
        b"Renewal fee rules for the CRRMS project are listed here",
        mime_type="text/plain",
    )
    add_file(
        fake_portal,
        9,
        "other-project.txt",
        b"Renewal fee rules for another project",
        mime_type="text/plain",
        project_id=4,
    )
    add_file(
        fake_portal,
        10,
        "hr.txt",
        b"Renewal fee secret rules of another team",
        mime_type="text/plain",
        team_id=2,
    )
    for file_id in (8, 9, 10):
        await client.post(f"/api/v1/index/file/{file_id}", headers=KEY)

    # The user is only in team 1; project_id narrows to one project
    assert {h["file_id"] for h in await search("renewal fee rules")} == {8, 9}
    assert [h["file_id"] for h in await search("renewal fee rules", project_id=3)] == [8]


async def test_index_all_includes_files(
    client: AsyncClient, fake_portal: FakePortal, voyage: FakeVoyage
) -> None:
    add_file(
        fake_portal,
        8,
        "fees.txt",
        b"Renewal fee rules for the CRRMS project are listed here",
        mime_type="text/plain",
    )
    add_file(fake_portal, 4, "plan.png", PNG, mime_type="image/png")
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert (r.json()["files_indexed"], r.json()["files_skipped"]) == (1, 1)

    del fake_portal.file_meta[8]
    r = await client.post("/api/v1/index/all", headers=KEY)
    assert r.json()["files_deleted"] == 1
    assert await stored(8) == []
