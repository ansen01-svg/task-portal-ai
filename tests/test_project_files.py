"""Project assistant reads project files: list, text, Word, PDF, scanned PDF, image."""

import io
from typing import Any

import docx
import httpx
import pypdf
import pytest

from task_portal_ai.services import llm, portal, project_files, tools
from tests.fake_portal import FakePortal

TOKEN = "user-token"
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    return fake


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake_read(attachments: list[llm.Attachment], instruction: str, **kwargs: Any) -> str:
        calls.append({"media_type": attachments[0].media_type, "instruction": instruction})
        return "A floor plan with 3 rooms. Reach ravi@example.com"

    monkeypatch.setattr(llm, "read_attachments", fake_read)
    return calls


def word_file(text: str) -> bytes:
    buffer = io.BytesIO()
    document = docx.Document()
    document.add_paragraph(text)
    document.save(buffer)
    return buffer.getvalue()


def blank_pdf(pages: int) -> bytes:
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


async def read(file_id: int, **extra: Any) -> tuple[str, bool]:
    data = {"project_id": 3, "file_id": file_id, **extra}
    return await tools.run_read_tool(TOKEN, "read_project_file", data)


async def test_list_files(fake_portal: FakePortal) -> None:
    fake_portal.files = {1: ("notes.txt", b"hi"), 2: ("plan.png", PNG)}
    output, is_error = await tools.run_read_tool(TOKEN, "list_project_files", {"project_id": 3})
    assert not is_error
    assert '"file_id": 1' in output and "plan.png" in output


async def test_reads_text_and_word_without_the_model(
    fake_portal: FakePortal, model_calls: list[dict[str, Any]]
) -> None:
    fake_portal.files = {1: ("notes.md", b"Fee is 500"), 2: ("spec.docx", word_file("Rooms: 3"))}
    text_output, _ = await read(1)
    word_output, _ = await read(2)
    assert "Fee is 500" in text_output
    assert "Rooms: 3" in word_output
    assert model_calls == []
    # The token goes to Node but never to the storage link
    assert fake_portal.requests[-1].url.host == "files.example.com"


async def test_image_goes_to_the_model_with_the_question(
    fake_portal: FakePortal, model_calls: list[dict[str, Any]]
) -> None:
    fake_portal.files = {3: ("plan.png", PNG)}
    output, is_error = await read(3, question="How many rooms?")
    assert not is_error
    assert "3 rooms" in output
    assert "ravi@example.com" not in output  # contact details are stripped
    assert model_calls == [{"media_type": "image/png", "instruction": "How many rooms?"}]


async def test_scanned_pdf_goes_to_the_model(
    fake_portal: FakePortal, model_calls: list[dict[str, Any]]
) -> None:
    fake_portal.files = {4: ("scan.pdf", blank_pdf(2))}
    _, is_error = await read(4)
    assert not is_error
    assert model_calls[0]["media_type"] == "application/pdf"
    assert model_calls[0]["instruction"] == project_files.DEFAULT_QUESTION


async def test_long_scanned_pdf_is_refused(
    fake_portal: FakePortal, model_calls: list[dict[str, Any]]
) -> None:
    fake_portal.files = {5: ("big.pdf", blank_pdf(25))}
    output, is_error = await read(5)
    assert is_error and "more than 20 pages" in output
    assert model_calls == []


async def test_unknown_and_binary_files(
    fake_portal: FakePortal, model_calls: list[dict[str, Any]]
) -> None:
    fake_portal.files = {6: ("tool.exe", b"MZ\x00\x00" + b"\x00" * 100)}
    output, is_error = await read(6)
    assert is_error and "can't read" in output
    output, is_error = await read(99)
    assert is_error and "No file 99" in output
