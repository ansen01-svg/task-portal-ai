"""Reading uploaded files (PDF, Word, images): type detection and text extraction.
Shared by quick add and the project assistant. Imports nothing from other services."""

import io

import docx
import pypdf

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 20
DOCX_MAX_CHARS = 30_000

DOCX = "docx"
# Detected from the file's first bytes, not from the name or the browser's content type
SIGNATURES = (
    (b"%PDF-", "application/pdf"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"PK\x03\x04", DOCX),  # a zip; python-docx checks it really is a Word file
)


class FileError(Exception):
    """A file we can't use; the message is shown to the user."""


def file_type(data: bytes) -> str | None:
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((kind for sig, kind in SIGNATURES if data.startswith(sig)), None)


def docx_text(name: str, data: bytes, max_chars: int = DOCX_MAX_CHARS) -> str:
    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception:
        raise FileError(f"{name} is not a Word document (.docx)") from None
    lines = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)[:max_chars]


def pdf_pages(name: str, data: bytes) -> int:
    try:
        return len(pypdf.PdfReader(io.BytesIO(data)).pages)
    except Exception:
        raise FileError(f"{name} could not be read as a PDF") from None
