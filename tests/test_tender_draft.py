"""Drafting a tender section: the number check, the summary and the route (fake model)."""

import io
from typing import Any

import docx
import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.draft import DraftOutput
from task_portal_ai.services import llm, portal, tender_draft
from tests.fake_portal import FakePortal

URL = "/api/v1/tenders/draft"

DETAILS = {
    "title": "Property tax software",
    "estimated_value": {"value": "Rs. 5,00,000", "file": "nit.pdf", "page": 2},
    "key_dates": [{"label": "Bid submission", "value": "20-12-2026", "file": "nit.pdf", "page": 1}],
    "scope": [{"value": "Develop a billing module", "file": "sow.pdf", "page": 3}],
    "eligibility": [],
}


def test_summary_lists_facts_with_sources() -> None:
    text = tender_draft.tender_summary({"details": DETAILS, "due_date": "2026-12-20"})
    assert "Tender: Property tax software" in text
    assert "- Estimated value: Rs. 5,00,000 (nit.pdf, p. 2)" in text
    assert "- Bid submission: 20-12-2026 (nit.pdf, p. 1)" in text
    assert "Scope of work:\n- Develop a billing module (sow.pdf, p. 3)" in text


def test_unverified_numbers_flags_invented_figures() -> None:
    source = "Turnover Rs. 7 crore in 2024. Estimated value Rs. 5,00,000. 120 staff."
    content = (
        "We have 120 staff, 2024 turnover, a 5,00,000 value, and 450 projects. "
        "Phase 1 [TO FILL: 999]"
    )
    assert tender_draft.unverified_numbers(content, source) == ["450"]


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    out = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("CA letter: turnover Rs. 7 crore")
    document.save(out)
    fake.files = {101: ("ca-letter.docx", out.getvalue())}
    fake.companies = [{"id": 5, "name": "Acme"}]
    fake.items = {
        5: [
            {
                "id": 1,
                "title": "Turnover FY24",
                "category": "financial",
                "details": "Turnover Rs. 7 crore",
                "valid_until": None,
                "files": [{"id": 101, "file_name": "ca-letter.docx", "mime_type": "x"}],
            }
        ]
    }
    fake.tender = {"due_date": "2026-12-20", "details": DETAILS}
    return fake


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    async def fake_structured(messages: Any, **kwargs: Any) -> DraftOutput:
        # The context (tender + records) is sent apart from the prompt so it can be cached
        seen.append(f"{kwargs.get('context') or ''}\n{messages[-1]['content']}")
        return DraftOutput(
            content=(
                "# Experience\nTurnover Rs. 7 crore. We served 450 clients. [TO FILL: client names]"
            ),
            used_records=[1, 99],
            missing=["client names"],
        )

    monkeypatch.setattr(llm, "generate_structured", fake_structured)
    return seen


async def test_draft_with_company(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    body = {"project_id": 3, "section": "experience", "company_id": 5, "instructions": "Be brief"}
    response = await user_client.post(URL, json=body)
    assert response.status_code == 200
    data = response.json()
    assert data["title"] == "Relevant experience"
    assert data["placeholders"] == 1 and data["missing"] == ["client names"]
    assert data["used_records"] == [{"item_id": 1, "title": "Turnover FY24"}]  # 99 is dropped
    assert data["unverified_numbers"] == ["450"]
    assert "[Record 1: Turnover FY24 | financial]" in prompts[0]
    assert "Develop a billing module" in prompts[0] and "Be brief" in prompts[0]


async def test_draft_without_company_needs_no_admin(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    fake_portal.admins = set()
    response = await user_client.post(URL, json={"project_id": 3, "section": "covering_letter"})
    assert response.status_code == 200
    assert "none given" in prompts[0]


async def test_draft_with_company_needs_an_admin(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    fake_portal.admins = set()
    body = {"project_id": 3, "section": "team", "company_id": 5}
    assert (await user_client.post(URL, json=body)).status_code == 403
    assert prompts == []


async def test_draft_needs_a_saved_tender_and_a_known_company(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    body = {"project_id": 3, "section": "team", "company_id": 99}
    assert (await user_client.post(URL, json=body)).status_code == 404
    fake_portal.tender = None
    body = {"project_id": 3, "section": "team"}
    assert (await user_client.post(URL, json=body)).status_code == 404
    assert prompts == []


async def test_draft_rejects_an_unknown_section(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"project_id": 3, "section": "poem"})
    assert response.status_code == 422


async def test_draft_sends_tender_and_records_as_shared_context(
    user_client: AsyncClient, fake_portal: FakePortal, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same tender + company = same context, so a second section reads it from the cache."""
    contexts: list[str] = []

    async def fake_structured(messages: Any, **kwargs: Any) -> DraftOutput:
        contexts.append(kwargs["context"])
        return DraftOutput(content="# Section", used_records=[], missing=[])

    monkeypatch.setattr(llm, "generate_structured", fake_structured)
    for section in ("covering_letter", "experience"):
        body = {"project_id": 3, "section": section, "company_id": 5}
        assert (await user_client.post(URL, json=body)).status_code == 200
    assert contexts[0] == contexts[1]
    assert "Tender summary" in contexts[0] and "Company records" in contexts[0]
