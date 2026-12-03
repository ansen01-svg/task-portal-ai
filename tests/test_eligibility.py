"""Eligibility check: verification of the model's answer and the route (fake model)."""

import io
from datetime import date
from typing import Any

import docx
import httpx
import pytest
from httpx import AsyncClient

from task_portal_ai.schemas.eligibility import CompanyCheck, ConditionResult, Evidence
from task_portal_ai.services import eligibility, llm, portal
from tests.fake_portal import FakePortal

URL = "/api/v1/tenders/eligibility"
BID = date(2026, 12, 20)
CONDITIONS = ["Turnover of Rs. 5 crore", "ISO 9001 certificate", "Five similar projects"]

ITEMS: dict[int, dict[str, Any]] = {
    1: {
        "id": 1,
        "title": "Turnover FY24",
        "category": "financial",
        "details": "Turnover Rs. 7 crore",
        "valid_until": None,
        "files": [{"id": 101, "file_name": "ca-letter.docx", "mime_type": "x"}],
    },
    2: {
        "id": 2,
        "title": "ISO 9001",
        "category": "certificate",
        "details": "",
        "valid_until": "2026-06-30",
        "files": [],
    },
}


def result(index: int, verdict: str, *evidence: Evidence) -> ConditionResult:
    return ConditionResult(
        condition_index=index,
        verdict=verdict,  # type: ignore[arg-type]
        reason="because",
        evidence=list(evidence),
    )


def ev(item_id: int, file: str = "", page: int = 0) -> Evidence:
    return Evidence(item_id=item_id, file=file, page=page, quote="Turnover Rs. 7 crore")


def test_verify_checks_the_models_answer() -> None:
    out = eligibility.verify(
        CONDITIONS,
        [
            result(0, "met", ev(1, "ca-letter.docx", 1)),
            result(0, "not_met"),  # a second verdict for the same condition is ignored
            result(1, "met", ev(99), ev(2, "made-up.pdf")),  # evidence that does not exist
            result(7, "met", ev(1)),  # a condition that does not exist is ignored
        ],
        ITEMS,
        BID,
    )
    assert [r.verdict for r in out] == ["met", "unclear", "unclear"]
    assert out[0].evidence[0].item_title == "Turnover FY24"
    assert "No usable evidence" in out[1].reason and out[1].evidence == []
    assert out[2].reason.startswith("Not assessed")


def test_verify_warns_when_evidence_expires_before_the_bid() -> None:
    out = eligibility.verify(["ISO 9001 certificate"], [result(0, "met", ev(2))], ITEMS, BID)
    assert out[0].verdict == "met"
    assert out[0].warning and "2026-06-30" in out[0].warning


def test_verify_not_met_keeps_its_verdict_without_evidence() -> None:
    out = eligibility.verify(["Turnover"], [result(0, "not_met")], ITEMS, BID)
    assert out[0].verdict == "not_met" and out[0].warning is None


@pytest.fixture
def fake_portal(monkeypatch: pytest.MonkeyPatch) -> FakePortal:
    fake = FakePortal()
    monkeypatch.setattr(portal, "transport", httpx.MockTransport(fake.handler))
    out = io.BytesIO()
    document = docx.Document()
    document.add_paragraph("CA letter: turnover Rs. 7 crore")
    document.save(out)
    fake.files = {101: ("ca-letter.docx", out.getvalue())}
    fake.companies = [{"id": 5, "name": "Acme"}, {"id": 6, "name": "Beta"}]
    fake.items = {5: list(ITEMS.values()), 6: []}
    fake.tender = {
        "due_date": "2026-12-20",
        "details": {"eligibility": [{"value": c, "file": "n.pdf", "page": 1} for c in CONDITIONS]},
    }
    return fake


@pytest.fixture
def prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replaces the model call: always says condition 0 is met by record 1."""
    seen: list[str] = []

    async def fake_structured(messages: Any, **kwargs: Any) -> CompanyCheck:
        seen.append(messages[-1]["content"])
        return CompanyCheck(results=[result(0, "met", ev(1, "ca-letter.docx", 1))])

    monkeypatch.setattr(llm, "generate_structured", fake_structured)
    return seen


async def test_check_runs_per_company(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": [5, 6]})
    assert response.status_code == 200
    companies = response.json()["companies"]
    assert [c["company_name"] for c in companies] == ["Acme", "Beta"]
    assert [r["verdict"] for r in companies[0]["results"]] == ["met", "unclear", "unclear"]
    assert len(prompts) == 2
    assert "[Record 1: Turnover FY24 | financial]" in prompts[0]
    assert "[File: ca-letter.docx] (record 1)" in prompts[0]
    assert "CA letter: turnover Rs. 7 crore" in prompts[0]
    assert "0. Turnover of Rs. 5 crore" in prompts[0]


async def test_check_needs_an_admin(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    fake_portal.admins = set()
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": [5]})
    assert response.status_code == 403
    assert prompts == []


async def test_check_without_saved_tender_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    fake_portal.tender = None
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": [5]})
    assert response.status_code == 404


async def test_check_without_conditions_is_400(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    fake_portal.tender = {"due_date": None, "details": {"eligibility": []}}
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": [5]})
    assert response.status_code == 400


async def test_check_unknown_company_is_404(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": [5, 99]})
    assert response.status_code == 404
    assert prompts == []


async def test_check_needs_at_least_one_company(
    user_client: AsyncClient, fake_portal: FakePortal, prompts: list[str]
) -> None:
    response = await user_client.post(URL, json={"project_id": 3, "company_ids": []})
    assert response.status_code == 422
