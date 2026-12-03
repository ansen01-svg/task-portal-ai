"""Eligibility check: tender conditions against a company's records.

Model output (CompanyCheck) is kept flat like TenderDetails: Literal is fine, defaults and
unions are not. The rest is the request and response of POST /tenders/eligibility.
"""

from typing import Literal

from pydantic import BaseModel, Field

from task_portal_ai.schemas.tender import SkippedFile


class Evidence(BaseModel):
    item_id: int = Field(description="Number of the record, from its [Record n: ...] marker")
    file: str = Field(
        description="File name from the nearest [File: ...] marker; '' if the "
        "evidence is the record's own text"
    )
    page: int = Field(description="Page number from the nearest [Page n] marker; 0 if none")
    quote: str = Field(description="The words that prove it, copied; under 200 characters")


class ConditionResult(BaseModel):
    condition_index: int = Field(description="Number of the condition, as listed")
    verdict: Literal["met", "not_met", "unclear"]
    reason: str = Field(description="One or two sentences a bid manager can check")
    evidence: list[Evidence]


class CompanyCheck(BaseModel):
    results: list[ConditionResult]


# Request and response of POST /tenders/eligibility


class EligibilityRequest(BaseModel):
    project_id: int
    company_ids: list[int] = Field(min_length=1, max_length=5)


class EvidenceOut(BaseModel):
    item_id: int
    item_title: str
    file: str
    page: int
    quote: str


class ConditionOut(BaseModel):
    index: int
    condition: str
    verdict: Literal["met", "not_met", "unclear"]
    reason: str
    evidence: list[EvidenceOut]
    warning: str | None  # e.g. a certificate that expires before the bid date


class CompanyResult(BaseModel):
    company_id: int
    company_name: str
    results: list[ConditionOut]
    files_skipped: list[SkippedFile]


class EligibilityResponse(BaseModel):
    companies: list[CompanyResult]
    cost_usd: float | None
