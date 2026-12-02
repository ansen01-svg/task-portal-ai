"""What the model returns for a tender.

Kept deliberately plain for the model's structured output: no defaults and no unions inside
Fact (a larger schema is refused as "too complex"). Use empty_details() for an empty result.
"""

from pydantic import BaseModel, Field


class Fact(BaseModel):
    """A value copied from the tender, with where it was found."""

    value: str = Field(description="As written in the tender, e.g. 'Rs. 2,00,000'")
    file: str = Field(description="File name from the nearest [File: ...] marker; '' if none")
    page: int = Field(description="Page number from the nearest [Page n] marker; 0 if none")


class KeyDate(Fact):
    label: str = Field(description="What the date is for, e.g. 'Last date of bid submission'")


class TenderDetails(BaseModel):
    title: str | None
    issuing_authority: Fact | None
    reference_number: Fact | None
    estimated_value: Fact | None
    emd: Fact | None = Field(description="Earnest money deposit / bid security")
    performance_security: Fact | None
    key_dates: list[KeyDate]
    eligibility: list[Fact] = Field(description="One eligibility condition per item")
    required_documents: list[Fact] = Field(description="One document per item")
    evaluation_criteria: list[Fact] = Field(description="How bids are scored or ranked")
    scope: list[Fact] = Field(description="Main parts of the work, one per item")
    payment_terms: list[Fact] = Field(description="Payment timelines, milestones, deductions")
    deliverables: list[Fact] = Field(description="Deliverables and milestones, with timelines")
    conflicts: list[Fact] = Field(
        description="Places where the documents contradict each other or themselves; "
        "the value says what differs and where"
    )


def empty_details() -> TenderDetails:
    return TenderDetails(
        title=None,
        issuing_authority=None,
        reference_number=None,
        estimated_value=None,
        emd=None,
        performance_security=None,
        key_dates=[],
        eligibility=[],
        required_documents=[],
        evaluation_criteria=[],
        scope=[],
        payment_terms=[],
        deliverables=[],
        conflicts=[],
    )


# Request and response of POST /tenders/extract (not sent to the model, so defaults are fine)
class TenderExtractRequest(BaseModel):
    project_id: int
    file_ids: list[int] | None = None  # None = every readable file of the project


class SkippedFile(BaseModel):
    name: str
    reason: str


class TenderExtractResponse(BaseModel):
    details: TenderDetails
    files_used: list[str]
    files_skipped: list[SkippedFile]
    cost_usd: float | None
