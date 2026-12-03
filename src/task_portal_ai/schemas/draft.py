"""Drafting one section of a tender response.

DraftOutput is what the model returns (flat). The rest is the request and response of
POST /tenders/draft.
"""

from typing import Literal

from pydantic import BaseModel, Field

Section = Literal[
    "covering_letter",
    "understanding",
    "technical_approach",
    "work_plan",
    "team",
    "experience",
    "compliance_statement",
]


class DraftOutput(BaseModel):
    content: str = Field(description="The section as Markdown, ready for a person to edit")
    used_records: list[int] = Field(
        description="Numbers of the company records the text relies on, from [Record n: ...]"
    )
    missing: list[str] = Field(
        description="What a person still has to supply, one short item per [TO FILL: ...]"
    )


class DraftRequest(BaseModel):
    project_id: int
    section: Section
    # The bidding company; its records are admin only, so this needs an admin
    company_id: int | None = None
    instructions: str | None = Field(default=None, max_length=1000)


class UsedRecord(BaseModel):
    item_id: int
    title: str


class DraftResponse(BaseModel):
    section: Section
    title: str
    content: str
    placeholders: int
    missing: list[str]
    used_records: list[UsedRecord]
    # Numbers in the text that appear nowhere in the tender, the records or the instructions
    unverified_numbers: list[str]
    cost_usd: float | None
