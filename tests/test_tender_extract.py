"""Tender extraction: windows, merge and the model call (fake model)."""

from typing import Any

import pytest

from task_portal_ai.schemas.tender import Fact, KeyDate, TenderDetails, empty_details
from task_portal_ai.services import llm, tender_extract
from task_portal_ai.services.file_indexing import Pages


def details(**fields: Any) -> TenderDetails:
    return empty_details().model_copy(update=fields)


def test_windows_cut_at_page_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tender_extract, "WINDOW_CHARS", 100)
    pages: Pages = [(1, "a" * 60), (2, "b" * 60)]
    result = tender_extract.windows([("nit.pdf", pages)])
    assert len(result) == 2
    assert "[File: nit.pdf]" in result[0] and "[Page 1]" in result[0]
    # The next window repeats the file marker so every page still says which file it is in
    assert result[1].startswith("[File: nit.pdf]") and "[Page 2]" in result[1]


def test_merge_takes_first_single_values_and_joins_lists() -> None:
    first = details(
        emd=Fact(value="Rs. 2,00,000", file="nit.pdf", page=4),
        eligibility=[Fact(value="Turnover of 5 crore", file="nit.pdf", page=5)],
        key_dates=[KeyDate(label="Bid submission", value="20-12-2026", file="nit.pdf", page=2)],
    )
    second = details(
        emd=Fact(value="Rs. 9", file="nit.pdf", page=40),
        eligibility=[
            Fact(value="turnover  of 5 CRORE", file="nit.pdf", page=41),
            Fact(value="ISO 9001", file="nit.pdf", page=42),
        ],
    )
    merged = tender_extract.merge([first, second])
    assert merged.emd and merged.emd.value == "Rs. 2,00,000"
    assert [e.value for e in merged.eligibility] == ["Turnover of 5 crore", "ISO 9001"]
    assert len(merged.key_dates) == 1


def test_merge_keeps_payment_terms_and_conflicts_from_every_window() -> None:
    first = details(payment_terms=[Fact(value="45 days after acceptance", file="nit.pdf", page=2)])
    second = details(
        conflicts=[
            Fact(value="Evaluation: total value (p2) vs QCBS 80:20 (p4)", file="nit.pdf", page=4)
        ],
        payment_terms=[Fact(value="45 days after  acceptance", file="nit.pdf", page=9)],
    )
    merged = tender_extract.merge([first, second])
    assert [t.page for t in merged.payment_terms] == [2]
    assert len(merged.conflicts) == 1


def test_a_value_without_a_source_is_refused() -> None:
    with pytest.raises(ValueError):
        Fact(value="Rs. 2,00,000")  # type: ignore[call-arg]


async def test_extract_reads_each_window_and_adds_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tender_extract, "WINDOW_CHARS", 100)
    prompts: list[str] = []

    async def fake_generate(messages: list[Any], *, usage: llm.Usage | None, **kwargs: Any):
        prompts.append(messages[0]["content"])
        assert usage is not None
        usage.input_tokens += 10
        return details(emd=Fact(value=f"EMD {len(prompts)}", file="nit.pdf", page=len(prompts)))

    monkeypatch.setattr(llm, "generate_structured", fake_generate)
    usage = llm.Usage()
    pages: Pages = [(1, "a" * 80), (2, "b" * 80)]
    result = await tender_extract.extract_tender([("nit.pdf", pages)], usage)
    assert len(prompts) == 2 and usage.input_tokens == 20
    assert result.emd and result.emd.value == "EMD 1"


async def test_empty_tender_makes_no_model_call() -> None:
    assert await tender_extract.extract_tender([("empty.pdf", [])]) == empty_details()
