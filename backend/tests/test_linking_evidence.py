from pathlib import Path

import pytest
import yaml

from backend.nlp.evidence import (
    SummaryFacts,
    extract_cause_evidence,
    summarize_evidence,
    summary_is_grounded,
)

PLANTED_PHRASES = Path(__file__).parents[1] / "datagen" / "phrases.yaml"


def test_detects_all_planted_cause_codes_with_literal_offsets() -> None:
    phrases = yaml.safe_load(PLANTED_PHRASES.read_text(encoding="utf-8"))["causes"]
    assert len(phrases) == 8
    for cause, languages in phrases.items():
        for style, examples in languages.items():
            for example in examples:
                text = f"[PHONE] {example}"
                matches = extract_cause_evidence(text)
                assert cause in {item.cause_code for item in matches}, (cause, style, example)
                for candidate in matches:
                    assert 0.0 <= candidate.prototype_similarity <= 1.0
                    for span in candidate.spans:
                        assert span.source == "complaint"
                        assert span.start >= len("[PHONE] ")
                        assert text[span.start : span.end] == span.text


def test_separates_complaint_offsets_from_closure_offsets() -> None:
    complaint = "मकान [ADDRESS_NO]। रॉड नहीं है।"
    closure = "Inspected. PUMP STOPPED when we found the SEAL WAS OUT OF STOCK."
    (cause,) = extract_cause_evidence(complaint, closure)
    assert cause.cause_code == "PARTS_MATERIAL_SHORTAGE"
    assert [span.source for span in cause.spans] == ["complaint", "closure_remark"]
    expect = {"complaint": "रॉड नहीं है", "closure_remark": "OUT OF STOCK"}
    originals = {"complaint": complaint, "closure_remark": closure}
    for span in cause.spans:
        assert originals[span.source][span.start : span.end] == expect[span.source]


def test_prototype_similarity_can_highlight_an_observed_clause() -> None:
    text = "[PERSON] said this. Nobody inspected the site because the local mechanic job is vacant."
    (cause,) = extract_cause_evidence(text)
    (span,) = cause.spans
    assert cause.cause_code == "STAFF_VACANCY_NO_VISIT"
    assert cause.prototype_similarity >= 0.95
    assert span.match_type == "prototype"
    assert span.text == text[span.start : span.end]
    assert span.text.startswith("Nobody inspected")


@pytest.mark.parametrize("text", ("", "The tap water tastes odd.", "A leak appeared after dark."))
def test_ordinary_grievances_do_not_manufacture_cause_evidence(text: str) -> None:
    assert extract_cause_evidence(text, "Complaint resolved.") == ()


def test_summary_counts_have_structured_provenance_including_place_numbers() -> None:
    facts = SummaryFacts(
        complaint_count=14,
        service="water_quality",
        location="मुरैना ०५",
        weeks=6,
        reopened_count=9,
        reopen_window_days=25,
        generic_closure_count=7,
    )
    result = summarize_evidence(facts)
    assert result == (
        "14 water quality complaints in मुरैना ०५ over 6 weeks. "
        "9 reopened within 25 days. 7 had generic closure remarks."
    )
    assert summary_is_grounded(result, facts)
    assert summary_is_grounded(result.replace("०५", "05"), facts)
    assert not summary_is_grounded(result.replace("०५", "०६"), facts)
    assert not summary_is_grounded(result.replace("6 weeks", "52 weeks"), facts)
    assert not summary_is_grounded(result.replace("25 days", "-25 days"), facts)
    assert not summary_is_grounded(result + " An additional ½ block was affected.", facts)
    assert not summary_is_grounded(result + " 14 more complaints followed.", facts)


def test_summary_requires_observed_reopening_counts_for_a_window() -> None:
    with pytest.raises(ValueError, match="reopening count"):
        SummaryFacts(
            complaint_count=14,
            service="handpump",
            location="Block X",
            weeks=6,
            reopen_window_days=25,
        )
