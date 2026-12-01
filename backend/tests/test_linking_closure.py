import numpy as np
import pytest

from backend.datagen.patterns import CLOSURE_REMARKS
from backend.nlp.closure import analyze_closures
from backend.nlp.hygiene import prepare_text


def test_boilerplate_clustering_merges_variants_and_counts_rows() -> None:
    remarks = [
        "Complaint resolved as per standard operating procedure in Ward 12.",
        "Complaint resolved as per standard operating proceedure in Ward 24.",
        "COMPLAINT RESOLVED AS PER STANDARD OPERATING PROCEDURE IN WARD 18!",
        "Replaced the leaking valve and inspected the site.",
    ]
    assessments = analyze_closures(["Valve leaks"] * len(remarks), remarks)

    assert len({result.cluster_id for result in assessments[:3]}) == 1
    assert all(result.cluster_size == 3 and result.generic_flag for result in assessments[:3])
    assert assessments[3].cluster_size == 1 and not assessments[3].generic_flag
    reversed_results = analyze_closures(["Valve leaks"] * len(remarks), list(reversed(remarks)))
    assert reversed_results == list(reversed(assessments))


@pytest.mark.parametrize("style", ["hi", "en", "hinglish"])
def test_known_boilerplate_and_specific_verification_in_three_styles(style: str) -> None:
    remarks = [CLOSURE_REMARKS["unverified"][style][0], CLOSURE_REMARKS["verified"][style][0]]
    weak, specific = analyze_closures(["Faulty pump"] * 2, remarks)

    assert weak.generic_flag and not weak.concrete_action
    assert specific.concrete_action and not specific.generic_flag
    assert all(remarks[1][span.start : span.end] == span.text for span in specific.action_spans)


def test_planned_or_negated_actions_are_not_completed_actions() -> None:
    remarks = [
        "The valve was not replaced. Mechanic will be sent tomorrow.",
        "पंप बदला नहीं गया। अभी जाना बाकी है।",
        "Pump theek kiya nahi. Kal team jayegi.",
        "Valve was replaced. Pressure restored.",
    ]
    findings = analyze_closures(["The valve leaks"] * len(remarks), remarks)
    assert [finding.concrete_action for finding in findings] == [False, False, False, True]


def test_semantic_scores_use_aligned_vectors_and_lexical_fallback() -> None:
    complaint = prepare_text("Handpump is broken")
    complaints = [complaint.redacted_text] * 4
    remarks = ["Repaired handpump", "Replaced feeder", "Handpump repaired", "Street light changed"]
    findings = analyze_closures(
        complaints,
        remarks,
        complaint_keys=[complaint.phonetic_key] * 4,
        complaint_vectors=np.array([[1.0, 0.0]] * 4),
        remark_vectors=np.array([[2.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [np.nan, 0.0]]),
    )

    assert [finding.match_method for finding in findings] == [
        "embedding_cosine",
        "embedding_cosine",
        "phonetic_lexical",
        "phonetic_lexical",
    ]
    assert findings[0].semantic_match == 1.0
    assert findings[1].semantic_match == 0.0
    assert findings[2].semantic_match > findings[3].semantic_match


def test_missing_remarks_and_protected_spans() -> None:
    remark = prepare_text(
        "Replaced the pump. Inspector Name: Hari, phone 9812345678."
    ).redacted_text
    findings = analyze_closures(["Pump is off"] * 4, [None, "   ", "[PHONE]", remark])
    assert findings[:3] == [None, None, None]
    assert findings[3].action_spans[0].text == "Replaced the pump"
    assert "9812345678" not in repr(findings)


def test_misaligned_inputs_fail_explicitly() -> None:
    with pytest.raises(ValueError, match="same number of rows"):
        analyze_closures(["Water off"], [])
    with pytest.raises(ValueError, match="aligned"):
        analyze_closures(["Water off"], ["closed"], complaint_keys=[])
    with pytest.raises(ValueError, match="both"):
        analyze_closures(["Water off"], ["closed"], complaint_vectors=np.ones((1, 2)))
    with pytest.raises(ValueError, match="matching"):
        analyze_closures(
            ["Water off"],
            ["closed"],
            complaint_vectors=np.ones((1, 2)),
            remark_vectors=np.ones((1, 3)),
        )
