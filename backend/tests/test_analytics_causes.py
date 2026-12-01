from datetime import UTC, datetime
from math import log

import pytest

from backend.analytics.causes import (
    CAUSE_CODES,
    DEFAULT_TEMPERATURE,
    build_evidence_bundle,
    cause_probabilities,
    fit_cause_temperature,
    rank_causes,
)

_HOUR = 3_600_000
_MAY_EVENING = int(datetime(2025, 5, 11, 13, tzinfo=UTC).timestamp() * 1000)


def _row(index: int, text: str = "") -> dict:
    return {"id": f"ticket-{index}", "created_at": _MAY_EVENING + index, "text_redacted": text}


def test_bilingual_cause_cues_expose_exact_redacted_evidence_and_factors() -> None:
    rows = [
        {
            **_row(index, "फ़ोन [PHONE]। स्टोर में नहीं थे।" if index % 2 else "spare part hi nahi tha"),
            "closure_remark_redacted": "Repair postponed. No spare parts were available.",
        }
        for index in range(25)
    ]
    bundle = build_evidence_bundle(rows, peer_gap=3)
    strongest, second = rank_causes(bundle)
    assert strongest.cause_code == "PARTS_MATERIAL_SHORTAGE"
    assert strongest.status == "likely"
    assert strongest.confidence > second.confidence
    assert "cited repairs" in strongest.what_would_change
    assert sum(factor.contribution for factor in strongest.factors) == pytest.approx(
        strongest.score
    )
    assert sum(factor.weight for factor in strongest.factors) == pytest.approx(1.0)
    for factor in strongest.factors:
        assert factor.contribution == pytest.approx(factor.normalized * factor.weight)
    evidence = bundle.cause_text[strongest.cause_code]
    assert evidence.complaint_lexicon_hits == evidence.closure_lexicon_hits == len(rows)
    assert len(evidence.examples) == 3
    assert {item.span.source for item in evidence.examples} == {"complaint", "closure_remark"}
    for item in evidence.examples:
        assert item.span.text == item.source_text[item.span.start : item.span.end]
    assert any("[PHONE]" in item.source_text for item in evidence.examples)


def test_peer_baselines_and_lifecycle_signals_use_observed_times() -> None:
    rows = []
    peers = []
    for index in range(12):
        row = _row(index, "ticket close dikh raha but kisi ne aake test nahi")
        start = row["created_at"]
        peers.append(
            {
                **row,
                "created_at": start - 9 * _HOUR,
                "first_response_at": start + _HOUR,
                "first_closed_at": start + 22 * _HOUR,
            }
        )
        rows.append(
            {
                **row,
                "first_response_at": start + _HOUR // 2,
                "first_closed_at": start + _HOUR,
                "closed_at": start + 18 * 24 * _HOUR,
                "reopened_at": start + (15 * 24 + 1) * _HOUR,
                "reopened_flag": True,
                "repeated": True,
                "transfer_count": 3,
                "closure_remark_redacted": "Marked resolved.",
                "semantic_match": 0.25,
                "generic_flag": True,
                "no_visit": True,
            }
        )
    bundle = build_evidence_bundle(rows, peer_rows=peers, sample_size=4, peer_gap=2.0)
    stats = bundle.lifecycle
    assert bundle.sampled_complaints == bundle.sampled_remarks == 4
    assert stats.response_count == stats.closed_count == 12
    assert stats.median_first_response_hours == 0.5
    assert stats.peer_median_first_response_hours == 10
    assert stats.median_days_to_reopen == 15
    assert stats.median_closure_hours == 1
    assert stats.fast_closure_threshold_hours == 31
    assert stats.mean_transfer_count == 3
    assert stats.reopen_rate == stats.fast_closure_rate == stats.high_transfer_rate == 1
    assert stats.generic_remark_rate == stats.no_visit_rate == stats.summer_evening_share == 1
    assert stats.peer_summer_evening_share == stats.peer_repeat_rate == 0
    assert stats.mean_remarks_gap == 0.75
    assert stats.peer_gap == 2
    leading = rank_causes(bundle)[0]
    assert leading.cause_code == "CLOSURE_WITHOUT_VERIFICATION"
    assert any(
        factor.name == "fast_closures" and factor.contribution > 0 for factor in leading.factors
    )


def test_confidence_calibration_uses_only_explicit_development_examples() -> None:
    raw_examples = (
        ("The contractor has not been paid.", "CONTRACTOR_PAYMENT_DELAY"),
        ("The file was transferred back and forth.", "ROUTING_JURISDICTION_PINGPONG"),
    )
    examples = [
        (build_evidence_bundle([_row(index, text) for index in range(28)]), label)
        for text, label in raw_examples
    ]
    temperature = fit_cause_temperature(examples)
    initial_loss = 0.0
    calibrated_loss = 0.0
    for bundle, label in examples:
        probabilities = cause_probabilities(bundle, temperature)
        assert set(probabilities) == set(CAUSE_CODES)
        assert sum(probabilities.values()) == pytest.approx(1)
        assert rank_causes(bundle, temperature=temperature)[0].cause_code == label
        initial_loss -= log(cause_probabilities(bundle)[label])
        calibrated_loss -= log(probabilities[label])
    assert calibrated_loss < initial_loss
    assert fit_cause_temperature(()) == DEFAULT_TEMPERATURE


def test_sparse_evidence_and_missing_lifecycle_values_remain_uncertain() -> None:
    empty = build_evidence_bundle([])
    assert empty.lifecycle.median_closure_hours is None
    assert empty.lifecycle.median_days_to_reopen is None
    assert set(cause_probabilities(empty).values()) == {1 / len(CAUSE_CODES)}
    single = build_evidence_bundle([_row(1, "Spare parts ran out.")])
    assert rank_causes(single)[0].cause_code == "PARTS_MATERIAL_SHORTAGE"
    assert rank_causes(single)[0].confidence < 0.2
    assert rank_causes(single, limit=0) == ()
    with pytest.raises(ValueError, match="finite"):
        rank_causes(single, temperature=float("nan"))
