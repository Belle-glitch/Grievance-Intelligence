"""Exercise the Complaint Lab boundary, past-only retrieval, and suggestions."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np
import pytest

from backend.nlp import pipeline
from backend.nlp.classifier import Classification
from backend.nlp.hygiene import prepare_text
from backend.nlp.threads import PairMatcher, PairThresholds

LABEL = "public_health_engineering/handpump/mechanical_failure"


def _case(id: str, time: int) -> dict:
    text = prepare_text("Handpump lever stuck; call back on 0000002345")
    return {
        "id": id,
        "service": "handpump",
        "block": "Sample block",
        "location_key": "GWALIOR-01",
        "text_redacted": text.redacted_text,
        "phonetic_key": text.phonetic_key,
        "created_at": time,
        "first_closed_at": time + 3600000,
        "closed_at": time + 3600000,
        "reopened_at": None,
        "reopened_flag": False,
        "duplicate_thread_id": "duplicate-1",
        "repeat_chain_id": None,
    }


def test_complaint_lab_uses_one_query_embedding_and_past_only_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beginning = int(datetime(2025, 5, 5, tzinfo=UTC).timestamp() * 1000)
    records = [_case("earlier", beginning), _case("later", beginning + 8_000_000)]
    vectors = np.ones((2, 2), dtype=np.float32) / np.sqrt(np.float32(2))
    matcher = PairMatcher([pipeline.ticket_from_record(row) for row in records], vectors)
    thresholds = {method: PairThresholds(0.0, 0.0) for method in ("char", "hybrid")}
    index = pipeline.ComplaintIndex(records, matcher, thresholds, "e5-small")
    encoded = []

    def encode(key, texts, path, *, cpu_threads):
        assert cpu_threads == 1
        encoded.extend(texts)
        return vectors[:1]

    def predict(prepared, *, cached_query, cpu_threads):
        assert cpu_threads == 1
        assert cached_query[0] == "e5-small"
        np.testing.assert_equal(cached_query[1], vectors[:1])
        return Classification(label=LABEL, top_label=LABEL, confidence=0.94)

    monkeypatch.setattr(pipeline, "encode_texts", encode)
    monkeypatch.setattr(pipeline, "predict_taxonomy", predict)
    received = "Handpump lever stuck. The spare part is out of stock. Call back on 0000003456."
    result = pipeline.analyze_complaint(
        received,
        index=index,
        location_key="GWALIOR-01",
        created_at=datetime.fromtimestamp((beginning + 1_800_000) / 1000, UTC),
    )

    assert len(encoded) == 1 and "0000003456" not in encoded[0]
    assert result.text.redaction_spans[0].kind == "PHONE"
    assert [row.complaint_id for row in result.nearest] == ["earlier"]
    assert "0000002345" not in result.nearest[0].text_redacted
    assert result.suggested_link is not None
    assert result.suggested_link.relation == "duplicate"
    assert result.suggested_link.duplicate_thread_id == "duplicate-1"
    assert any(cause.cause_code == "PARTS_MATERIAL_SHORTAGE" for cause in result.cause_evidence)
    for cause in result.cause_evidence:
        for span in cause.spans:
            assert result.text.redacted_text[span.start : span.end] == span.text


def test_text_without_a_ward_returns_neighbors_without_proposing_a_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beginning = int(datetime(2025, 5, 5, tzinfo=UTC).timestamp() * 1000)
    record = _case("old", beginning)
    matcher = PairMatcher([pipeline.ticket_from_record(record)])
    index = pipeline.ComplaintIndex([record], matcher, {"char": PairThresholds(0.0, 0.0)})
    monkeypatch.setattr(
        pipeline,
        "predict_taxonomy",
        lambda *args, **kwargs: Classification(label=LABEL, top_label=LABEL, confidence=0.94),
    )
    result = pipeline.analyze_complaint("handpump lever stuck", index=index)
    assert result.history_status == "location_required"
    assert result.nearest[0].complaint_id == "old"
    assert result.suggested_link is None


def test_pair_scoring_blocks_conflicting_issue_hints_and_future_tickets() -> None:
    epoch = 1_746_403_200_000
    first = replace(pipeline.ticket_from_record(_case("old", epoch)), issue_hint="low_yield")
    last = replace(
        pipeline.ticket_from_record(_case("new", epoch + 1_800_000)),
        issue_hint="mechanical_failure",
    )
    matcher = PairMatcher([first, last])
    assert matcher.score("old", "new") is None
    assert matcher.score_query(last) == []
    assert matcher.score_query(replace(last, issue_hint="low_yield"))[0].earlier_id == "old"
