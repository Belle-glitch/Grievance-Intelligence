import pytest

from backend.analytics.closure_queue import DAY_MS, HOUR_MS, score_closures, summarize_queue
from backend.analytics.history import corroborated_repeat
from backend.analytics.interventions import STANDARD_NOTE, load_interventions, rank_interventions


def _ticket(complaint_id: str, **updates) -> dict:
    return {
        "id": complaint_id,
        "created_at": 0,
        "first_closed_at": 36 * HOUR_MS,
        "closed_at": 36 * HOUR_MS,
        "district": "Gwalior",
        "service": "handpump",
        "location_key": "GWALIOR-01",
        "match_method": "embedding_cosine",
        "semantic_match": 0.90,
        **updates,
    }


def test_review_exposes_each_score_component_and_first_closure() -> None:
    rapid = _ticket(
        "rapid",
        first_closed_at=HOUR_MS,
        closed_at=None,
        no_visit=True,
        generic_flag=True,
        reopened_at=HOUR_MS + 2 * DAY_MS,
        semantic_match=0.30,
    )
    open_case = _ticket("open", first_closed_at=None, closed_at=None)
    queue = score_closures([_ticket("routine"), rapid, open_case])
    assert [item.complaint_id for item in queue] == ["rapid", "routine"]
    reviewed = queue[0]
    assert reviewed.flagged
    assert reviewed.closed_at == HOUR_MS
    assert reviewed.days_to_reopen == 2
    assert all(value > 0 for value in reviewed.components.values())
    assert reviewed.score == pytest.approx(sum(reviewed.components.values()))
    assert 0 <= queue[1].score < reviewed.score <= 100


def test_review_ignores_future_window_and_aggregates_only_service_and_location() -> None:
    fast = _ticket("fast", related_report_at=36 * HOUR_MS + 3 * DAY_MS)
    slow = _ticket("slow", related_report_at=36 * HOUR_MS + 24 * DAY_MS)
    other = _ticket("other", location_key="GWALIOR-02")
    queue = score_closures([fast, slow, other], days=21)
    by_id = {item.complaint_id: item for item in queue}
    assert by_id["fast"].components["reopened_or_recomplained"] > 0
    assert by_id["slow"].components["reopened_or_recomplained"] == 0
    assert [(group.location_key, group.closures) for group in summarize_queue(queue)] == [
        ("GWALIOR-01", 2),
        ("GWALIOR-02", 1),
    ]


def test_analytics_requires_corroboration_for_advisory_phase_four_links() -> None:
    supported = {
        "kind": "repeat",
        "closed_gap_hours": 24.0,
        "embedding_similarity": 0.93,
        "char_similarity": 0.83,
        "score": 0.89,
    }
    assert corroborated_repeat(supported)
    assert corroborated_repeat({**supported, "embedding_similarity": None})
    assert not corroborated_repeat({**supported, "kind": "duplicate"})
    assert not corroborated_repeat({**supported, "closed_gap_hours": 600})
    assert not corroborated_repeat({**supported, "char_similarity": 0.45})
    assert not corroborated_repeat(
        {**supported, "embedding_similarity": None, "char_similarity": 0.75}
    )


def test_intervention_ranking_matches_the_declared_product_and_deduplicates() -> None:
    library = load_interventions()
    assert len(library) == len({item.code for item in library}) == 20
    assert all(item.standard_ref_note == STANDARD_NOTE for item in library)
    findings = [("TEMPORARY_FIX_NOT_PERMANENT", 0.3), ("PARTS_MATERIAL_SHORTAGE", 0.6)]
    results = rank_interventions(findings, 0.8, library=library, limit=20)
    assert results[0].intervention.code == "PARTS_COUNT"
    assert results[0].rank_score == pytest.approx(0.6 * 0.8 * 1.0)
    shared = [item for item in results if item.intervention.code == "PARTS_KIT"]
    assert len(shared) == 1
    assert shared[0].likely_cause == "PARTS_MATERIAL_SHORTAGE"
    assert all(
        item.rank_score == pytest.approx(item.cause_confidence * item.severity * item.feasibility)
        for item in results
    )
