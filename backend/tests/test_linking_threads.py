"""Incident linking regression cases with deliberately small histories."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from backend.nlp.threads import (
    LabeledPair,
    PairMatcher,
    PairThresholds,
    Ticket,
    evaluate_pairs,
    fit_thresholds,
)

ORIGIN = datetime(2025, 9, 8, tzinfo=UTC)
PUMP = "hndpmp lvr stck nd brkn"


def _time(hours: float) -> datetime:
    return ORIGIN + timedelta(hours=hours)


def _ticket(
    complaint_id: str,
    hours: float,
    *,
    key: str = PUMP,
    service: str = "handpump",
    cell: str = "gwl-car-03",
    block: str = "gwl-car",
    first_close: float | None = None,
    close: float | None = None,
    reopen: float | None = None,
) -> Ticket:
    return Ticket(
        complaint_id,
        service,
        block,
        cell,
        _time(hours),
        key,
        _time(first_close) if first_close is not None else None,
        _time(close) if close is not None else None,
        _time(reopen) if reopen is not None else None,
        reopen is not None,
    )


def test_scores_use_open_report_or_effective_closure_at_arrival() -> None:
    matcher = PairMatcher(
        [
            _ticket("first", 0, first_close=12, close=84, reopen=60),
            _ticket("duplicate", 6),
            _ticket("at-first-close", 12),
            _ticket("during-reopen", 60),
            _ticket("after-reclose", 96),
        ],
        np.asarray([[2.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
    )
    duplicate = matcher.score("first", "duplicate")
    assert duplicate.kind == "duplicate"
    assert duplicate.elapsed_hours == 6
    assert duplicate.closed_gap_hours is None
    assert duplicate.embedding_similarity == pytest.approx(1)
    assert matcher.score("first", "at-first-close").kind == "repeat"
    assert matcher.score("first", "during-reopen") is None
    repeat = matcher.score("first", "after-reclose")
    assert repeat.kind == "repeat"
    assert repeat.closed_gap_hours == 12
    assert repeat.elapsed_hours == 96
    assert repeat.embedding_similarity == pytest.approx(0)


def test_cell_and_service_blocking_and_closure_window() -> None:
    matcher = PairMatcher(
        [
            _ticket("old", 0, close=960),  # Legacy record, closed 40 days after receipt.
            _ticket("excluded-cell", 970, cell="gwl-car-04"),
            _ticket("excluded-service", 970, service="tankers"),
            _ticket("repeat", 980),
            _ticket("stale", 1010),
            _ticket("block-only-one", 0, cell=""),
            _ticket("block-only-two", 2, cell=""),
            _ticket("no-location", 2, cell="", block=""),
        ],
        duplicate_days=1,
        repeat_days=2,
    )
    assert matcher.score("old", "repeat").kind == "repeat"
    assert matcher.score("old", "stale") is None
    assert matcher.score("old", "excluded-cell") is None
    assert matcher.score("old", "excluded-service") is None
    assert matcher.score("block-only-one", "block-only-two").kind == "duplicate"
    assert matcher.score("block-only-one", "no-location") is None
    pairs = {(candidate.earlier_id, candidate.later_id) for candidate in matcher.score_candidates()}
    assert ("old", "repeat") in pairs
    assert ("old", "stale") not in pairs


def test_threads_do_not_merge_through_a_later_open_copy() -> None:
    matcher = PairMatcher(
        [_ticket("third", 30), _ticket("first", 0, first_close=12), _ticket("copy", 6)]
    )
    assert matcher.score("copy", "third").kind == "duplicate"
    result = matcher.link(PairThresholds(0.1, None))
    assert result.duplicate_threads[0].complaint_ids == ("first", "copy")
    assert "third" not in result.duplicate_thread_by_ticket
    assert len(result.links) == 1


def test_repeat_chains_coordinate_duplicate_members_and_explicit_reopenings() -> None:
    matcher = PairMatcher(
        [
            _ticket("first", 0, first_close=12),
            _ticket("copy", 1),
            _ticket("second", 72, first_close=78, reopen=96),
            _ticket("different", 72, cell="gwl-car-99", first_close=78, reopen=96),
        ]
    )
    result = matcher.link(PairThresholds(0.5, 0.5))
    assert result.duplicate_thread_by_ticket == {"first": "DUP-first", "copy": "DUP-first"}
    assert [(edge.earlier_id, edge.later_id, edge.kind) for edge in result.links] == [
        ("first", "copy", "duplicate"),
        ("first", "second", "repeat"),
    ]
    main, reopened = result.repeat_chains
    assert main.incident_ids == ("first", "second")
    assert main.complaint_ids == ("first", "copy", "second")
    assert main.inter_arrival_hours == (72, 24)
    assert [event.kind for event in main.events] == ["repeat", "reopen"]
    assert [event.closed_gap_hours for event in main.events] == [60, 18]
    assert reopened.id == "REP-different"
    assert reopened.inter_arrival_hours == (24,)
    assert result.repeat_chain_by_ticket["copy"] == main.id


def test_development_cutoffs_and_held_pair_precision_recall() -> None:
    matcher = PairMatcher(
        [
            _ticket("root", 0, first_close=12),
            _ticket("dev-dup", 6),
            _ticket("dev-neg", 6, key="wtr stn frth"),
            _ticket("dev-repeat", 24),
            _ticket("dev-unrelated", 24, key="wtr stn frth"),
            _ticket("held-repeat", 25),
            _ticket("held-unrelated", 25, key="wtr stn frth"),
            _ticket("held-blocked", 25, cell="gwl-car-04"),
        ]
    )
    thresholds = fit_thresholds(
        matcher,
        [
            LabeledPair("root", "dev-dup", "duplicate"),
            LabeledPair("root", "dev-neg", "independent"),
            LabeledPair("root", "dev-repeat", "repeat"),
            LabeledPair("root", "dev-unrelated", "independent"),
        ],
    )
    assert thresholds.duplicate is not None and thresholds.repeat is not None
    # Freeze the dev cutoff. A slightly later recurrence receives a slightly lower score.
    results = evaluate_pairs(
        matcher,
        [
            LabeledPair("root", "held-repeat", "repeat"),
            LabeledPair("root", "held-unrelated", "independent"),
            LabeledPair("root", "held-blocked", "repeat"),
        ],
        thresholds,
    )
    assert results["repeat"]["support"] == 2
    assert results["repeat"]["false_negative"] == 2
    assert results["repeat"]["false_positive"] == 0


def test_reuses_character_matrix_and_scores_live_earlier_candidates() -> None:
    past = [_ticket("prior", 0, first_close=12), _ticket("future", 99)]
    embeddings = np.asarray([[2, 0], [2, 0]], dtype=np.float32)
    matrix = PairMatcher.transform_keys(ticket.phonetic_key for ticket in past)
    matcher = PairMatcher(past, embeddings, char_vectors=matrix)
    matches = matcher.score_query(
        _ticket("incoming", 24, key=PUMP + " [PHONE]"), np.asarray([5, 0])
    )
    assert matcher.char_vectors is matrix
    assert len(matches) == 1
    assert matches[0].earlier_id == "prior"
    assert matches[0].later_id == "incoming"
    assert matches[0].kind == "repeat"
    assert matches[0].char_similarity == pytest.approx(1)
    assert matches[0].embedding_similarity == pytest.approx(1)
