"""Evaluate the selected prior link across all later tickets in a partition."""

from collections import Counter
from itertools import groupby
from pathlib import Path

from backend.eval.classification_data import csv_rows
from backend.nlp.threads import LabeledPair, PairMatcher, PairScore, PairThresholds


def gold_links(corpus: Path) -> dict[str, LabeledPair]:
    truth = {}
    for row in csv_rows(corpus / "duplicate_pairs.csv"):
        if row["relation"] in {"duplicate", "repeat"}:
            earlier = row["complaint_id_a"]
            later = row["complaint_id_b"]
            truth[later] = LabeledPair(earlier, later, row["relation"])
    return truth


def _correct(
    pair: PairScore, expected: LabeledPair | None, incident_by_ticket: dict[str, str]
) -> bool:
    return bool(
        expected
        and expected.relation == pair.kind
        and incident_by_ticket[expected.earlier_id] == incident_by_ticket[pair.earlier_id]
    )


def _rank(pair: PairScore) -> tuple[float, float, str]:
    return -pair.score, pair.elapsed_hours, pair.earlier_id


def _strict_cutoff(
    candidates: list[PairScore],
    truth: dict[str, LabeledPair],
    incidents: dict[str, str],
    kind: str,
    minimum: float | None,
) -> float | None:
    if minimum is None:
        return None
    possible = sorted(
        (pair for pair in candidates if pair.kind == kind and pair.score >= minimum), key=_rank
    )
    support = sum(expected.relation == kind for expected in truth.values())
    best = (0.0, 0.0, minimum)
    flagged = hit = 0
    for score, pairs in groupby(possible, key=lambda pair: pair.score):
        for pair in pairs:
            flagged += 1
            hit += _correct(pair, truth.get(pair.later_id), incidents)
        if hit:
            best = max(best, (2 * hit / (flagged + support), hit / flagged, score))
    return best[2] if best[0] else None


def calibrate_archive(
    matcher: PairMatcher,
    rows: list[dict],
    truth: dict[str, LabeledPair],
    pair_thresholds: PairThresholds,
) -> tuple[PairThresholds, int]:
    """Fit stricter cutoffs against best development candidates and unlinked tickets."""
    usable_history = {row["id"] for row in rows if row["split"] in {"train", "dev"}}
    development = {
        row["id"]
        for row in rows
        if row["split"] == "dev"
        and (row["id"] not in truth or truth[row["id"]].earlier_id in usable_history)
    }
    dev_truth = {key: truth[key] for key in development if key in truth}
    incidents = {row["id"]: row["incident_id"] for row in rows}
    best = {}
    for candidate in matcher.score_candidates(later_ids=development, earlier_ids=usable_history):
        key = candidate.later_id, candidate.kind
        if key not in best or _rank(candidate) < _rank(best[key]):
            best[key] = candidate
    candidates = list(best.values())
    return PairThresholds(
        _strict_cutoff(candidates, dev_truth, incidents, "duplicate", pair_thresholds.duplicate),
        _strict_cutoff(candidates, dev_truth, incidents, "repeat", pair_thresholds.repeat),
    ), len(development)


def evaluate_retrieval(
    links: tuple[PairScore, ...], rows: list[dict], truth: dict[str, LabeledPair]
) -> dict:
    eligible = {row["id"] for row in rows if row["split"] == "test"}
    incidents = {row["id"]: row["incident_id"] for row in rows}
    support = Counter(value.relation for key, value in truth.items() if key in eligible)
    flagged = Counter()
    matching = Counter()
    relation_matches = Counter()
    for pair in links:
        if pair.later_id not in eligible:
            continue
        flagged[pair.kind] += 1
        expected = truth.get(pair.later_id)
        relation_matches[pair.kind] += bool(expected and expected.relation == pair.kind)
        matching[pair.kind] += _correct(pair, expected, incidents)
    return {
        relation: {
            "incoming_test_rows": len(eligible),
            "support": support[relation],
            "predicted": flagged[relation],
            "true_positive": matching[relation],
            "relation_matches": relation_matches[relation],
            "precision": matching[relation] / flagged[relation] if flagged[relation] else 0.0,
            "recall": matching[relation] / support[relation] if support[relation] else 0.0,
        }
        for relation in ("duplicate", "repeat")
    }
