"""Score recorded closures from observable ticket events and redacted remarks."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from statistics import median

from backend.nlp.evidence import extract_cause_evidence

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
WEIGHTS = {
    "closure_speed_anomaly": 20.0,
    "generic_remark": 25.0,
    "remark_complaint_gap": 15.0,
    "reopened_or_recomplained": 25.0,
    "no_visit": 15.0,
}


@dataclass(frozen=True, slots=True)
class ReviewItem:
    complaint_id: str
    service: str
    location_key: str
    closed_at: int
    score: float
    flagged: bool
    components: dict[str, float]
    closure_hours: float
    peer_closure_median_hours: float
    remark_match: float | None
    match_method: str | None
    days_to_reopen: float | None
    days_to_related_report: float | None


@dataclass(frozen=True, slots=True)
class ReviewSummary:
    service: str
    location_key: str
    closures: int
    flagged: int
    flagged_rate: float
    average_score: float


@lru_cache(maxsize=1024)
def no_visit_indicator(remark: str) -> bool:
    """Reuse the multilingual staff and visit evidence on the sanitized remark."""
    return any(
        cause.cause_code == "STAFF_VACANCY_NO_VISIT" for cause in extract_cause_evidence("", remark)
    )


def _elapsed(start: int, end: int | None, unit: int) -> float | None:
    return (end - start) / unit if end is not None and end >= start else None


def _unit(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_closures(
    rows: Iterable[dict], *, days: int = 21, flag_score: float = 48.0
) -> tuple[ReviewItem, ...]:
    if days <= 0 or not 0 < flag_score <= 100:
        raise ValueError("Closure recurrence days and review threshold must be positive.")
    events = []
    district_hours = defaultdict(list)
    service_hours = defaultdict(list)
    for row in rows:
        closure = row.get("first_closed_at")
        if closure is None:
            closure = row.get("closed_at")
        hours = _elapsed(row["created_at"], closure, HOUR_MS)
        if hours is None:
            continue
        events.append((row, closure, hours))
        district_hours[row["service"], row["district"]].append(hours)
        service_hours[row["service"]].append(hours)
    references = {key: median(hours) for key, hours in service_hours.items()}
    local = {key: median(hours) for key, hours in district_hours.items() if len(hours) >= 12}
    queue = []
    for row, closure, hours in events:
        reference = local.get((row["service"], row["district"]), references[row["service"]])
        fast = _unit((1 - hours / reference) / 0.75) if reference > 0 else 0.0
        reopened = _elapsed(closure, row.get("reopened_at"), DAY_MS)
        related = _elapsed(closure, row.get("related_report_at"), DAY_MS)
        short_recurrence = (reopened is not None and reopened <= days) or (
            related is not None and related <= days
        )
        match = row.get("semantic_match")
        method = row.get("match_method")
        # Phonetic overlap and dense semantic similarity have different operating ranges.
        gap_reference = 0.28 if method == "phonetic_lexical" else 0.78
        gap = _unit((gap_reference - match) / gap_reference) if match is not None else 0.0
        factors = {
            "closure_speed_anomaly": fast,
            "generic_remark": bool(row.get("generic_flag")),
            "remark_complaint_gap": gap,
            "reopened_or_recomplained": short_recurrence,
            "no_visit": bool(row.get("no_visit")),
        }
        components = {key: round(weight * factors[key], 3) for key, weight in WEIGHTS.items()}
        score = round(sum(components.values()), 3)
        queue.append(
            ReviewItem(
                row["id"],
                row["service"],
                row["location_key"],
                closure,
                score,
                score >= flag_score,
                components,
                hours,
                reference,
                match,
                method,
                reopened,
                related,
            )
        )
    return tuple(sorted(queue, key=lambda item: (-item.score, item.complaint_id)))


def summarize_queue(queue: Iterable[ReviewItem]) -> tuple[ReviewSummary, ...]:
    groups = defaultdict(list)
    for item in queue:
        groups[item.service, item.location_key].append(item)
    result = []
    for (service, location), group in sorted(groups.items()):
        flagged = sum(item.flagged for item in group)
        result.append(
            ReviewSummary(
                service,
                location,
                len(group),
                flagged,
                flagged / len(group),
                sum(item.score for item in group) / len(group),
            )
        )
    return tuple(result)
