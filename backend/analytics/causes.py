"""Rank likely hotspot causes with traceable text and lifecycle evidence."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import exp, isfinite, log
from statistics import median

from backend.nlp.evidence import EvidenceSpan, extract_cause_evidence

_HOUR_MS = 3_600_000
_IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_TEMPERATURE = 0.14

_CAUSES = {
    "PARTS_MATERIAL_SHORTAGE": (
        "Parts or material shortage",
        "Stock issue and installation records for the cited repairs would lower this finding.",
        {"repeat_rate": 0.08, "reopen_rate": 0.06, "peer_gap": 0.04},
    ),
    "STAFF_VACANCY_NO_VISIT": (
        "Staff vacancy or missed field visit",
        "A filled duty roster and verified visits for the cited tickets would lower this finding.",
        {"slow_first_response": 0.12, "no_visit": 0.04, "peer_gap": 0.02},
    ),
    "TEMPORARY_FIX_NOT_PERMANENT": (
        "Temporary repair",
        "Inspection confirming a permanent repair on the recurring stretch would lower this finding.",
        {"reopen_delay": 0.09, "reopen_rate": 0.06, "peer_gap": 0.03},
    ),
    "CONTRACTOR_PAYMENT_DELAY": (
        "Contractor or payment delay",
        "Paid invoices and verified work milestones for the reported period would lower this finding.",
        {"slow_closures": 0.10, "slow_first_response": 0.06, "peer_gap": 0.02},
    ),
    "ROUTING_JURISDICTION_PINGPONG": (
        "Repeated routing or jurisdiction transfers",
        "Assignment records showing direct ownership and prompt handoff would lower this finding.",
        {"high_transfer_count": 0.14, "slow_first_response": 0.02, "peer_gap": 0.02},
    ),
    "INFRA_AGEING_CAPACITY": (
        "Ageing infrastructure or capacity limits",
        "Pressure and flow measurements that meet peak evening demand would lower this finding.",
        {"summer_evenings": 0.11, "repeat_rate": 0.05, "peer_gap": 0.02},
    ),
    "CLOSURE_WITHOUT_VERIFICATION": (
        "Closure without verification",
        "Field checks or resident confirmation recorded before closure would lower this finding.",
        {
            "fast_closures": 0.07,
            "generic_remarks": 0.05,
            "reopen_rate": 0.03,
            "no_visit": 0.02,
            "peer_gap": 0.01,
        },
    ),
    "CITIZEN_COMMUNICATION_GAP": (
        "Resident communication gap",
        "Evidence that affected residents received the updated schedule would lower this finding.",
        {
            "repeat_rate": 0.05,
            "peer_gap": 0.06,
            "remark_complaint_gap": 0.04,
            "slow_first_response": 0.03,
        },
    ),
}
CAUSE_CODES = tuple(_CAUSES)
_TEXT_WEIGHTS = {
    "complaint_lexicon_rate": 0.52,
    "closure_lexicon_rate": 0.13,
    "prototype_similarity": 0.17,
}


@dataclass(frozen=True, slots=True)
class CauseExample:
    complaint_id: str
    span: EvidenceSpan
    source_text: str


@dataclass(frozen=True, slots=True)
class TextEvidence:
    complaint_lexicon_hits: int
    closure_lexicon_hits: int
    prototype_similarity: float
    examples: tuple[CauseExample, ...]


@dataclass(frozen=True, slots=True)
class LifecycleEvidence:
    complaints: int
    closed_count: int
    response_count: int
    reopen_rate: float
    repeat_rate: float
    median_days_to_reopen: float | None
    median_first_response_hours: float | None
    peer_median_first_response_hours: float | None
    median_closure_hours: float | None
    peer_median_closure_hours: float | None
    fast_closure_rate: float
    fast_closure_threshold_hours: float
    mean_transfer_count: float
    high_transfer_rate: float
    generic_remark_rate: float
    no_visit_rate: float
    mean_remarks_gap: float
    summer_evening_share: float
    peer_summer_evening_share: float | None
    peer_repeat_rate: float | None
    peer_gap: float | None


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    lifecycle: LifecycleEvidence
    sampled_complaints: int
    sampled_remarks: int
    cause_text: dict[str, TextEvidence]


@dataclass(frozen=True, slots=True)
class CauseFactor:
    name: str
    observed: float | None
    reference: float | None
    normalized: float
    weight: float
    contribution: float


@dataclass(frozen=True, slots=True)
class CauseFinding:
    cause_code: str
    label: str
    status: str
    score: float
    confidence: float
    factors: tuple[CauseFactor, ...]
    what_would_change: str


def _rate(count: float, total: int) -> float:
    return count / total if total else 0.0


def _clip(value: float) -> float:
    return min(1.0, max(0.0, value))


def _hours(start: int | None, end: int | None) -> float | None:
    if start is None or end is None or end < start:
        return None
    return (end - start) / _HOUR_MS


def _initial_closure(row: Mapping) -> int | None:
    first = row.get("first_closed_at")
    if first is not None or row.get("reopened_at") is not None:
        return first
    return row.get("closed_at")


def _summer_evening_share(rows: Sequence[Mapping]) -> float | None:
    times = [datetime.fromtimestamp(row["created_at"] / 1000, _IST) for row in rows]
    if not times:
        return None
    return _rate(sum(4 <= date.month <= 6 and 17 <= date.hour < 22 for date in times), len(times))


def _response_times(rows: Sequence[Mapping]) -> list[float]:
    return [
        hours
        for row in rows
        if (hours := _hours(row["created_at"], row.get("first_response_at"))) is not None
    ]


def _closure_times(rows: Sequence[Mapping]) -> list[float]:
    return [
        hours
        for row in rows
        if (hours := _hours(row["created_at"], _initial_closure(row))) is not None
    ]


def _lifecycle_evidence(
    rows: Sequence[Mapping], peer_rows: Sequence[Mapping], peer_gap: float | None
) -> LifecycleEvidence:
    responses = _response_times(rows)
    closures = _closure_times(rows)
    peer_responses = _response_times(peer_rows)
    peer_closures = sorted(_closure_times(peer_rows))
    reopen_hours = [
        hours
        for row in rows
        if (hours := _hours(_initial_closure(row), row.get("reopened_at"))) is not None
    ]
    remark_rows = [row for row in rows if row.get("closure_remark_redacted")]
    matches = [
        row["semantic_match"] for row in remark_rows if row.get("semantic_match") is not None
    ]
    transfers = [int(row.get("transfer_count") or 0) for row in rows]
    # The shortest peer decile marks local closure-speed anomalies. The fixed
    # threshold applies when the configured period has too little peer data.
    short_cutoff = (
        max(2.0, peer_closures[(len(peer_closures) - 1) // 10]) if len(peer_closures) >= 10 else 2.0
    )
    peer_repeat_rate = _rate(sum(bool(row.get("repeated")) for row in peer_rows), len(peer_rows))
    return LifecycleEvidence(
        complaints=len(rows),
        closed_count=len(closures),
        response_count=len(responses),
        reopen_rate=_rate(sum(bool(row.get("reopened_flag")) for row in rows), len(rows)),
        repeat_rate=_rate(sum(bool(row.get("repeated")) for row in rows), len(rows)),
        median_days_to_reopen=median(reopen_hours) / 24 if reopen_hours else None,
        median_first_response_hours=median(responses) if responses else None,
        peer_median_first_response_hours=median(peer_responses) if peer_responses else None,
        median_closure_hours=median(closures) if closures else None,
        peer_median_closure_hours=median(peer_closures) if peer_closures else None,
        fast_closure_rate=_rate(sum(value <= short_cutoff for value in closures), len(closures)),
        fast_closure_threshold_hours=short_cutoff,
        mean_transfer_count=_rate(sum(transfers), len(transfers)),
        high_transfer_rate=_rate(sum(value >= 3 for value in transfers), len(transfers)),
        generic_remark_rate=_rate(
            sum(bool(row.get("generic_flag")) for row in remark_rows), len(remark_rows)
        ),
        no_visit_rate=_rate(sum(bool(row.get("no_visit")) for row in rows), len(rows)),
        mean_remarks_gap=_rate(sum(1 - _clip(value) for value in matches), len(matches)),
        summer_evening_share=_summer_evening_share(rows) or 0.0,
        peer_summer_evening_share=_summer_evening_share(peer_rows),
        peer_repeat_rate=peer_repeat_rate if peer_rows else None,
        peer_gap=peer_gap,
    )


def _evidence_sample(rows: Sequence[Mapping], sample_size: int) -> list[Mapping]:
    chronological = sorted(rows, key=lambda row: (row["created_at"], row["id"]))
    if len(chronological) <= sample_size:
        return chronological
    return [
        chronological[(2 * index + 1) * len(chronological) // (2 * sample_size)]
        for index in range(sample_size)
    ]


def _text_evidence(sample: Sequence[Mapping]) -> dict[str, TextEvidence]:
    complaint_hits: dict[str, int] = defaultdict(int)
    remark_hits: dict[str, int] = defaultdict(int)
    similarity: dict[str, float] = defaultdict(float)
    examples: dict[tuple[str, str], list[CauseExample]] = defaultdict(list)
    for row in sample:
        text, remark = row.get("text_redacted") or "", row.get("closure_remark_redacted") or ""
        for evidence in extract_cause_evidence(text, remark):
            code = evidence.cause_code
            lexical_sources = {
                span.source for span in evidence.spans if span.match_type == "lexicon"
            }
            complaint_hits[code] += "complaint" in lexical_sources
            remark_hits[code] += "closure_remark" in lexical_sources
            similarity[code] += evidence.prototype_similarity
            for span in evidence.spans:
                group = examples[code, span.source]
                source = text if span.source == "complaint" else remark
                if all(item.span.text.casefold() != span.text.casefold() for item in group):
                    group.append(CauseExample(row["id"], span, source))
    result = {}
    for code in CAUSE_CODES:
        selected = []
        for source in ("complaint", "closure_remark"):
            group = sorted(
                examples[code, source], key=lambda item: item.span.match_type != "lexicon"
            )
            selected.extend(group[:2])
        result[code] = TextEvidence(
            complaint_hits[code],
            remark_hits[code],
            _rate(similarity[code], len(sample)),
            tuple(selected),
        )
    return result


def build_evidence_bundle(
    rows: Sequence[Mapping],
    *,
    peer_rows: Sequence[Mapping] = (),
    peer_gap: float | None = None,
    sample_size: int = 120,
) -> EvidenceBundle:
    """Build evidence from a hotspot's redacted rows and district/service peers."""
    if sample_size < 1:
        raise ValueError("Cause evidence sample size must be positive.")
    if peer_gap is not None and not isfinite(peer_gap):
        raise ValueError("The cause evidence peer gap must be finite.")
    sample = _evidence_sample(rows, sample_size)
    return EvidenceBundle(
        _lifecycle_evidence(rows, peer_rows, peer_gap),
        len(sample),
        sum(bool(row.get("closure_remark_redacted")) for row in sample),
        _text_evidence(sample),
    )


def _structured_factors(
    evidence: LifecycleEvidence,
) -> dict[str, tuple[float | None, float | None, float]]:
    reopens = _clip((evidence.reopen_rate - 0.10) / 0.55)
    reopen_delay = evidence.median_days_to_reopen
    response = evidence.median_first_response_hours
    peer_response = evidence.peer_median_first_response_hours or 48.0
    closure = evidence.median_closure_hours
    peer_closure = evidence.peer_median_closure_hours or 100.0
    peer_summer = evidence.peer_summer_evening_share or 0.0
    repeats = evidence.peer_repeat_rate if evidence.peer_repeat_rate is not None else 0.12
    return {
        "reopen_rate": (evidence.reopen_rate, 0.10, reopens),
        "repeat_rate": (
            evidence.repeat_rate,
            repeats,
            _clip((evidence.repeat_rate - repeats) / 0.5),
        ),
        "reopen_delay": (
            reopen_delay,
            17.5,
            reopens * _clip(1 - abs(reopen_delay - 17.5) / 12.5)
            if reopen_delay is not None
            else 0.0,
        ),
        "slow_first_response": (
            response,
            peer_response,
            _clip((response - peer_response) / 96) if response is not None else 0.0,
        ),
        "slow_closures": (
            closure,
            peer_closure,
            _clip((closure - peer_closure) / 120) if closure is not None else 0.0,
        ),
        "fast_closures": (
            evidence.fast_closure_rate,
            0.10,
            _clip((evidence.fast_closure_rate - 0.10) / 0.75),
        ),
        "high_transfer_count": (
            evidence.high_transfer_rate,
            0.05,
            _clip((evidence.high_transfer_rate - 0.05) / 0.7),
        ),
        "generic_remarks": (evidence.generic_remark_rate, None, evidence.generic_remark_rate),
        "no_visit": (evidence.no_visit_rate, None, evidence.no_visit_rate),
        "remark_complaint_gap": (evidence.mean_remarks_gap, None, evidence.mean_remarks_gap),
        "summer_evenings": (
            evidence.summer_evening_share,
            peer_summer,
            _clip((evidence.summer_evening_share - peer_summer) / 0.5),
        ),
        "peer_gap": (evidence.peer_gap, 0.0, _clip((evidence.peer_gap or 0.0) / 4.0)),
    }


def _cause_factors(bundle: EvidenceBundle) -> dict[str, tuple[CauseFactor, ...]]:
    structured = _structured_factors(bundle.lifecycle)
    results = {}
    for code, (_, _, weights) in _CAUSES.items():
        text = bundle.cause_text[code]
        values = {
            "complaint_lexicon_rate": _rate(text.complaint_lexicon_hits, bundle.sampled_complaints),
            "closure_lexicon_rate": _rate(text.closure_lexicon_hits, bundle.sampled_remarks),
            "prototype_similarity": text.prototype_similarity,
        }
        factors = [
            CauseFactor(name, values[name], None, values[name], weight, values[name] * weight)
            for name, weight in _TEXT_WEIGHTS.items()
        ]
        for name, weight in weights.items():
            observed, reference, normalized = structured[name]
            factors.append(
                CauseFactor(name, observed, reference, normalized, weight, normalized * weight)
            )
        results[code] = tuple(sorted(factors, key=lambda item: (-item.contribution, item.name)))
    return results


def _scores(factors: Mapping[str, Sequence[CauseFactor]]) -> dict[str, float]:
    return {code: sum(factor.contribution for factor in inputs) for code, inputs in factors.items()}


def _support(bundle: EvidenceBundle, factors: Mapping[str, Sequence[CauseFactor]]) -> float:
    strongest = max(
        factor.normalized
        for group in factors.values()
        for factor in group
        if factor.name in _TEXT_WEIGHTS
    )
    return _clip(bundle.sampled_complaints / 20) * (0.30 + 0.70 * _clip(strongest / 0.20))


def _probabilities(
    scores: Mapping[str, float], support: float, temperature: float
) -> dict[str, float]:
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("The cause calibration temperature must be positive and finite.")
    peak = max(scores.values())
    values = {code: exp((score - peak) / temperature) for code, score in scores.items()}
    total = sum(values.values())
    prior = (1 - support) / len(scores)
    return {code: prior + support * value / total for code, value in values.items()}


def cause_probabilities(
    bundle: EvidenceBundle, temperature: float = DEFAULT_TEMPERATURE
) -> dict[str, float]:
    """Return a distribution over candidate causes for calibration evaluation."""
    factors = _cause_factors(bundle)
    return _probabilities(_scores(factors), _support(bundle, factors), temperature)


def fit_cause_temperature(examples: Sequence[tuple[EvidenceBundle, str]]) -> float:
    """Select a temperature by log loss on caller-supplied development labels."""
    if not examples:
        return DEFAULT_TEMPERATURE
    observations = []
    for bundle, label in examples:
        if label not in _CAUSES:
            raise ValueError(f"Unknown cause label: {label}.")
        factors = _cause_factors(bundle)
        observations.append((_scores(factors), _support(bundle, factors), label))

    def loss(temperature: float) -> tuple[float, float]:
        value = -sum(
            log(_probabilities(scores, support, temperature)[label])
            for scores, support, label in observations
        )
        return value, abs(temperature - DEFAULT_TEMPERATURE)

    return min((step / 100 for step in range(6, 41)), key=loss)


def rank_causes(
    bundle: EvidenceBundle, *, temperature: float = DEFAULT_TEMPERATURE, limit: int = 2
) -> tuple[CauseFinding, ...]:
    """Rank candidate explanations with calibrated confidence and factor contributions."""
    if limit < 0:
        raise ValueError("The cause result limit must be nonnegative.")
    factors = _cause_factors(bundle)
    scores = _scores(factors)
    distribution = _probabilities(scores, _support(bundle, factors), temperature)
    ranking = sorted(scores, key=lambda code: (-scores[code], code))
    return tuple(
        CauseFinding(
            code,
            _CAUSES[code][0],
            "likely",
            scores[code],
            distribution[code],
            factors[code],
            _CAUSES[code][1],
        )
        for code in ranking[:limit]
    )
