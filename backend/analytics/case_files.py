"""Assemble auditable hotspot cases from observational analytics."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain

from backend.nlp.evidence import SummaryFacts, extract_cause_evidence, summarize_evidence

from .causes import (
    DEFAULT_TEMPERATURE,
    CauseFinding,
    EvidenceBundle,
    build_evidence_bundle,
    rank_causes,
)
from .hotspots import Hotspot
from .interventions import Recommendation, rank_interventions


@dataclass(frozen=True, slots=True)
class CaseFile:
    hotspot: Hotspot
    summary: str
    evidence: EvidenceBundle
    likely_causes: tuple[CauseFinding, ...]
    recommendations: tuple[Recommendation, ...]


def collect_case_evidence(
    rows: list[dict], hotspots: tuple[Hotspot, ...]
) -> dict[str, EvidenceBundle]:
    weekly = defaultdict(list)
    peers = defaultdict(list)
    for row in rows:
        weekly[row["service"], row["location_key"], row["week"]].append(row)
        peers[row["district"], row["service"], row["week"]].append(row)
    bundles = {}
    for hotspot in hotspots:
        weeks = range(hotspot.start_week, hotspot.end_week + 1)
        active = list(
            chain.from_iterable(
                weekly.get((hotspot.service, hotspot.location_key, week), ()) for week in weeks
            )
        )
        reference = [
            row
            for week in weeks
            for row in peers.get((hotspot.district, hotspot.service, week), ())
            if row["location_key"] != hotspot.location_key
        ]
        bundles[hotspot.id] = build_evidence_bundle(
            active, peer_rows=reference, peer_gap=hotspot.peer_gap
        )
    return bundles


def make_case_files(
    hotspots: tuple[Hotspot, ...],
    bundles: dict[str, EvidenceBundle],
    *,
    temperature: float = DEFAULT_TEMPERATURE,
) -> tuple[CaseFile, ...]:
    cases = []
    for hotspot in hotspots:
        evidence = bundles[hotspot.id]
        causes = rank_causes(evidence, temperature=temperature)
        recommendations = rank_interventions(
            ((finding.cause_code, finding.confidence) for finding in causes), hotspot.severity
        )
        summary = summarize_evidence(
            SummaryFacts(
                hotspot.complaint_count,
                hotspot.service,
                hotspot.location_key,
                hotspot.end_week - hotspot.start_week + 1,
                reopened_count=hotspot.reopen_count,
            )
        )
        cases.append(CaseFile(hotspot, summary, evidence, causes, recommendations))
    return tuple(cases)


def explained_ids(rows: list[dict], cases: tuple[CaseFile, ...], since_week: int) -> set[str]:
    """Exclude complaints with their own textual evidence for an established hotspot cause."""
    scopes = {
        (case.hotspot.service, case.hotspot.location_key): case
        for case in cases
        if case.hotspot.end_week >= since_week and case.likely_causes[0].score >= 0.30
    }
    explained = set()
    for row in rows:
        if row["week"] < since_week:
            continue
        case = scopes.get((row["service"], row["location_key"]))
        if case is None or not case.hotspot.start_week <= row["week"] <= case.hotspot.end_week:
            continue
        cause_code = case.likely_causes[0].cause_code
        if any(
            evidence.cause_code == cause_code
            for evidence in extract_cause_evidence(
                row["text_redacted"], row["closure_remark_redacted"]
            )
        ):
            explained.add(row["id"])
    return explained
