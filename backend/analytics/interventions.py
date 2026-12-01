"""Rank a local intervention library using likely causes and operating effort."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path

import yaml

from backend.nlp.evidence import CAUSES_PATH

LIBRARY_PATH = Path(__file__).with_name("interventions.yaml")
EFFORT_FEASIBILITY = {"low": 1.0, "medium": 0.78, "high": 0.56}
STANDARD_NOTE = "verify against department service standards"


@dataclass(frozen=True, slots=True)
class Intervention:
    code: str
    title: str
    cause_codes: tuple[str, ...]
    steps: tuple[str, ...]
    owner_role: str
    effort: str
    success_indicator: str
    standard_ref_note: str


@dataclass(frozen=True, slots=True)
class Recommendation:
    intervention: Intervention
    likely_cause: str
    cause_confidence: float
    severity: float
    feasibility: float
    rank_score: float


@lru_cache(maxsize=3)
def load_interventions(path: Path = LIBRARY_PATH) -> tuple[Intervention, ...]:
    items = yaml.safe_load(path.read_text(encoding="utf-8"))
    known = set(yaml.safe_load(CAUSES_PATH.read_text(encoding="utf-8")))
    codes = set()
    covered = set()
    library = []
    for row in items:
        entry = Intervention(
            **{**row, "cause_codes": tuple(row["cause_codes"]), "steps": tuple(row["steps"])}
        )
        if (
            entry.code in codes
            or not entry.cause_codes
            or not set(entry.cause_codes) <= known
            or not entry.steps
            or entry.effort not in EFFORT_FEASIBILITY
            or entry.standard_ref_note != STANDARD_NOTE
            or not all(
                isinstance(text, str) and text.strip()
                for text in (
                    entry.code,
                    entry.title,
                    entry.owner_role,
                    entry.success_indicator,
                    *entry.steps,
                )
            )
        ):
            raise ValueError(f"Invalid intervention definition for {entry.code}.")
        library.append(entry)
        codes.add(entry.code)
        covered.update(entry.cause_codes)
    if covered != known:
        raise ValueError("The intervention library must cover all configured cause categories.")
    return tuple(library)


def rank_interventions(
    causes: Iterable[tuple[str, float]],
    severity: float,
    *,
    library: Iterable[Intervention] | None = None,
    limit: int = 5,
) -> tuple[Recommendation, ...]:
    if not isfinite(severity) or not 0 <= severity <= 1 or limit < 0:
        raise ValueError("Severity must be between 0 and 1 and the limit must be nonnegative.")
    ranked_causes = sorted(causes, key=lambda case: (-case[1], case[0]))
    if any(not isfinite(confidence) or not 0 <= confidence <= 1 for _, confidence in ranked_causes):
        raise ValueError("Cause confidence must be between 0 and 1.")
    entries = load_interventions() if library is None else library
    candidates = []
    for intervention in entries:
        match = next((case for case in ranked_causes if case[0] in intervention.cause_codes), None)
        if match is None:
            continue
        cause, confidence = match
        feasibility = EFFORT_FEASIBILITY[intervention.effort]
        candidates.append(
            Recommendation(
                intervention,
                cause,
                confidence,
                severity,
                feasibility,
                confidence * severity * feasibility,
            )
        )
    return tuple(
        sorted(candidates, key=lambda item: (-item.rank_score, item.intervention.code))[:limit]
    )
