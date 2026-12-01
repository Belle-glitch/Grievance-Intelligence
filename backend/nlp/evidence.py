"""Find cause cues in sanitized text and summarize measured evidence."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from numbers import Integral
from pathlib import Path
from typing import Literal
from unicodedata import decimal

import numpy as np
import yaml
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .normalize import WORDS, normalize_text, normalize_unicode

CauseSource = Literal["complaint", "closure_remark"]
MatchType = Literal["lexicon", "prototype"]
CAUSES_PATH = Path(__file__).with_name("cause_evidence.yaml")
_CLAUSE = re.compile(r"[^.!?।॥;|\n]+")
_NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*|\d+(?:[.,]\d+)*")
_PROTOTYPE_MIN = 0.61
_PROTOTYPE_MARGIN = 0.10
_PROTOTYPE_SPAN_LIMIT = 220


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    """An exact, half-open Unicode offset into its sanitized source string."""

    source: CauseSource
    start: int
    end: int
    text: str
    match_type: MatchType


@dataclass(frozen=True, slots=True)
class CauseEvidence:
    cause_code: str
    spans: tuple[EvidenceSpan, ...]
    prototype_similarity: float


@dataclass(frozen=True, slots=True)
class _Clause:
    source: CauseSource
    start: int
    text: str


@dataclass(frozen=True, slots=True)
class _CauseIndex:
    codes: tuple[str, ...]
    aliases: dict[str, tuple[tuple[tuple[str, ...], str], ...]]
    vectorizer: TfidfVectorizer
    vectors: csr_matrix
    prototype_offsets: tuple[int, ...]


def _key(word: str) -> str:
    return normalize_unicode(word).casefold()


@cache
def _index() -> _CauseIndex:
    with CAUSES_PATH.open(encoding="utf-8") as source:
        lexicon = yaml.safe_load(source)
    aliases = defaultdict(list)
    prototypes = []
    offsets = []
    for code, entry in lexicon.items():
        offsets.append(len(prototypes))
        prototypes.extend(normalize_text(text) for text in entry["prototypes"])
        for phrases in entry["phrases"].values():
            for phrase in phrases:
                words = tuple(_key(word) for word in WORDS.findall(phrase))
                aliases[words[0]].append((words, code))
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
    vectors = vectorizer.fit_transform(prototypes).tocsr()
    return _CauseIndex(
        tuple(lexicon),
        {word: tuple(group) for word, group in aliases.items()},
        vectorizer,
        vectors,
        tuple(offsets),
    )


def _clauses(source: CauseSource, text: str) -> list[_Clause]:
    clauses = []
    for match in _CLAUSE.finditer(text):
        literal = match.group()
        trimmed = literal.strip()
        if trimmed:
            start = match.start() + len(literal) - len(literal.lstrip())
            clauses.append(_Clause(source, start, trimmed))
    return clauses


def _lexical_spans(index: _CauseIndex, clause: _Clause) -> dict[str, list[EvidenceSpan]]:
    tokens = list(WORDS.finditer(clause.text))
    words = tuple(_key(token.group()) for token in tokens)
    found = defaultdict(list)
    for start_token, word in enumerate(words):
        for phrase, code in index.aliases.get(word, ()):
            end_token = start_token + len(phrase)
            if words[start_token:end_token] == phrase:
                start = tokens[start_token].start()
                end = tokens[end_token - 1].end()
                found[code].append(
                    EvidenceSpan(
                        clause.source,
                        clause.start + start,
                        clause.start + end,
                        clause.text[start:end],
                        "lexicon",
                    )
                )

    for code, spans in found.items():
        non_overlapping: list[EvidenceSpan] = []
        for span in sorted(spans, key=lambda hit: (hit.start, -hit.end)):
            if not non_overlapping or span.start >= non_overlapping[-1].end:
                non_overlapping.append(span)
        found[code] = non_overlapping
    return found


def extract_cause_evidence(
    text: str, closure_remark: str | None = None
) -> tuple[CauseEvidence, ...]:
    """Return observed cause cues without changing the supplied redacted text.

    Both arguments must already be sanitized. TF-IDF similarity is a lexical
    confidence cue, rather than a probability that the cause occurred.
    """
    clauses = _clauses("complaint", text)
    if closure_remark:
        clauses.extend(_clauses("closure_remark", closure_remark))
    if not clauses:
        return ()

    index = _index()
    queries = index.vectorizer.transform([normalize_text(clause.text) for clause in clauses])
    similarities = (queries @ index.vectors.T).toarray()
    strongest = np.maximum.reduceat(similarities, index.prototype_offsets, axis=1)
    spans = defaultdict(list)
    scores: dict[str, float] = {}
    for clause, similarity in zip(clauses, strongest, strict=True):
        matching = _lexical_spans(index, clause)
        if not matching and len(clause.text) <= _PROTOTYPE_SPAN_LIMIT:
            top, second = np.argsort(similarity, kind="stable")[-2:][::-1]
            if (
                similarity[top] >= _PROTOTYPE_MIN
                and similarity[top] - similarity[second] >= _PROTOTYPE_MARGIN
            ):
                matching[index.codes[top]].append(
                    EvidenceSpan(
                        clause.source,
                        clause.start,
                        clause.start + len(clause.text),
                        clause.text,
                        "prototype",
                    )
                )
        for position, code in enumerate(index.codes):
            if code in matching:
                spans[code].extend(matching[code])
                score = float(similarity[position])
                scores[code] = max(scores.get(code, 0.0), min(1.0, score))
    results = [CauseEvidence(code, tuple(hits), scores[code]) for code, hits in spans.items()]
    return tuple(
        sorted(results, key=lambda evidence: (-evidence.prototype_similarity, evidence.cause_code))
    )


@dataclass(frozen=True, slots=True)
class SummaryFacts:
    complaint_count: int
    service: str
    location: str
    weeks: int
    reopened_count: int | None = None
    reopen_window_days: int | None = None
    generic_closure_count: int | None = None

    def __post_init__(self) -> None:
        optional = (self.reopened_count, self.reopen_window_days, self.generic_closure_count)
        numbers = (self.complaint_count, self.weeks, *(n for n in optional if n is not None))
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n < 0 for n in numbers):
            raise ValueError("Summary counts and durations must be nonnegative integers")
        if self.weeks == 0 or self.reopen_window_days == 0:
            raise ValueError("Evidence windows must be positive")
        if any(
            n is not None and n > self.complaint_count
            for n in (self.reopened_count, self.generic_closure_count)
        ):
            raise ValueError("Subgroup counts cannot exceed the complaint count")
        if self.reopen_window_days is not None and self.reopened_count is None:
            raise ValueError("A reopening window requires a reopening count")
        if not self.service.strip() or not self.location.strip():
            raise ValueError("A summary requires a service and location")


def _numbers(text: str) -> Counter[str]:
    numbers = Counter(
        "".join(
            str(decimal(character)) if character.isdecimal() else character for character in match
        )
        for match in _NUMBER.findall(text)
    )
    numbers.update(
        character for character in text if character.isnumeric() and not character.isdecimal()
    )
    return numbers


def summary_is_grounded(text: str, facts: SummaryFacts) -> bool:
    """Check that numeric tokens, including those in place names, are supported."""
    observed = _numbers(facts.service.replace("_", " ")) + _numbers(facts.location)
    observed.update(
        str(value)
        for value in (
            facts.complaint_count,
            facts.weeks,
            facts.reopened_count,
            facts.reopen_window_days,
            facts.generic_closure_count,
        )
        if value is not None
    )
    return not (_numbers(text) - observed)


def summarize_evidence(facts: SummaryFacts) -> str:
    """Render a short case description from structured counts and labels."""
    complaint = "complaint" if facts.complaint_count == 1 else "complaints"
    week = "week" if facts.weeks == 1 else "weeks"
    service = facts.service.replace("_", " ")
    lines = [
        f"{facts.complaint_count} {service} {complaint} in {facts.location} over {facts.weeks} {week}."
    ]
    if facts.reopened_count is not None:
        window = ""
        if facts.reopen_window_days is not None:
            day = "day" if facts.reopen_window_days == 1 else "days"
            window = f" within {facts.reopen_window_days} {day}"
        lines.append(f"{facts.reopened_count} reopened{window}.")
    if facts.generic_closure_count is not None:
        remark = (
            "a generic closure remark"
            if facts.generic_closure_count == 1
            else "generic closure remarks"
        )
        lines.append(f"{facts.generic_closure_count} had {remark}.")
    summary = " ".join(lines)
    if not summary_is_grounded(summary, facts):
        raise ValueError("The summary includes a number absent from its evidence")
    return summary
