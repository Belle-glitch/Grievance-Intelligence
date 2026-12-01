"""Link repeated reports with text similarity and the timeline known at arrival."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby, islice
from math import isfinite
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import HashingVectorizer

from .normalize import TAG_PARTS

LinkKind = Literal["duplicate", "repeat"]
Relation = Literal["duplicate", "repeat", "independent"]
HOURS = 3600
_BATCH_SIZE = 4096
_CHAR_FEATURES = 2**16
_CHARACTERS = HashingVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    n_features=_CHAR_FEATURES,
    alternate_sign=False,
    lowercase=False,
    norm="l2",
    dtype=np.float32,
)


@dataclass(frozen=True, slots=True)
class Ticket:
    id: str
    service: str
    block: str
    location_key: str
    created_at: datetime
    phonetic_key: str
    first_closed_at: datetime | None = None
    closed_at: datetime | None = None
    reopened_at: datetime | None = None
    reopened_flag: bool = False
    issue_hint: str | None = None

    @property
    def scope(self) -> tuple[str, str, str] | None:
        if not self.service:
            return None
        if self.location_key:
            return self.service, "cell", self.location_key
        if self.block:
            return self.service, "block", self.block
        return None


@dataclass(frozen=True, slots=True)
class PairScore:
    earlier_id: str
    later_id: str
    kind: LinkKind
    score: float
    embedding_similarity: float | None
    char_similarity: float
    location_similarity: float
    temporal_similarity: float
    elapsed_hours: float
    closed_gap_hours: float | None


@dataclass(frozen=True, slots=True)
class LabeledPair:
    earlier_id: str
    later_id: str
    relation: Relation


@dataclass(frozen=True, slots=True)
class PairThresholds:
    duplicate: float | None
    repeat: float | None

    def predict(self, pair: PairScore | None) -> LinkKind | None:
        if pair is None:
            return None
        threshold = self.duplicate if pair.kind == "duplicate" else self.repeat
        return pair.kind if threshold is not None and pair.score >= threshold else None


@dataclass(frozen=True, slots=True)
class DuplicateThread:
    id: str
    complaint_ids: tuple[str, ...]
    first_at: datetime
    last_at: datetime
    service: str
    location_key: str

    @property
    def n_complaints(self) -> int:
        return len(self.complaint_ids)


@dataclass(frozen=True, slots=True)
class RepeatEvent:
    kind: Literal["repeat", "reopen"]
    complaint_id: str
    earlier_id: str
    at: datetime
    elapsed_hours: float
    closed_gap_hours: float


@dataclass(frozen=True, slots=True)
class RepeatChain:
    id: str
    incident_ids: tuple[str, ...]
    complaint_ids: tuple[str, ...]
    events: tuple[RepeatEvent, ...]
    inter_arrival_hours: tuple[float, ...]
    first_at: datetime
    last_at: datetime
    service: str
    location_key: str

    @property
    def n_complaints(self) -> int:
        return len(self.complaint_ids)


@dataclass(frozen=True, slots=True)
class LinkingResult:
    duplicate_threads: tuple[DuplicateThread, ...]
    repeat_chains: tuple[RepeatChain, ...]
    links: tuple[PairScore, ...]
    duplicate_thread_by_ticket: dict[str, str]
    repeat_chain_by_ticket: dict[str, str]


@dataclass(frozen=True, slots=True)
class _Block:
    created_indices: list[int]
    created_times: list[datetime]
    closure_indices: list[int]
    closure_times: list[datetime]


@dataclass(frozen=True, slots=True)
class _Candidate:
    earlier: int
    later: int
    kind: LinkKind
    elapsed_hours: float
    closed_gap_hours: float | None


def _first_closure(ticket: Ticket) -> datetime | None:
    # Legacy rows may only store the final closure. A reclosure cannot establish the first one.
    return ticket.first_closed_at or (ticket.closed_at if ticket.reopened_at is None else None)


def _relation_at(ticket: Ticket, at: datetime) -> tuple[LinkKind, datetime | None] | None:
    if at <= ticket.created_at:
        return None
    first = _first_closure(ticket)
    if ticket.reopened_at is not None and ticket.reopened_at <= at:
        if ticket.closed_at is not None and ticket.reopened_at < ticket.closed_at <= at:
            return "repeat", ticket.closed_at
        return None
    if first is not None and first <= at:
        return "repeat", first
    return "duplicate", None


def _hours(delta: timedelta) -> float:
    return delta.total_seconds() / HOURS


def _key(phonetic: str) -> str:
    return " ".join(TAG_PARTS.sub(" ", phonetic).split())


def _batches(values: Iterable, size: int = _BATCH_SIZE) -> Iterator[list]:
    iterator = iter(values)
    while batch := list(islice(iterator, size)):
        yield batch


class _DisjointSet:
    def __init__(self, rank: dict[int, int]):
        self.parent = list(range(len(rank)))
        self.rank = rank

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def merge(self, first: int, second: int) -> None:
        first = self.find(first)
        second = self.find(second)
        if self.rank[first] > self.rank[second]:
            first, second = second, first
        self.parent[second] = first


class PairMatcher:
    """Compare reports inside the same service and cell or fallback block."""

    vectorizer = _CHARACTERS

    def __init__(
        self,
        tickets: Sequence[Ticket],
        embeddings: np.ndarray | None = None,
        *,
        duplicate_days: float = 4,
        repeat_days: float = 30,
        char_vectors: csr_matrix | None = None,
    ) -> None:
        if any(not isfinite(days) or days <= 0 for days in (duplicate_days, repeat_days)):
            raise ValueError("Linking windows must be finite and positive.")
        self.tickets = tuple(tickets)
        self._indices = {ticket.id: index for index, ticket in enumerate(self.tickets)}
        if len(self._indices) != len(tickets):
            raise ValueError("Complaint IDs must be unique.")
        self.duplicate_window = timedelta(days=duplicate_days)
        self.repeat_window = timedelta(days=repeat_days)
        self._duplicate_hours = _hours(self.duplicate_window)
        self._repeat_hours = _hours(self.repeat_window)
        self._chronological = sorted(
            range(len(tickets)), key=lambda index: (tickets[index].created_at, tickets[index].id)
        )
        self._rank = {index: rank for rank, index in enumerate(self._chronological)}
        self._blocks = self._index_blocks()
        if char_vectors is None:
            self.char_vectors = self.transform_keys(ticket.phonetic_key for ticket in tickets)
        else:
            if char_vectors.shape != (len(tickets), _CHAR_FEATURES):
                raise ValueError(
                    "Character rows must align with the supplied tickets and vectorizer."
                )
            self.char_vectors = char_vectors.tocsr()
        self._embeddings = None if embeddings is None else np.asarray(embeddings, dtype=np.float32)
        self._norms = None
        if self._embeddings is not None:
            if self._embeddings.ndim != 2 or len(self._embeddings) != len(tickets):
                raise ValueError("Embedding rows must align with the supplied tickets.")
            self._norms = np.sqrt(np.einsum("ij,ij->i", self._embeddings, self._embeddings))
            if not np.isfinite(self._norms).all():
                raise ValueError("Complaint embeddings must contain finite values.")

    @classmethod
    def transform_keys(cls, keys: Iterable[str]) -> csr_matrix:
        """Hash prepared phonetic keys using the same feature columns as the corpus."""
        keys = [_key(key) for key in keys]
        if not keys:
            return csr_matrix((0, _CHAR_FEATURES), dtype=np.float32)
        return cls.vectorizer.transform(keys)

    @property
    def embeddings(self) -> np.ndarray | None:
        """Return the embedding matrix aligned with the historical tickets."""
        return self._embeddings

    def _index_blocks(self) -> dict[tuple[str, str, str], _Block]:
        indices = defaultdict(list)
        for index in self._chronological:
            if scope := self.tickets[index].scope:
                indices[scope].append(index)
        blocks = {}
        for scope, created_indices in indices.items():
            closures = []
            for index in created_indices:
                ticket = self.tickets[index]
                first = _first_closure(ticket)
                if first is not None:
                    closures.append((first, index))
                if ticket.closed_at is not None and ticket.closed_at != first:
                    closures.append((ticket.closed_at, index))
            closures.sort()
            blocks[scope] = _Block(
                created_indices,
                [self.tickets[index].created_at for index in created_indices],
                [index for _, index in closures],
                [closed for closed, _ in closures],
            )
        return blocks

    def _candidate(
        self, earlier: int, later: int, at: datetime, issue_hint: str | None
    ) -> _Candidate | None:
        ticket = self.tickets[earlier]
        if issue_hint and ticket.issue_hint and issue_hint != ticket.issue_hint:
            return None
        relation = _relation_at(ticket, at)
        if relation is None:
            return None
        kind, closed_at = relation
        elapsed = at - ticket.created_at
        if closed_at is None:
            if elapsed > self.duplicate_window:
                return None
            return _Candidate(earlier, later, kind, _hours(elapsed), None)
        gap = at - closed_at
        if gap > self.repeat_window:
            return None
        return _Candidate(earlier, later, kind, _hours(elapsed), _hours(gap))

    def _candidates(self, later: int, ticket: Ticket) -> Iterator[_Candidate]:
        block = self._blocks.get(ticket.scope)
        if block is None:
            return
        at = ticket.created_at
        first = bisect_left(block.created_times, at - self.duplicate_window)
        stop = bisect_left(block.created_times, at)
        closed_first = bisect_left(block.closure_times, at - self.repeat_window)
        closed_stop = bisect_right(block.closure_times, at)
        prior = dict.fromkeys(block.created_indices[first:stop])
        prior.update(dict.fromkeys(block.closure_indices[closed_first:closed_stop]))
        for earlier in prior:
            if candidate := self._candidate(earlier, later, at, ticket.issue_hint):
                yield candidate

    def _result(
        self,
        candidate: _Candidate,
        later_id: str,
        char_similarity: float,
        embedding_similarity: float | None,
    ) -> PairScore:
        if candidate.closed_gap_hours is None:
            time_similarity = 1 - candidate.elapsed_hours / self._duplicate_hours
        else:
            time_similarity = 1 - candidate.closed_gap_hours / self._repeat_hours
        char_similarity = min(1.0, max(0.0, char_similarity))
        location_similarity = 1.0
        text_score = 0.8 * char_similarity
        if embedding_similarity is not None:
            embedding_similarity = min(1.0, max(-1.0, embedding_similarity))
            text_score = 0.35 * char_similarity + 0.45 * max(0.0, embedding_similarity)
        return PairScore(
            earlier_id=self.tickets[candidate.earlier].id,
            later_id=later_id,
            kind=candidate.kind,
            score=min(1.0, text_score + 0.1 * location_similarity + 0.1 * time_similarity),
            embedding_similarity=embedding_similarity,
            char_similarity=char_similarity,
            location_similarity=location_similarity,
            temporal_similarity=time_similarity,
            elapsed_hours=candidate.elapsed_hours,
            closed_gap_hours=candidate.closed_gap_hours,
        )

    def _score_batch(self, candidates: list[_Candidate]) -> Iterator[PairScore]:
        if not candidates:
            return
        earlier = np.fromiter((candidate.earlier for candidate in candidates), dtype=np.intp)
        later = np.fromiter((candidate.later for candidate in candidates), dtype=np.intp)
        char = np.asarray(
            self.char_vectors[earlier].multiply(self.char_vectors[later]).sum(axis=1)
        ).ravel()
        cosine = np.full(len(candidates), np.nan, dtype=np.float32)
        if self._embeddings is not None:
            norm = self._norms[earlier] * self._norms[later]
            dot = np.einsum("ij,ij->i", self._embeddings[earlier], self._embeddings[later])
            np.divide(dot, norm, out=cosine, where=norm > 0)
        for candidate, char_similarity, embedding_similarity in zip(
            candidates, char, cosine, strict=True
        ):
            yield self._result(
                candidate,
                self.tickets[candidate.later].id,
                float(char_similarity),
                float(embedding_similarity) if isfinite(embedding_similarity) else None,
            )

    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> Iterator[PairScore | None]:
        for batch in _batches(pairs):
            candidates = []
            for earlier_id, later_id in batch:
                earlier, later = self._indices[earlier_id], self._indices[later_id]
                a, b = self.tickets[earlier], self.tickets[later]
                candidates.append(
                    self._candidate(earlier, later, b.created_at, b.issue_hint)
                    if a.scope and a.scope == b.scope
                    else None
                )
            scores = self._score_batch(
                [candidate for candidate in candidates if candidate is not None]
            )
            for candidate in candidates:
                yield next(scores) if candidate is not None else None

    def score(self, earlier_id: str, later_id: str) -> PairScore | None:
        """Score one requested pair, or return no candidate when blocked."""
        return next(self.score_pairs([(earlier_id, later_id)]))

    def score_query(self, ticket: Ticket, embedding: np.ndarray | None = None) -> list[PairScore]:
        """Score an incoming complaint against eligible historical tickets only."""
        candidates = [
            candidate
            for candidate in self._candidates(-1, ticket)
            if self.tickets[candidate.earlier].id != ticket.id
        ]
        if not candidates:
            return []
        earlier = np.fromiter((candidate.earlier for candidate in candidates), dtype=np.intp)
        query = self.transform_keys([ticket.phonetic_key])
        char = (self.char_vectors[earlier] @ query.T).toarray().ravel()
        cosine = np.full(len(candidates), np.nan, dtype=np.float32)
        if embedding is not None and self._embeddings is not None:
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if vector.shape != (self._embeddings.shape[1],) or not np.isfinite(vector).all():
                raise ValueError("The query embedding must match the historical embedding width.")
            norm = self._norms[earlier] * np.linalg.norm(vector)
            np.divide(self._embeddings[earlier] @ vector, norm, out=cosine, where=norm > 0)
        return sorted(
            (
                self._result(
                    candidate,
                    ticket.id,
                    float(char_similarity),
                    float(embedding_similarity) if isfinite(embedding_similarity) else None,
                )
                for candidate, char_similarity, embedding_similarity in zip(
                    candidates, char, cosine, strict=True
                )
            ),
            key=_link_rank,
        )

    def score_candidates(
        self, *, later_ids: set[str] | None = None, earlier_ids: set[str] | None = None
    ) -> Iterator[PairScore]:
        """Stream scores in arrival order, keeping one bounded feature batch in memory."""
        candidates = (
            candidate
            for later in self._chronological
            if later_ids is None or self.tickets[later].id in later_ids
            for candidate in self._candidates(later, self.tickets[later])
            if earlier_ids is None or self.tickets[candidate.earlier].id in earlier_ids
        )
        for batch in _batches(candidates):
            yield from self._score_batch(batch)

    def link(self, thresholds: PairThresholds) -> LinkingResult:
        """Attach each report to at most one earlier incident and assemble its histories."""
        duplicates = _DisjointSet(self._rank)
        links = []
        for later_id, group in groupby(self.score_candidates(), key=lambda pair: pair.later_id):
            later = self._indices[later_id]
            at = self.tickets[later].created_at
            for pair in sorted(
                (score for score in group if thresholds.predict(score)), key=_link_rank
            ):
                earlier = duplicates.find(self._indices[pair.earlier_id])
                relation = _relation_at(self.tickets[earlier], at)
                if relation is None or relation[0] != pair.kind:
                    continue
                links.append(pair)
                if pair.kind == "duplicate":
                    duplicates.merge(earlier, later)
                break
        return self._histories(duplicates, links)

    def _histories(self, duplicates: _DisjointSet, links: list[PairScore]) -> LinkingResult:
        groups = defaultdict(list)
        for index in self._chronological:
            groups[duplicates.find(index)].append(index)
        threads = []
        duplicate_by_ticket = {}
        for root, members in groups.items():
            if len(members) < 2:
                continue
            first, last = self.tickets[root], self.tickets[members[-1]]
            ids = tuple(self.tickets[index].id for index in members)
            thread = DuplicateThread(
                f"DUP-{first.id}",
                ids,
                first.created_at,
                last.created_at,
                first.service,
                first.location_key or first.block,
            )
            threads.append(thread)
            duplicate_by_ticket.update(dict.fromkeys(ids, thread.id))

        chains, repeat_by_ticket = self._repeat_histories(duplicates, groups, links)
        return LinkingResult(
            tuple(threads), chains, tuple(links), duplicate_by_ticket, repeat_by_ticket
        )

    def _repeat_histories(
        self, duplicates: _DisjointSet, groups: dict[int, list[int]], links: list[PairScore]
    ) -> tuple[tuple[RepeatChain, ...], dict[str, str]]:
        repeats = _DisjointSet(self._rank)
        events = []
        for pair in links:
            if pair.kind == "repeat":
                assert pair.closed_gap_hours is not None
                earlier, later = self._indices[pair.earlier_id], self._indices[pair.later_id]
                root = duplicates.find(later)
                repeats.merge(duplicates.find(earlier), root)
                events.append(
                    (
                        root,
                        RepeatEvent(
                            "repeat",
                            pair.later_id,
                            pair.earlier_id,
                            self.tickets[later].created_at,
                            pair.elapsed_hours,
                            pair.closed_gap_hours,
                        ),
                    )
                )
        for index, ticket in enumerate(self.tickets):
            first = _first_closure(ticket)
            reopened = ticket.reopened_at
            if (
                first is not None
                and reopened is not None
                and ticket.created_at <= first <= reopened
            ):
                events.append(
                    (
                        duplicates.find(index),
                        RepeatEvent(
                            "reopen",
                            ticket.id,
                            ticket.id,
                            reopened,
                            _hours(reopened - ticket.created_at),
                            _hours(reopened - first),
                        ),
                    )
                )

        events_by_root = defaultdict(list)
        for incident, event in events:
            events_by_root[repeats.find(incident)].append(event)
        incidents_by_root = defaultdict(list)
        for incident in groups:
            root = repeats.find(incident)
            if root in events_by_root:
                incidents_by_root[root].append(incident)
        chains = []
        repeat_by_ticket = {}
        for root, incidents in incidents_by_root.items():
            first = self.tickets[root]
            history = tuple(
                sorted(
                    events_by_root[root],
                    key=lambda event: (event.at, event.complaint_id, event.kind),
                )
            )
            members = sorted(
                (index for incident in incidents for index in groups[incident]),
                key=self._rank.__getitem__,
            )
            ids = tuple(self.tickets[index].id for index in members)
            arrivals = sorted(
                [
                    *(self.tickets[incident].created_at for incident in incidents),
                    *(event.at for event in history if event.kind == "reopen"),
                ]
            )
            chain = RepeatChain(
                id=f"REP-{first.id}",
                incident_ids=tuple(self.tickets[incident].id for incident in incidents),
                complaint_ids=ids,
                events=history,
                inter_arrival_hours=tuple(_hours(b - a) for a, b in zip(arrivals, arrivals[1:])),
                first_at=arrivals[0],
                last_at=arrivals[-1],
                service=first.service,
                location_key=first.location_key or first.block,
            )
            chains.append(chain)
            repeat_by_ticket.update(dict.fromkeys(ids, chain.id))
        return tuple(chains), repeat_by_ticket


def _link_rank(pair: PairScore) -> tuple[float, float, str]:
    return -pair.score, pair.elapsed_hours, pair.earlier_id


def _checked_pairs(
    matcher: PairMatcher, pairs: Iterable[LabeledPair]
) -> Iterator[tuple[Relation, PairScore | None]]:
    for batch in _batches(pairs):
        scores = matcher.score_pairs((pair.earlier_id, pair.later_id) for pair in batch)
        for pair, score in zip(batch, scores, strict=True):
            if pair.relation not in {"duplicate", "repeat", "independent"}:
                raise ValueError(f"Unexpected link relation {pair.relation!r}.")
            yield pair.relation, score


def _fit_threshold(
    observations: list[tuple[Relation, PairScore | None]], kind: LinkKind
) -> float | None:
    positives = sum(expected == kind for expected, _ in observations)
    scores = sorted(
        (
            (pair.score, expected == kind)
            for expected, pair in observations
            if pair and pair.kind == kind
        ),
        reverse=True,
    )
    true_positive = 0
    predicted = 0
    best = (0.0, 0.0, 0.0)
    for threshold, matches in groupby(scores, key=lambda entry: entry[0]):
        for _, correct in matches:
            predicted += 1
            true_positive += correct
        if true_positive:
            f1 = 2 * true_positive / (positives + predicted)
            best = max(best, (f1, true_positive / predicted, threshold))
    return best[2] if best[0] else None


def fit_thresholds(matcher: PairMatcher, dev_pairs: Iterable[LabeledPair]) -> PairThresholds:
    """Tune duplicate and repeat cutoffs on labeled development pairs only."""
    observations = list(_checked_pairs(matcher, dev_pairs))
    return PairThresholds(
        _fit_threshold(observations, "duplicate"), _fit_threshold(observations, "repeat")
    )


def evaluate_pairs(
    matcher: PairMatcher, pairs: Iterable[LabeledPair], thresholds: PairThresholds
) -> dict[str, dict[str, float | int]]:
    observations = [
        (gold, thresholds.predict(pair)) for gold, pair in _checked_pairs(matcher, pairs)
    ]
    results = {}
    for kind in ("duplicate", "repeat"):
        support = sum(gold == kind for gold, _ in observations)
        predicted = sum(guess == kind for _, guess in observations)
        true_positive = sum(gold == guess == kind for gold, guess in observations)
        results[kind] = {
            "rows": len(observations),
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "false_positive": predicted - true_positive,
            "false_negative": support - true_positive,
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / support if support else 0.0,
            "f1": 2 * true_positive / (predicted + support) if predicted + support else 0.0,
        }
    return results
