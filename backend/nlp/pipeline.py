"""Redaction-first Complaint Lab analysis against local synthetic history."""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.sparse import load_npz

from .classifier import Classification
from .embeddings import MODEL_SPECS, EmbeddingUnavailable, encode_texts, model_directory
from .evidence import CauseEvidence, extract_cause_evidence
from .hygiene import ROOT, PreparedText, prepare_text
from .language import LanguageModel
from .normalize import TAG_PARTS
from .prediction import predict_taxonomy
from .short_phrases import match_short_phrase, short_words
from .threads import PairMatcher, PairThresholds, Ticket

ARCHIVE_FILE = "archive.parquet"
LEXICAL_FILE = "archive_chars.npz"
INDEX_FILE = "index.json"
_LOCATION_KEY = re.compile(r"\b[a-z]+-[0-9]{2}\b", re.IGNORECASE)
TIMES = ("created_at", "first_closed_at", "closed_at", "reopened_at")
ARCHIVE_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("service", pa.string()),
        ("block", pa.string()),
        ("location_key", pa.string()),
        ("text_redacted", pa.string()),
        ("phonetic_key", pa.string()),
        ("issue_hint", pa.string()),
        ("reopened_flag", pa.bool_()),
        *((field, pa.int64()) for field in TIMES),
        ("duplicate_thread_id", pa.string()),
        ("repeat_chain_id", pa.string()),
    ]
)


def phase4_artifacts() -> Path:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    return ROOT / config["paths"]["processed"] / "phase4"


def _time(epoch: int | None) -> datetime | None:
    return datetime.fromtimestamp(epoch / 1000, UTC) if epoch is not None else None


def ticket_from_record(record: dict) -> Ticket:
    return Ticket(
        id=record["id"],
        service=record["service"],
        block=record["block"],
        location_key=record["location_key"],
        phonetic_key=record["phonetic_key"],
        issue_hint=record.get("issue_hint"),
        reopened_flag=record["reopened_flag"],
        **{field: _time(record[field]) for field in TIMES},
    )


@dataclass(frozen=True, slots=True)
class Neighbor:
    complaint_id: str
    text_redacted: str
    service: str
    location_key: str
    similarity: float
    duplicate_thread_id: str | None
    repeat_chain_id: str | None


@dataclass(frozen=True, slots=True)
class SuggestedLink:
    relation: str
    prior_complaint_id: str
    score: float
    duplicate_thread_id: str | None
    repeat_chain_id: str | None
    candidate_hotspot_key: str | None


@dataclass(frozen=True, slots=True)
class ComplaintAnalysis:
    text: PreparedText
    taxonomy: Classification | None
    nearest: tuple[Neighbor, ...]
    suggested_link: SuggestedLink | None
    cause_evidence: tuple[CauseEvidence, ...]
    history_status: str


class ComplaintIndex:
    def __init__(
        self,
        records: list[dict],
        matcher: PairMatcher,
        thresholds: dict[str, PairThresholds],
        encoder: str | None = None,
    ) -> None:
        self.records = records
        self.matcher = matcher
        self.thresholds = thresholds
        self.encoder = encoder
        self.encoder_root = model_directory() if encoder else None
        self.locations = {row["location_key"]: row["block"] for row in records}
        self._positions = {row["id"]: row for row in records}
        self._created = np.asarray([row["created_at"] for row in records], dtype=np.int64)
        self._cells = np.asarray([row["location_key"] for row in records])
        self._services = np.asarray([row["service"] for row in records])
        self.last_report = _time(int(self._created[-1]))

    def nearest(
        self,
        prepared: PreparedText,
        embedding: np.ndarray | None,
        at: datetime,
        location: str | None,
        service: str | None,
        limit: int,
    ) -> tuple[Neighbor, ...]:
        end = int(np.searchsorted(self._created, at.timestamp() * 1000, side="left"))
        eligible = np.ones(end, dtype=bool)
        if location:
            eligible &= self._cells[:end] == location
        if service:
            eligible &= self._services[:end] == service
        positions = np.flatnonzero(eligible)
        if not limit or not len(positions):
            return ()
        subset = positions if len(positions) != len(self.records) else slice(None)
        query = self.matcher.transform_keys([prepared.phonetic_key])
        scores = (self.matcher.char_vectors[subset] @ query.T).toarray().ravel()
        if embedding is not None and self.matcher.embeddings is not None:
            semantic = np.einsum("ij,j->i", self.matcher.embeddings[subset], embedding)
            scores = 0.40 * scores + 0.60 * np.clip(semantic, 0, 1)
        nearby = []
        for index in np.argsort(-scores, kind="stable")[:limit]:
            if scores[index] <= 0:
                break
            row = self.records[positions[index]]
            nearby.append(
                Neighbor(
                    row["id"],
                    row["text_redacted"],
                    row["service"],
                    row["location_key"],
                    float(np.clip(scores[index], 0, 1)),
                    row["duplicate_thread_id"],
                    row["repeat_chain_id"],
                )
            )
        return tuple(nearby)

    def suggest(
        self,
        prepared: PreparedText,
        embedding: np.ndarray | None,
        at: datetime,
        location: str,
        service: str,
        issue: str,
    ) -> SuggestedLink | None:
        query = Ticket(
            id="lab-query",
            service=service,
            block=self.locations[location],
            location_key=location,
            created_at=at,
            phonetic_key=prepared.phonetic_key,
            issue_hint=issue,
        )
        thresholds = self.thresholds[
            "hybrid" if embedding is not None and self.matcher.embeddings is not None else "char"
        ]
        candidates = (
            pair for pair in self.matcher.score_query(query, embedding) if thresholds.predict(pair)
        )
        match = max(candidates, key=lambda pair: (pair.score, pair.earlier_id), default=None)
        if match is None:
            return None
        prior = self._positions[match.earlier_id]
        return SuggestedLink(
            match.kind,
            match.earlier_id,
            match.score,
            prior["duplicate_thread_id"] if match.kind == "duplicate" else None,
            prior["repeat_chain_id"],
            f"{service}/{location}" if match.kind == "repeat" or prior["repeat_chain_id"] else None,
        )


@lru_cache(maxsize=3)
def _load_index(directory: Path, modified: int) -> ComplaintIndex:
    metadata = json.loads((directory / INDEX_FILE).read_text(encoding="utf-8"))
    for filename in (ARCHIVE_FILE, LEXICAL_FILE):
        with (directory / filename).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != metadata["sha256"][filename]:
                raise ValueError(
                    "Complaint Lab index files changed. Run make eval-nlp to rebuild them."
                )
    records = pq.read_table(directory / ARCHIVE_FILE).to_pylist()
    char_vectors = load_npz(directory / LEXICAL_FILE)
    if not records or len(records) != metadata["rows"] or char_vectors.shape[0] != len(records):
        raise ValueError("The Complaint Lab archive does not match its index.")
    encoder = metadata.get("encoder")
    vectors = None
    if encoder in MODEL_SPECS and metadata.get("encoder_revision") == MODEL_SPECS[encoder].revision:
        try:
            vectors = np.load(
                directory / metadata["embedding_file"], mmap_mode="r", allow_pickle=False
            )
        except (OSError, ValueError, EOFError):
            vectors = None
        if vectors is not None and (
            vectors.shape != (len(records), MODEL_SPECS[encoder].dimension)
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
        ):
            vectors = None
    thresholds = {key: PairThresholds(**value) for key, value in metadata["thresholds"].items()}
    matcher = PairMatcher(
        [ticket_from_record(row) for row in records],
        vectors,
        char_vectors=char_vectors,
        **metadata["windows"],
    )
    return ComplaintIndex(records, matcher, thresholds, encoder if vectors is not None else None)


def load_lab_index(directory: Path | None = None) -> ComplaintIndex | None:
    directory = phase4_artifacts() if directory is None else directory
    signed = directory / INDEX_FILE
    return _load_index(directory.resolve(), signed.stat().st_mtime_ns) if signed.is_file() else None


def analyze_complaint(
    text: str,
    *,
    index: ComplaintIndex | None = None,
    model: LanguageModel | None = None,
    location_key: str | None = None,
    created_at: datetime | None = None,
    limit: int = 5,
) -> ComplaintAnalysis:
    """Analyze one complaint. Suggested links require explicit ward and service evidence."""
    if created_at is not None and created_at.utcoffset() is None:
        raise ValueError("A complaint timestamp must include a timezone.")
    if limit < 0:
        raise ValueError("The neighbor limit must be nonnegative.")
    if index is None:
        index = load_lab_index()
    prepared = prepare_text(text, model)
    bearings = extract_cause_evidence(prepared.redacted_text)
    meaningful = any(character.isalpha() for character in TAG_PARTS.sub("", prepared.phonetic_key))
    words = short_words(prepared.normalized_text)
    cached = None
    embedding = None
    if words is None and meaningful and index is not None and index.encoder:
        try:
            batch = encode_texts(
                index.encoder, [prepared.normalized_text], index.encoder_root, cpu_threads=1
            )
        except EmbeddingUnavailable:
            batch = None
        cached = (index.encoder, batch)
        embedding = batch[0] if batch is not None else None
    if words is None:
        prediction = predict_taxonomy(prepared, cached_query=cached, cpu_threads=1)
    else:
        label = match_short_phrase(words)
        prediction = (
            Classification(top_label=label, confidence=None, label=label) if label else None
        )
    if index is None or not meaningful:
        status = "archive_unavailable" if index is None else "empty_complaint"
        return ComplaintAnalysis(prepared, prediction, (), None, bearings, status)

    label = prediction.label.split("/") if prediction and prediction.label else None
    service = label[1] if label else None
    location = (
        location_key.upper()
        if location_key
        else next(
            (
                token.upper()
                for token in _LOCATION_KEY.findall(prepared.normalized_text)
                if token.upper() in index.locations
            ),
            None,
        )
    )
    if location and location not in index.locations:
        raise ValueError(f"Unknown synthetic location key: {location}.")
    at = created_at or index.last_report + timedelta(seconds=1)
    near = index.nearest(prepared, embedding, at, location, service, limit)
    suggested = (
        index.suggest(prepared, embedding, at, location, service, label[2])
        if location and label and words is None
        else None
    )
    status = (
        "searched"
        if location and service
        else "location_required"
        if not location
        else "taxonomy_needs_review"
    )
    return ComplaintAnalysis(prepared, prediction, near, suggested, bearings, status)
