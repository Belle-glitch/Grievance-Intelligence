"""Load the auditable analytics inputs without simulation labels or raw text."""

import json
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend.nlp.embeddings import MODEL_SPECS
from backend.nlp.pipeline import ARCHIVE_FILE, INDEX_FILE

from .closure_queue import DAY_MS, no_visit_indicator

OPERATIONAL_FIELDS = (
    "id",
    "district",
    "week",
    "first_response_at",
    "transfer_count",
)
ASSESSMENT_FIELDS = (
    "complaint_id",
    "closure_remark_redacted",
    "generic_flag",
    "concrete_action",
    "semantic_match",
    "match_method",
)
TIME_FIELDS = frozenset({"first_response_at"})


@dataclass(frozen=True, slots=True)
class AnalyticsHistory:
    rows: list[dict]
    embeddings: np.ndarray | None
    encoder: str | None
    observed_reopenings: int
    supported_repeat_links: int


def corroborated_repeat(
    link: dict, *, score: float = 0.85, lexical: float = 0.55, max_days: int = 21
) -> bool:
    """Require substantial text agreement before using an advisory Phase 4 link."""
    gap = link.get("closed_gap_hours")
    if link["kind"] != "repeat" or gap is None or not 0 < gap <= max_days * 24:
        return False
    lexical_only = link["embedding_similarity"] is None
    minimum = max(lexical, 0.80) if lexical_only else lexical
    return link["score"] >= score and link["char_similarity"] >= minimum


def _rows(path: Path, fields: tuple[str, ...]) -> list[dict]:
    rows = []
    for batch in pq.ParquetFile(path).iter_batches(columns=fields):
        columns = [
            (batch[name].cast(pa.int64()) if name in TIME_FIELDS else batch[name]).to_pylist()
            for name in fields
        ]
        rows.extend(dict(zip(fields, values, strict=True)) for values in zip(*columns, strict=True))
    return rows


def _vectors(directory: Path, index: dict, count: int) -> tuple[np.ndarray | None, str | None]:
    model = index.get("encoder")
    name = index.get("embedding_file")
    spec = MODEL_SPECS.get(model)
    if not spec or not name or index.get("encoder_revision") != spec.revision:
        return None, None
    try:
        vectors = np.load(directory / name.replace("\\", "/"), allow_pickle=False, mmap_mode="r")
    except (OSError, EOFError, ValueError):
        return None, None
    if (
        vectors.shape != (count, spec.dimension)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
    ):
        return None, None
    return vectors, model


def load_history(corpus: Path, archive: Path) -> AnalyticsHistory:
    index = json.loads((archive / INDEX_FILE).read_text(encoding="utf-8"))
    with (archive / ARCHIVE_FILE).open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != index["sha256"][ARCHIVE_FILE]:
            raise ValueError("The Phase 4 archive changed. Rebuild it with make eval-nlp.")
    redacted = pq.read_table(archive / ARCHIVE_FILE).to_pylist()
    operational = _rows(corpus / "complaints.parquet", OPERATIONAL_FIELDS)
    if len(operational) != len(redacted) or len(redacted) != index["rows"]:
        raise ValueError("The Phase 4 archive does not cover the selected complaint corpus.")
    assessments = {
        row["complaint_id"]: row for row in _rows(archive / "closures.parquet", ASSESSMENT_FIELDS)
    }
    by_id = {}
    for row, event in zip(redacted, operational, strict=True):
        if row["id"] != event["id"] or row["id"] in by_id:
            raise ValueError("The Phase 4 archive order does not match the operational records.")
        row.update(event, repeated=bool(row["reopened_flag"]), related_report_at=None)
        assessment = assessments.get(row["id"], {})
        row.update({key: assessment.get(key) for key in ASSESSMENT_FIELDS if key != "complaint_id"})
        row["no_visit"] = no_visit_indicator(row["closure_remark_redacted"] or "")
        by_id[row["id"]] = row

    supported = 0
    link_fields = (
        "earlier_id",
        "later_id",
        "kind",
        "score",
        "embedding_similarity",
        "char_similarity",
        "closed_gap_hours",
    )
    for link in _rows(archive / "links.parquet", link_fields):
        if not corroborated_repeat(link):
            continue
        earlier, later = by_id.get(link["earlier_id"]), by_id.get(link["later_id"])
        if (
            earlier is None
            or later is None
            or later["created_at"] <= earlier["created_at"]
            or (earlier["service"], earlier["location_key"])
            != (later["service"], later["location_key"])
        ):
            raise ValueError("A Phase 4 repeat suggestion conflicts with the archive timeline.")
        later.update(repeated=True, repeat_link_score=link["score"])
        related = earlier["related_report_at"]
        if earlier["first_closed_at"] is not None and (
            0 < later["created_at"] - earlier["first_closed_at"] <= 21 * DAY_MS
        ):
            if related is None or later["created_at"] < related:
                earlier["related_report_at"] = later["created_at"]
        supported += 1
    vectors, encoder = _vectors(archive, index, len(redacted))
    return AnalyticsHistory(
        redacted, vectors, encoder, sum(row["reopened_flag"] for row in redacted), supported
    )
