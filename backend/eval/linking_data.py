"""Read Phase 1 history through the redaction boundary and locate ordered vectors."""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from backend.eval.classification_data import csv_rows
from backend.nlp.classifier import load_classifier
from backend.nlp.embeddings import MODEL_SPECS, cached_embedding_path
from backend.nlp.hygiene import prepare_text
from backend.nlp.prediction import FALLBACK_FILE, phase3_artifacts
from backend.nlp.redact import redact_text
from backend.nlp.threads import LabeledPair

TIME_FIELDS = ("created_at", "first_closed_at", "closed_at", "reopened_at")
FIELDS = [
    "id",
    "service",
    "block",
    "location_key",
    "text_raw",
    "closure_remark_raw",
    "lang_style",
    "split",
    "hotspot_id",
    "incident_id",
    "week",
    "closure_quality",
    "reopened_flag",
    *TIME_FIELDS,
]


def load_history(corpus: Path) -> list[dict]:
    results = []
    remarks = {}
    for batch in pq.ParquetFile(corpus / "complaints.parquet").iter_batches(columns=FIELDS):
        columns = [
            (batch[name].cast(pa.int64()) if name in TIME_FIELDS else batch[name]).to_pylist()
            for name in FIELDS
        ]
        for values in zip(*columns, strict=True):
            row = dict(zip(FIELDS, values, strict=True))
            prepared = prepare_text(row.pop("text_raw"))
            row["text_redacted"] = prepared.redacted_text
            row["normalized_text"] = prepared.normalized_text
            row["phonetic_key"] = prepared.phonetic_key
            raw_remark = row.pop("closure_remark_raw")
            if raw_remark not in remarks:
                remarks[raw_remark] = redact_text(raw_remark).text if raw_remark else None
            row["closure_remark_redacted"] = remarks[raw_remark]
            results.append(row)
    return results


def phase3_vectors(
    rows: list[dict], size: str
) -> tuple[str | None, Path | None, np.ndarray | None]:
    directory = phase3_artifacts()
    if size != "full":
        directory /= size
    path = directory / "classification_report.json"
    if not path.is_file():
        return None, None, None
    report = json.loads(path.read_text(encoding="utf-8"))
    key = report.get("selected_embedding")
    if key not in MODEL_SPECS or not report.get("corpus_vector_cache"):
        return None, None, None
    expected = cached_embedding_path(
        key, [row["normalized_text"] for row in rows], directory / "vectors"
    )
    if directory / report["corpus_vector_cache"] != expected:
        return None, None, None
    try:
        vectors = np.load(expected, mmap_mode="r", allow_pickle=False)
    except (OSError, EOFError, ValueError):
        return None, None, None
    if (
        vectors.shape != (len(rows), MODEL_SPECS[key].dimension)
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
    ):
        return None, None, None
    return key, expected, vectors


def labeled_pairs(corpus: Path, rows: list[dict]) -> dict[str, list[LabeledPair]]:
    split_by_ticket = {row["id"]: row["split"] for row in rows}
    partitions = {"dev": [], "test": []}
    for item in csv_rows(corpus / "duplicate_pairs.csv"):
        earlier = item["complaint_id_a"]
        later = item["complaint_id_b"]
        split = split_by_ticket[earlier]
        if split in partitions and split_by_ticket[later] == split:
            partitions[split].append(LabeledPair(earlier, later, item["relation"]))
    return partitions


def add_issue_hints(rows: list[dict], size: str) -> int:
    """Use the existing text classifier. Gold issue labels never enter the matcher."""
    location = phase3_artifacts()
    if size != "full":
        location /= size
    fitted = location / FALLBACK_FILE
    if not fitted.is_file():
        return 0
    model = load_classifier(fitted)
    count = 0
    for start in range(0, len(rows), 4096):
        batch = rows[start : start + 4096]
        predicted = model.predict([row["phonetic_key"] for row in batch])
        for row, result in zip(batch, predicted, strict=True):
            if result.label:
                _, service, issue = result.label.split("/")
                if service == row["service"]:
                    row["issue_hint"] = issue
                    count += 1
    return count


def verified_archive_identifiers(rows: Iterable[dict], corpus: Path) -> int:
    from backend.nlp.normalize import normalize_unicode

    text_by_id = {row["id"]: row["text_redacted"] for row in rows}
    checked = 0
    for pii in csv_rows(corpus / "planted_pii.csv"):
        if (
            normalize_unicode(pii["value"]).casefold()
            in normalize_unicode(text_by_id[pii["complaint_id"]]).casefold()
        ):
            raise ValueError(
                f"A planted identifier survived in archive complaint {pii['complaint_id']}."
            )
        checked += 1
    return checked
