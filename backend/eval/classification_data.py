"""Load sanitized Phase 3 examples and select a reproducible embedding benchmark."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

import pyarrow.parquet as pq

from backend.nlp.hygiene import prepare_text


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    text: str
    key: str
    label: str
    style: str
    split: str
    cause: str | None = None


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _example(row: dict, split: str, cause: str | None = None) -> Example:
    prepared = prepare_text(row["text_raw"])
    return Example(
        row["id"],
        prepared.normalized_text,
        prepared.phonetic_key,
        "/".join(row[key] for key in ("dept", "service", "issue_type")),
        row["lang_style"],
        split,
        cause,
    )


def load_synthetic(corpus: Path) -> list[Example]:
    truth = {row["hotspot_id"]: row for row in csv_rows(corpus / "ground_truth_hotspots.csv")}
    columns = [
        "id",
        "text_raw",
        "dept",
        "service",
        "issue_type",
        "lang_style",
        "split",
        "template_id",
        "hotspot_id",
        "week",
    ]
    splits = {}
    results = []
    for batch in pq.ParquetFile(corpus / "complaints.parquet").iter_batches(columns=columns):
        for row in batch.to_pylist():
            split = row["split"]
            if splits.setdefault(row["template_id"], split) != split:
                raise ValueError("A template crosses the classification partition boundary.")
            scenario = truth.get(row["hotspot_id"], {})
            intervention = scenario.get("intervention_applied_week")
            cause = scenario.get("true_cause_code") or None
            if intervention and row["week"] >= int(intervention):
                cause = None
            results.append(_example(row, split, cause))
    return results


def load_holdout(path: Path) -> list[Example]:
    return [_example(row, "holdout") for row in csv_rows(path)]


def stratified_sample(rows: list[Example], limit: int, seed: int) -> list[Example]:
    groups = defaultdict(list)
    for row in rows:
        groups[row.split, row.label, row.style].append(row)
    rng = Random(seed)
    return [
        row
        for key in sorted(groups)
        for row in rng.sample(groups[key], min(limit, len(groups[key])))
    ]


def embedding_sample(
    rows: list[Example], pair_file: Path, seed: int, limit: int
) -> tuple[list[Example], list[tuple[int, int, int]]]:
    """Share examples, pair endpoints and cause cases across all candidate encoders."""
    included = {row.id: row for row in stratified_sample(rows, limit, seed)}
    lookup = {row.id: row for row in rows}
    pair_groups = defaultdict(list)
    for pair in csv_rows(pair_file):
        a = lookup[pair["complaint_id_a"]]
        b = lookup[pair["complaint_id_b"]]
        if a.split == b.split and a.split in {"dev", "test"}:
            label = int(pair["label"])
            pair_groups[a.split, a.style, label].append((a, b, label))
    cause_groups = defaultdict(list)
    for row in rows:
        if row.cause and row.split in {"dev", "test"}:
            cause_groups[row.split, row.cause, row.style].append(row)
    rng = Random(seed)
    pairs = []
    for group in sorted(pair_groups):
        pool = pair_groups[group]
        for a, b, label in rng.sample(pool, min(limit, len(pool))):
            pairs.append((a.id, b.id, label))
            included[a.id] = a
            included[b.id] = b
    for group in sorted(cause_groups):
        pool = cause_groups[group]
        for row in rng.sample(pool, min(limit, len(pool))):
            included[row.id] = row
    sample = sorted(included.values(), key=lambda row: row.id)
    indices = {row.id: index for index, row in enumerate(sample)}
    return sample, [(indices[a], indices[b], label) for a, b, label in pairs]
