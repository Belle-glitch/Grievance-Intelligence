"""Write portable, reproducible dataset files with an explicit Arrow schema."""

import csv
import json
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

STRING = pa.string()
TIMESTAMP = pa.timestamp("ms", tz="UTC")
COMPLAINTS = pa.schema(
    [
        ("id", STRING),
        ("created_at", TIMESTAMP),
        ("assigned_at", TIMESTAMP),
        ("first_response_at", TIMESTAMP),
        ("district", STRING),
        ("block", STRING),
        ("ward_cell", STRING),
        ("dept", STRING),
        ("service", STRING),
        ("issue_type", STRING),
        ("channel", STRING),
        ("lang_style", STRING),
        ("text_raw", STRING),
        ("template_id", STRING),
        ("split", STRING),
        ("noise_types", pa.list_(STRING)),
        ("has_planted_pii", pa.bool_()),
        ("status", STRING),
        ("first_closed_at", TIMESTAMP),
        ("closed_at", TIMESTAMP),
        ("closure_remark_raw", STRING),
        ("closure_quality", STRING),
        ("reopened_at", TIMESTAMP),
        ("reopened_flag", pa.bool_()),
        ("reopen_count", pa.int16()),
        ("transfer_count", pa.int16()),
        ("week", pa.int16()),
        ("location_key", STRING),
        ("asset_id", STRING),
        ("incident_id", STRING),
        ("report_kind", STRING),
        ("prior_complaint_id", STRING),
        ("hotspot_id", STRING),
    ]
)
TRANSFERS = pa.schema(
    [
        ("complaint_id", STRING),
        ("transfer_index", pa.int16()),
        ("transferred_at", TIMESTAMP),
        ("from_unit", STRING),
        ("to_unit", STRING),
    ]
)
PAIR_COLUMNS = ("complaint_id_a", "complaint_id_b", "label", "relation")
PII_COLUMNS = ("complaint_id", "pii_type", "value", "start_offset", "end_offset")
HOTSPOT_COLUMNS = (
    "hotspot_id",
    "location",
    "service",
    "true_cause_code",
    "start_week",
    "end_week",
    "severity",
    "intervention_applied_week",
    "kind",
    "matched_control_location",
)


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_parquet(path: Path, schema: pa.Schema, rows: list[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def file_hashes(directory: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            with path.open("rb") as file:
                for_file = sha256()
                for chunk in iter(lambda: file.read(1024 * 1024), b""):
                    for_file.update(chunk)
            hashes[path.name] = for_file.hexdigest()
    return hashes
