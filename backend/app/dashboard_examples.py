"""Select genuine case excerpts from the redacted complaint archive."""

from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from backend.nlp.evidence import extract_cause_evidence
from backend.nlp.pipeline import ARCHIVE_FILE, phase4_artifacts
from scripts.export_demo import IST

EXCERPT_COUNT = 3


@lru_cache(maxsize=2)
def _archive_by_place(path: Path) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    if path.is_file():
        columns = ["id", "service", "location_key", "created_at", "text_redacted"]
        for row in pq.read_table(path, columns=columns).to_pylist():
            groups[row["service"], row["location_key"]].append(row)
    return dict(groups)


def complaint_examples(case: dict, start_date: str, size: str | None) -> list[dict]:
    hotspot = case["hotspot"]
    codes = {finding["cause_code"] for finding in case["likely_causes"]}
    chosen = {}
    texts = set()
    for finding in case["likely_causes"]:
        details = case["evidence"]["cause_text"].get(finding["cause_code"], {})
        for item in details.get("examples", []):
            if item["span"]["source"] != "complaint":
                continue
            complaint_id, text = item["complaint_id"], item["source_text"]
            if complaint_id in chosen:
                chosen[complaint_id]["spans"].append(item["span"])
            elif text not in texts:
                chosen[complaint_id] = {
                    "complaint_id": complaint_id,
                    "source_text": text,
                    "spans": [item["span"]],
                }
                texts.add(text)
    if len(chosen) >= EXCERPT_COUNT:
        return list(chosen.values())[:EXCERPT_COUNT]

    path = phase4_artifacts()
    if size == "small":
        path /= "small"
    scope = hotspot["service"], hotspot["location_key"]
    archive = _archive_by_place(path / ARCHIVE_FILE).get(scope, ())
    anchor = datetime.fromisoformat(start_date).replace(tzinfo=IST)
    start = (anchor + timedelta(weeks=hotspot["start_week"] - 1)).timestamp() * 1000
    end = (anchor + timedelta(weeks=hotspot["end_week"])).timestamp() * 1000
    candidates = [row for row in archive if start <= row["created_at"] < end]
    without_spans = []
    stride = max(1, len(candidates) // 24)
    for row in candidates[::stride][:24]:
        text = row["text_redacted"]
        if not text or text in texts:
            continue
        texts.add(text)
        spans = [
            asdict(span)
            for cause in extract_cause_evidence(text)
            if cause.cause_code in codes
            for span in cause.spans
        ]
        entry = {"complaint_id": row["id"], "source_text": text, "spans": spans}
        if spans:
            chosen[row["id"]] = entry
            if len(chosen) == EXCERPT_COUNT:
                break
        elif len(without_spans) < EXCERPT_COUNT:
            without_spans.append(entry)
    return [*chosen.values(), *without_spans][:EXCERPT_COUNT]
