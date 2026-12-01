"""Verify the exported files through the Phase 1 generation entry point."""

import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import pytest
import yaml

from backend.datagen.artifacts import file_hashes
from backend.datagen.generate import IST, ROOT, generate
from backend.datagen.text import load_catalog


def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def test_datagen_rebuild_is_byte_identical_and_under_one_minute(
    synthetic_small: Path, tmp_path: Path
) -> None:
    started = perf_counter()
    another = generate("small", tmp_path / "another")
    assert perf_counter() - started < 60
    expected = {
        "complaints.parquet",
        "transfer_history.parquet",
        "ground_truth_hotspots.csv",
        "duplicate_pairs.csv",
        "repeat_pairs.csv",
        "planted_pii.csv",
        "grid_cells.geojson",
        "hard_set.csv",
        "manifest.json",
    }
    assert {path.name for path in synthetic_small.iterdir()} == expected
    for name in expected:
        assert (synthetic_small / name).read_bytes() == (another / name).read_bytes(), name
    manifest = json.loads((synthetic_small / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == file_hashes(synthetic_small)


def test_datagen_distributions_match_configuration(complaint_rows: list[dict]) -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["datagen"]
    assert len(complaint_rows) == settings["sizes"]["small"]
    assert {row["district"] for row in complaint_rows} == set(config["districts"])
    assert {row["dept"] for row in complaint_rows} == set(settings["active_domains"])
    assert set(row["service"] for row in complaint_rows) == set(settings["service_weights"])
    assert len({row["id"] for row in complaint_rows}) == len(complaint_rows)
    assert {row["week"] for row in complaint_rows} == set(range(1, 53))

    for field, weights in (
        ("lang_style", settings["language_weights"]),
        ("channel", settings["channel_weights"]),
    ):
        counts = Counter(row[field] for row in complaint_rows)
        for key, weight in weights.items():
            assert counts[key] / len(complaint_rows) == pytest.approx(
                weight / sum(weights.values()), abs=0.025
            )

    catalog = load_catalog(config["seed"], settings["active_domains"])
    for language, weights in catalog.noise_weights.items():
        rows = [row for row in complaint_rows if row["lang_style"] == language]
        counts = Counter((row["noise_types"] or ["clean"])[0] for row in rows)
        assert set(counts) == set(weights)
        for mode, weight in weights.items():
            assert counts[mode] / len(rows) == pytest.approx(
                weight / sum(weights.values()), abs=0.035
            )

    days = [row["created_at"].astimezone(IST).date() for row in complaint_rows]
    assert min(days) == date.fromisoformat(config["date_range"]["start"])
    assert max(days) == date.fromisoformat(config["date_range"]["end"])
    assert (
        sum(day.weekday() < 5 for day in days) / 5
        > 1.25 * sum(day.weekday() >= 5 for day in days) / 2
    )
    water = Counter(
        day.month
        for day, row in zip(days, complaint_rows, strict=True)
        if row["dept"] == "public_health_engineering"
    )
    assert water[5] + water[6] > 1.5 * (water[11] + water[12])


def test_datagen_holdout_is_static_and_templates_do_not_cross_splits(
    synthetic_small: Path, complaint_rows: list[dict]
) -> None:
    splits = defaultdict(set)
    for row in complaint_rows:
        splits[row["template_id"]].add(row["split"])
    assert len(splits) >= 60
    assert all(len(labels) == 1 for labels in splits.values())
    assert set.union(*splits.values()) == {"train", "dev", "test"}

    benchmark = synthetic_small / "hard_set.csv"
    assert benchmark.read_bytes() == (ROOT / "data/fixtures/hard_set.csv").read_bytes()
    hard = _csv(benchmark)
    assert len(hard) == len({row["text_raw"] for row in hard}) == 200
    assert Counter(row["lang_style"] for row in hard) == {"hi": 80, "en": 50, "hinglish": 70}
    catalog = load_catalog(181)
    leaves = {
        (service, issue) for service, values in catalog.services.items() for issue in values.issues
    }
    for language in ("hi", "en", "hinglish"):
        assert {
            (row["service"], row["issue_type"]) for row in hard if row["lang_style"] == language
        } == leaves
    assert not {row["id"] for row in hard} & {row["id"] for row in complaint_rows}
    assert not {row["text_raw"] for row in hard} & {row["text_raw"] for row in complaint_rows}


def test_datagen_identifier_labels_match_exact_text_spans(
    synthetic_small: Path, complaint_rows: list[dict]
) -> None:
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["datagen"]
    flagged = {row["id"]: row["text_raw"] for row in complaint_rows if row["has_planted_pii"]}
    planted = _csv(synthetic_small / "planted_pii.csv")
    assert len(flagged) == round(len(complaint_rows) * settings["planted_pii_rate"])
    assert {item["complaint_id"] for item in planted} == set(flagged)
    assert {item["pii_type"] for item in planted} == {
        "PERSON",
        "PHONE",
        "ID_NUMBER",
        "EMAIL",
        "ADDRESS_NO",
    }
    for item in planted:
        value = item["value"]
        assert (
            flagged[item["complaint_id"]][int(item["start_offset"]) : int(item["end_offset"])]
            == value
        )
        if item["pii_type"] == "EMAIL":
            assert value.endswith("@example.invalid")


def test_datagen_pair_exports_preserve_incident_identity_and_chronology(
    synthetic_small: Path, complaint_rows: list[dict]
) -> None:
    complaints = {row["id"]: row for row in complaint_rows}
    dup = _csv(synthetic_small / "duplicate_pairs.csv")
    repeat = _csv(synthetic_small / "repeat_pairs.csv")
    assert {row["relation"] for row in dup} == {"duplicate", "repeat", "independent"}
    assert len({(row["complaint_id_a"], row["complaint_id_b"]) for row in dup}) == len(dup)
    assert {row["complaint_id_b"] for row in dup if row["label"] == "1"} == {
        row["id"] for row in complaint_rows if row["report_kind"] == "duplicate"
    }
    assert {row["complaint_id_b"] for row in repeat} == {
        row["id"] for row in complaint_rows if row["report_kind"] == "repeat"
    }
    assert all(row["relation"] == "repeat" and row["label"] == "1" for row in repeat)
    for pair in dup:
        earlier = complaints[pair["complaint_id_a"]]
        later = complaints[pair["complaint_id_b"]]
        start = later["created_at"]
        relation = pair["relation"]
        assert earlier["created_at"] < start
        assert earlier["service"] == later["service"]
        assert earlier["issue_type"] == later["issue_type"]
        assert earlier["ward_cell"] == later["ward_cell"]
        assert int(pair["label"]) == int(relation == "duplicate")
        if relation == "independent":
            assert earlier["asset_id"] != later["asset_id"]
        else:
            assert earlier["asset_id"] == later["asset_id"]
            assert later["prior_complaint_id"] == earlier["id"]
        if relation == "duplicate":
            assert earlier["incident_id"] == later["incident_id"]
            assert earlier["first_closed_at"] is None or start < earlier["first_closed_at"]
        if relation == "repeat":
            close_at = earlier["first_closed_at"]
            if earlier["reopened_at"] is not None and earlier["reopened_at"] <= start:
                close_at = earlier["closed_at"]
            assert close_at <= start - timedelta(days=1)
            assert earlier["incident_id"] != later["incident_id"]


def test_datagen_geography_and_transfer_history_join_to_complaints(
    synthetic_small: Path, complaint_rows: list[dict]
) -> None:
    geography = json.loads((synthetic_small / "grid_cells.geojson").read_text(encoding="utf-8"))
    assert geography["type"] == "FeatureCollection"
    cells = {feature["id"]: feature for feature in geography["features"]}
    assert len(cells) == len(geography["features"]) == 60
    assert all(
        count == 12
        for count in Counter(cell["properties"]["district"] for cell in cells.values()).values()
    )
    for feature in cells.values():
        assert feature["properties"]["synthetic"] is True
        assert feature["geometry"]["type"] == "Polygon"
        (ring,) = feature["geometry"]["coordinates"]
        assert len(ring) == 7 and ring[0] == ring[-1]
        assert all(77 < lon < 80 and 25 < lat < 27 for lon, lat in ring)
    complaints = {row["id"]: row for row in complaint_rows}
    for row in complaint_rows:
        cell = cells[row["ward_cell"]]["properties"]
        assert row["district"] == cell["district"] and row["block"] == cell["block"]
    assert {row["status"] for row in complaint_rows} == {
        "open",
        "assigned",
        "transferred",
        "closed",
        "reopened",
    }

    histories = defaultdict(list)
    for transfer in pq.read_table(synthetic_small / "transfer_history.parquet").to_pylist():
        histories[transfer["complaint_id"]].append(transfer)
    assert set(histories) <= set(complaints)
    for row in complaint_rows:
        events = histories[row["id"]]
        assert len(events) == row["transfer_count"]
        assert [event["transfer_index"] for event in events] == list(range(1, len(events) + 1))
        times = [event["transferred_at"] for event in events]
        assert times == sorted(times)
        if times:
            assert row["created_at"] < row["assigned_at"] <= times[0]
            if row["first_response_at"]:
                assert times[-1] <= row["first_response_at"]
