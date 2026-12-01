import csv
import json
import sqlite3
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from backend.app.dashboard_data import dashboard_data
from backend.app.db import REPO_ROOT
from backend.app.main import app
from backend.nlp.pipeline import ARCHIVE_FILE, phase4_artifacts

NAME = "Nirvaani Rainmer"
PHONE = "0000002345"
PII = f"mera naam {NAME} | phone {PHONE}"
HOTSPOT_ID = "HS-handpump-GWALIOR-01"


@pytest.fixture
def dashboard_client(tmp_path: Path, monkeypatch):
    path = tmp_path / "dashboard.sqlite3"
    monkeypatch.setenv("DASHBOARD_DATABASE_PATH", str(path))
    config = Config(str(REPO_ROOT / "backend" / "alembic.ini"))
    command.upgrade(config, "head")
    with TestClient(app) as client:
        yield client, path


def _assert_private(response, code: int = 200):
    assert response.status_code == code, response.text
    data = response.json()
    dump = json.dumps(data, ensure_ascii=False).casefold()
    assert NAME.casefold() not in dump
    assert PHONE not in dump
    for raw_key in ('"text_raw"', '"closure_remark_raw"', '"raw_text"', '"input"'):
        assert raw_key not in dump
    return data


def test_dashboard_exposes_the_snapshot_and_safe_case_evidence(dashboard_client):
    client, _ = dashboard_client
    overview = _assert_private(client.get("/overview"))
    assert "keep coming back" in overview["headline"]
    assert overview["counts"]["complaints"] >= 6000

    hotspots = _assert_private(
        client.get("/hotspots", params={"district": "Gwalior", "service": "handpump"})
    )
    assert hotspots["hotspots"] and hotspots["geojson"]["type"] == "FeatureCollection"
    assert {row["id"] for row in hotspots["hotspots"]} == {
        feature["id"] for feature in hotspots["geojson"]["features"]
    }
    assert all(
        row["district"] == "Gwalior" and row["service"] == "handpump"
        for row in hotspots["hotspots"]
    )
    assert not _assert_private(client.get("/hotspots", params={"district": PII}))["hotspots"]

    all_hotspots = _assert_private(client.get("/hotspots"))["hotspots"]
    size = dashboard_data().source_size
    archive_path = phase4_artifacts()
    if size == "small":
        archive_path /= "small"
    has_archive = (archive_path / ARCHIVE_FILE).is_file()
    planted = {}
    pii_path = REPO_ROOT / "data" / "raw" / (size or "full") / "planted_pii.csv"
    if pii_path.is_file():
        with pii_path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                planted.setdefault(row["complaint_id"], []).append(row["value"])
    for hotspot in all_hotspots:
        case = _assert_private(client.get(f"/hotspots/{hotspot['id']}"))
        assert len(case["likely_causes"]) == 2
        assert case["recommendations"] and case["timeline"]
        assert sum(week["complaints"] for week in case["timeline"]) == hotspot["complaint_count"]
        assert all(finding["factors"] for finding in case["likely_causes"])
        excerpts = case["example_complaints"]
        if has_archive:
            assert len(excerpts) == 3
        for excerpt in excerpts:
            text = excerpt["source_text"]
            assert not any(
                value.casefold() in text.casefold()
                for value in planted.get(excerpt["complaint_id"], ())
            )
            assert all(
                text[span["start"] : span["end"]] == span["text"] for span in excerpt["spans"]
            )
        for evidence in case["evidence"]["cause_text"].values():
            for example in evidence["examples"]:
                span = example["span"]
                assert example["source_text"][span["start"] : span["end"]] == span["text"]

    alerts = _assert_private(client.get("/alerts"))
    assert alerts["weekly"] and "monthly_baseline" in alerts
    queue = _assert_private(client.get("/closure-queue", params={"limit": 1}))
    assert queue["reviewed"] > 0
    assert len(queue["items"]) == int(queue["available"])
    if queue["items"]:
        assert queue["items"][0]["flagged"] and 0 <= queue["items"][0]["score"] <= 100
    assert all(
        item["control_label"] == "no action taken"
        for item in _assert_private(client.get("/impact"))["comparisons"]
    )
    assert _assert_private(client.get("/evaluation"))["explanations"]
    assert _assert_private(client.get("/activity")) == {"items": [], "total": 0}


def test_live_lab_redacts_person_and_phone_in_success_and_error(dashboard_client):
    client, _ = dashboard_client
    text = f"Handpump se paani nahi aa raha. Team ke paas spare part hi nahi tha. | {PII}"
    result = _assert_private(client.post("/complaint-lab/analyze", json={"text": text}))
    assert {"PERSON", "PHONE"} <= set(result["redaction_tags"])
    assert "[PERSON]" in result["redacted_text"] and "[PHONE]" in result["redacted_text"]
    assert "PARTS_MATERIAL_SHORTAGE" in {cause["cause_code"] for cause in result["cause_evidence"]}
    assert all("text_redacted" in neighbor for neighbor in result["nearest"])
    _assert_private(client.post("/complaint-lab/analyze", json={"text": {"private": PII}}), 422)
    _assert_private(
        client.post("/complaint-lab/analyze", json={"text": text, "created_at": PII}), 422
    )
    _assert_private(client.get("/hotspots/not-found", params={"private": PII}), 404)


def test_short_lab_text_uses_phrases_without_a_confidence_score(dashboard_client):
    client, _ = dashboard_client
    no_supply = "public_health_engineering/supply_timing/interruption"
    expected = {
        "paani nahi": no_supply,
        "PANI NAHI!": no_supply,
        "पानी नहीं": no_supply,
        "nal band": no_supply,
        "nal mein paani nahi": no_supply,
        "supply band": no_supply,
        "pani nahi aa raha": no_supply,
        "nal kharab": None,
        "help please": None,
        "pipe leak": "public_health_engineering/pipeline/leak",
    }
    for text, category in expected.items():
        result = _assert_private(client.post("/complaint-lab/analyze", json={"text": text}))
        assert result["category"] == category, text
        assert result["confidence"] is None, text


def test_decisions_are_redacted_persisted_and_visible_in_activity(dashboard_client):
    client, database = dashboard_client
    case_path = f"/hotspots/{HOTSPOT_ID}"
    recommendation = _assert_private(client.get(case_path))["recommendations"][0]
    assert recommendation["status"] == "proposed"
    path = f"/recommendations/{recommendation['id']}/decision"
    waiting = _assert_private(client.get("/overview"))["counts"]["recommendations_awaiting"]

    _assert_private(client.post(path, json={"decision": "reject", "reason": "   "}), 422)
    _assert_private(client.post(path, json={"decision": PII}), 422)
    _assert_private(
        client.post("/recommendations/unknown/decision", json={"decision": "accept"}), 404
    )
    rejected = _assert_private(client.post(path, json={"decision": "Reject", "reason": PII}), 201)
    assert rejected["decision"] == "reject"
    assert "[PERSON]" in rejected["reason"] and "[PHONE]" in rejected["reason"]
    modified = _assert_private(
        client.post(path, json={"decision": "Modify", "modification": f"Check stores | {PII}"}), 201
    )
    accepted = _assert_private(client.post(path, json={"decision": "Accept"}), 201)

    activity = _assert_private(client.get("/activity", params={"limit": 2}))
    assert activity == {"items": [accepted, modified], "total": 3}
    assert _assert_private(client.get("/activity", params={"offset": 2}))["items"] == [rejected]
    assert _assert_private(client.get(case_path))["recommendations"][0]["status"] == "accepted"
    assert (
        _assert_private(client.get("/overview"))["counts"]["recommendations_awaiting"]
        == waiting - 1
    )

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT user_id, payload_json FROM audit_log ORDER BY id"
        ).fetchall()
    assert len(rows) == 3 and all(user_id is None for user_id, _ in rows)
    assert all(NAME.casefold() not in value.casefold() and PHONE not in value for _, value in rows)
