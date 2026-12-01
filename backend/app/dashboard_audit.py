"""Store redacted dashboard decisions in the local append-only audit log."""

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from backend.nlp.redact import redact_text

from .db import database_path

DECISION_EVENT = "recommendation.decision"
DECISIONS = frozenset({"accept", "modify", "reject"})
_ACTIVITY_COLUMNS = "id, ts, object_ref, payload_json"
_RECOMMENDATION_ID = re.compile(r"HS-[a-z][a-z0-9_]*-[A-Z][A-Z0-9]*-[0-9]{2}--[A-Z][A-Z0-9_]*")
_DECISION_FILTER = "event = ? AND is_dashboard_recommendation(object_ref)"


def _valid_recommendation_id(value: object) -> bool:
    return (
        isinstance(value, str) and len(value) <= 160 and bool(_RECOMMENDATION_ID.fullmatch(value))
    )


def _connect(db_path: Path | None) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path if db_path is not None else database_path(), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.create_function(
        "is_dashboard_recommendation", 1, _valid_recommendation_id, deterministic=True
    )
    return connection


def _redacted_note(note: object) -> str | None:
    cleaned = note.strip() if isinstance(note, str) else ""
    return redact_text(cleaned).text if cleaned else None


def _canonical_json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _activity(row: sqlite3.Row) -> dict:
    try:
        payload = json.loads(row["payload_json"])
        timestamp = datetime.fromisoformat(row["ts"])
    except (TypeError, ValueError):
        raise ValueError("The audit record is unreadable.") from None
    decision = payload.get("decision") if isinstance(payload, dict) else None
    if not isinstance(decision, str) or decision not in DECISIONS:
        raise ValueError("The audit record has an invalid decision.")
    timestamp = (
        timestamp.replace(tzinfo=UTC) if timestamp.tzinfo is None else timestamp.astimezone(UTC)
    )
    return {
        "id": row["id"],
        "timestamp": timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "event": DECISION_EVENT,
        "recommendation_id": row["object_ref"],
        "decision": decision,
        "reason": _redacted_note(payload.get("reason")),
        "modification": _redacted_note(payload.get("modification")),
    }


def record_decision(
    recommendation_id: str,
    decision: str,
    reason: str | None = None,
    modification: str | None = None,
    *,
    db_path: Path | None = None,
) -> dict:
    """Append a decision on a recommendation ID already checked by the caller."""
    if not _valid_recommendation_id(recommendation_id):
        raise ValueError("Invalid recommendation ID.")
    action = decision.strip().casefold()
    if action not in DECISIONS:
        raise ValueError("Choose Accept, Modify, or Reject.")
    reason = _redacted_note(reason)
    if action == "reject" and reason is None:
        raise ValueError("A reason is required to reject a recommendation.")
    payload = {"decision": action, "reason": reason, "modification": _redacted_note(modification)}

    with closing(_connect(db_path)) as connection, connection:
        # The write lock keeps concurrent appends from using the same predecessor.
        connection.execute("BEGIN IMMEDIATE")
        predecessor = connection.execute(
            "SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
        previous_hash = predecessor["hash"] if predecessor is not None else None
        timestamp = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        content = {
            "ts": timestamp,
            "event": DECISION_EVENT,
            "object_ref": recommendation_id,
            "payload": payload,
            "prev_hash": previous_hash,
        }
        digest = sha256(_canonical_json(content).encode("utf-8")).hexdigest()
        inserted = connection.execute(
            "INSERT INTO audit_log (ts, event, object_ref, payload_json, prev_hash, hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                timestamp,
                DECISION_EVENT,
                recommendation_id,
                _canonical_json(payload),
                previous_hash,
                digest,
            ),
        )
        row = connection.execute(
            f"SELECT {_ACTIVITY_COLUMNS} FROM audit_log WHERE id = ?", (inserted.lastrowid,)
        ).fetchone()
    return _activity(row)


def read_activity(*, limit: int = 50, offset: int = 0, db_path: Path | None = None) -> dict:
    """Read a newest-first page containing dashboard decisions only."""
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("BEGIN")
        count = connection.execute(
            f"SELECT COUNT(*) FROM audit_log WHERE {_DECISION_FILTER}", (DECISION_EVENT,)
        ).fetchone()[0]
        rows = connection.execute(
            f"SELECT {_ACTIVITY_COLUMNS} FROM audit_log WHERE {_DECISION_FILTER} "
            "ORDER BY id DESC LIMIT ? OFFSET ?",
            (DECISION_EVENT, limit, offset),
        ).fetchall()
    return {"items": [_activity(row) for row in rows], "total": count}


def latest_decisions(*, db_path: Path | None = None) -> dict[str, dict]:
    """Read the most recent decision for each recommendation."""
    with closing(_connect(db_path)) as connection:
        rows = connection.execute(
            f"SELECT {_ACTIVITY_COLUMNS} FROM audit_log WHERE id IN "
            f"(SELECT MAX(id) FROM audit_log WHERE {_DECISION_FILTER} GROUP BY object_ref)",
            (DECISION_EVENT,),
        ).fetchall()
    return {row["object_ref"]: _activity(row) for row in rows}
