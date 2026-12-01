"""Run the actual Alembic migration on disposable databases."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect
from sqlalchemy.exc import IntegrityError

from backend.app.db import REPO_ROOT, create_database_engine

SCHEMA = {
    "complaints": (
        "id created_at district block ward_cell dept service issue_type channel lang_style "
        "text_redacted status closed_at closure_remark_redacted reopened_flag reopen_count "
        "transfer_count thread_id"
    ),
    "threads": "thread_id kind first_at last_at n_complaints",
    "hotspots": "hotspot_id service location_key period repeat_count repeat_rate severity status",
    "cause_findings": (
        "finding_id hotspot_id cause_code confidence evidence_json generated_at model_version"
    ),
    "interventions_library": (
        "code title description cause_codes owner_role effort standard_ref_note"
    ),
    "recommendations": (
        "rec_id finding_id intervention_code rank_score status decided_by decided_at reason"
    ),
    "actions": "action_id rec_id started_at due_at closed_at status",
    "impact_results": (
        "action_id pre_rate post_rate control_pre control_post did_estimate ci_low ci_high "
        "computed_at"
    ),
    "users": "id name role district_scope dept_scope",
    "audit_log": "id ts user_id event object_ref payload_json prev_hash hash",
}


@pytest.fixture
def migration_config(tmp_path: Path) -> Config:
    config = Config(str(REPO_ROOT / "backend" / "alembic.ini"))
    config.attributes["database_path"] = tmp_path / "state" / "app.sqlite3"
    return config


@pytest.fixture
def migrated_engine(migration_config: Config) -> Iterator[Engine]:
    command.upgrade(migration_config, "head")
    engine = create_database_engine(migration_config.attributes["database_path"])
    try:
        yield engine
    finally:
        engine.dispose()


def test_upgrade_creates_core_schema(migrated_engine: Engine) -> None:
    schema = inspect(migrated_engine)
    assert set(schema.get_table_names()) == {*SCHEMA, "alembic_version"}
    for table, columns in SCHEMA.items():
        assert [item["name"] for item in schema.get_columns(table)] == columns.split()

    with migrated_engine.connect() as connection:
        version = connection.exec_driver_sql("SELECT version_num FROM alembic_version")
        assert version.scalar_one() == "0001_initial"


def test_upgrade_can_rerun_without_discarding_rows(
    migration_config: Config, migrated_engine: Engine
) -> None:
    with migrated_engine.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO users (id, name, role) VALUES ('demo', 'Demo auditor', 'auditor')"
        )

    command.upgrade(migration_config, "head")

    with migrated_engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT id FROM users").scalar_one() == "demo"


def test_sqlite_enforces_links_and_allowed_thread_kinds(migrated_engine: Engine) -> None:
    with migrated_engine.begin() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
            connection.exec_driver_sql(
                "INSERT INTO actions (action_id, rec_id, due_at, status) "
                "VALUES ('action-1', 'missing-rec', '2025-01-10', 'open')"
            )
        with pytest.raises(IntegrityError, match="ck_threads_kind"):
            connection.exec_driver_sql(
                "INSERT INTO threads (thread_id, kind, first_at, last_at, n_complaints) "
                "VALUES ('thread-1', 'unknown', '2025-01-01', '2025-01-02', 2)"
            )
