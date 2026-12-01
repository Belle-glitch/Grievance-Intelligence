"""Configuration and connection handling for local SQLite app state."""

import os
from pathlib import Path
from sqlite3 import Connection as SQLiteConnection

import yaml
from sqlalchemy import URL, Connection, Engine, create_engine, event

REPO_ROOT = Path(__file__).resolve().parents[2]


def database_path() -> Path:
    override = os.environ.get("DASHBOARD_DATABASE_PATH")
    if override:
        return Path(override).resolve()
    with (REPO_ROOT / "config.yaml").open(encoding="utf-8") as config:
        return REPO_ROOT / yaml.safe_load(config)["paths"]["database"]


def create_database_engine(path: Path) -> Engine:
    engine = create_engine(URL.create("sqlite", database=str(path)))

    @event.listens_for(engine, "connect")
    def configure_connection(connection: SQLiteConnection, _: object) -> None:
        # SQLAlchemy emits BEGIN explicitly so SQLite includes DDL in transactions.
        connection.isolation_level = None
        connection.execute("PRAGMA foreign_keys = ON")

    @event.listens_for(engine, "begin")
    def begin_transaction(connection: Connection) -> None:
        connection.exec_driver_sql("BEGIN")

    return engine
