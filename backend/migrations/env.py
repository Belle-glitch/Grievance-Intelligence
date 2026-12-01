"""Run schema revisions against the configured SQLite database."""

from alembic import context

from backend.app.db import create_database_engine, database_path


def run_migrations() -> None:
    if context.is_offline_mode():
        context.configure(dialect_name="sqlite", literal_binds=True, transactional_ddl=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    path = context.config.attributes.get("database_path")
    if path is None:
        path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_database_engine(path)
    try:
        with engine.begin() as connection:
            context.configure(connection=connection, transactional_ddl=True)
            context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
