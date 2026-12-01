from datetime import UTC
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def synthetic_small(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from backend.datagen.generate import generate

    directory = tmp_path_factory.mktemp("synthetic") / "small"
    return generate("small", directory)


@pytest.fixture(scope="session")
def complaint_rows(synthetic_small: Path) -> list[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(synthetic_small / "complaints.parquet")
    timestamps = [field for field in table.schema if pa.types.is_timestamp(field.type)]
    assert timestamps and all(field.type == pa.timestamp("ms", "UTC") for field in timestamps)
    assert table["created_at"][0].as_py().utcoffset().total_seconds() == 0

    # Apply the validated UTC offset in Python to avoid Arrow's per-value zone lookup on Windows.
    for field in timestamps:
        index = table.schema.get_field_index(field.name)
        column = table.column(index).cast(pa.timestamp("ms"))
        table = table.set_column(index, field.name, column)
    rows = table.to_pylist()
    for row in rows:
        for field in timestamps:
            if row[field.name] is not None:
                row[field.name] = row[field.name].replace(tzinfo=UTC)
    return rows
