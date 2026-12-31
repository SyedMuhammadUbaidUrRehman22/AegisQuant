"""The digests of a run cover every table and every column that a step writes."""

from __future__ import annotations

import importlib
import json
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy.dialects import postgresql

from backtesting.contracts import STEPS
from backtesting.harness.records import STORED, Stored, _plain, _rows
from data_pipeline.schema.tables import metadata

# What the run finds in place or keeps about itself. No step writes these.
NOT_FROM_A_STEP = {
    "instruments",
    "instrument_source_symbols",
    "ingestion_runs",
    "backtest_steps",
}
EVERY = [(step, stored) for step in STEPS for stored in STORED[step]]
CLOSE = datetime(2024, 1, 3, 21, tzinfo=UTC)


def _sql(stored: Stored, after: datetime | None = CLOSE - timedelta(days=1)) -> str:
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    return str(_rows(stored, after, CLOSE).compile(dialect=dialect))


def test_every_table_of_the_database_belongs_to_a_step() -> None:
    """A new table without a digest could hide a leak."""

    for path in Path(".").glob("*/tables.py"):
        importlib.import_module(f"{path.parent.name}.tables")
    covered = {stored.table.name for _, stored in EVERY}
    assert covered == {table.name for table in metadata.sorted_tables} - NOT_FROM_A_STEP


def test_every_column_counts_unless_it_says_when_or_how_it_was_stored() -> None:
    left_out = {
        (stored.table.name, column.name)
        for _, stored in EVERY
        for column in stored.table.c
        if column not in set(_rows(stored, None, CLOSE).selected_columns)
    }
    technical = {"created_at", "updated_at", "ingestion_run_id"}
    assert {item for item in left_out if item[1] not in technical} == {
        ("ohlcv_bars", "quality_flags"),
        ("simulated_broker_states", "state"),
    }


@pytest.mark.parametrize(("step", "stored"), EVERY, ids=lambda item: getattr(item, "table", item))
def test_a_digest_reads_one_window_in_a_fixed_order(step: str, stored: Stored) -> None:
    del step
    sql, time = _sql(stored), f"{stored.time.table.name}.{stored.time.name}"
    assert f"{time} <= " in sql and f"{time} > " in sql
    assert f"{time} > " not in _sql(stored, None)
    key = ", ".join(f"{stored.table.name}.{item.name}" for item in stored.table.primary_key)
    assert sql.endswith(f"ORDER BY {key}")
    # A second table without a condition would repeat every row for every date.
    tables = sql[sql.index("FROM ") : sql.index("WHERE")].count(",") + 1
    joined = stored.time.table is not stored.table
    assert tables == (2 if joined else 1)
    key_name = next(iter(stored.time.table.primary_key)).name
    condition = f"{stored.table.name}.{key_name} = {stored.time.table.name}.{key_name}"
    assert (condition in sql) == joined


def test_values_are_written_without_losing_a_digit() -> None:
    eastern = timezone(timedelta(hours=-5))
    row = [Decimal("0.10"), date(2024, 1, 3), 0.1 + 0.2, None, datetime(2024, 1, 3, tzinfo=eastern)]
    assert json.loads(json.dumps(row, default=_plain)) == [
        "0.10",
        "2024-01-03",
        0.30000000000000004,
        None,
        "2024-01-03T05:00:00+00:00",
    ]
    with pytest.raises(TypeError, match="set cannot be part of a digest"):
        _plain({1})
