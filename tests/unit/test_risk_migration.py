"""Render the Stage 7 migration offline without claiming online PostgreSQL execution."""

import re
from io import StringIO

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from risk_engine.tables import (
    kill_switch_resets,
    kill_switch_trips,
    risk_checks,
    risk_decisions,
    risk_measures,
)
from tests.unit.test_portfolio_migration import _lines


@pytest.fixture
def migration(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """The SQL of the upgrade and of the downgrade."""

    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    scripts = []
    for move, revisions in (
        (command.upgrade, "20261228_08:20261228_09"),
        (command.downgrade, "20261228_09:20261228_08"),
    ):
        output = StringIO()
        move(Config("alembic.ini", output_buffer=output), revisions, sql=True)
        scripts.append(output.getvalue())
    return scripts[0], scripts[1]


@pytest.mark.parametrize(
    "table",
    [risk_decisions, risk_measures, risk_checks, kill_switch_trips, kill_switch_resets],
    ids=lambda table: table.name,
)
def test_migration_creates_the_tables_the_code_uses(
    migration: tuple[str, str], table: Table
) -> None:
    """The code takes the allowed names from the contract, so this also compares those."""

    upgrade, _ = migration
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    created = re.search(rf"CREATE TABLE {table.name} \(.*?\n\)", upgrade, re.DOTALL)
    assert created is not None
    assert _lines(created[0]) == _lines(str(CreateTable(table).compile(dialect=dialect)))
    assert not table.indexes


def test_downgrade_drops_tables_before_those_they_refer_to(migration: tuple[str, str]) -> None:
    _, downgrade = migration
    assert re.findall(r"DROP TABLE (\w+)", downgrade) == [
        "kill_switch_resets",
        "kill_switch_trips",
        "risk_checks",
        "risk_measures",
        "risk_decisions",
    ]
