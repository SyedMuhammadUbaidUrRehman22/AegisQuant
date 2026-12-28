"""Render the Stage 6 migration offline without claiming online PostgreSQL execution."""

import logging
import re
from io import StringIO

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex, CreateTable

from portfolio_optimization.tables import portfolio_runs, portfolio_weights


@pytest.fixture
def migration(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """The SQL of the upgrade and of the downgrade."""

    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    scripts = []
    for move, revisions in (
        (command.upgrade, "20261224_07:20261228_08"),
        (command.downgrade, "20261228_08:20261224_07"),
    ):
        output = StringIO()
        move(Config("alembic.ini", output_buffer=output), revisions, sql=True)
        scripts.append(output.getvalue())
    return scripts[0], scripts[1]


def _lines(statement: str) -> list[str]:
    """Columns and constraints of a CREATE TABLE, whatever their order."""

    return sorted(line.strip().rstrip(",") for line in statement.strip().splitlines())


@pytest.mark.parametrize("table", [portfolio_runs, portfolio_weights], ids=lambda t: t.name)
def test_migration_creates_the_tables_the_code_uses(
    migration: tuple[str, str], table: Table
) -> None:
    upgrade, _ = migration
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    created = re.search(rf"CREATE TABLE {table.name} \(.*?\n\)", upgrade, re.DOTALL)
    assert created is not None
    assert _lines(created[0]) == _lines(str(CreateTable(table).compile(dialect=dialect)))
    for index in table.indexes:
        assert f"{CreateIndex(index).compile(dialect=dialect)};" in upgrade


def test_downgrade_drops_the_weights_before_their_runs(migration: tuple[str, str]) -> None:
    _, downgrade = migration
    weights = downgrade.index("DROP TABLE portfolio_weights")
    assert weights < downgrade.index("DROP TABLE portfolio_runs")


def test_migrations_leave_existing_loggers_on(request: pytest.FixtureRequest) -> None:
    logger = logging.getLogger("portfolio_optimization.created_before_the_migration")
    request.getfixturevalue("migration")
    assert not logger.disabled
