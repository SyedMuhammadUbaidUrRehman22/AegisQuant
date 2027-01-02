"""Render the Stage 9 migration offline without claiming online PostgreSQL execution."""

import re
from io import StringIO

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from backtesting.tables import backtest_steps
from tests.unit.test_portfolio_migration import _lines


def _sql(move: object, revisions: str) -> str:
    output = StringIO()
    move(Config("alembic.ini", output_buffer=output), revisions, sql=True)  # type: ignore[operator]
    return output.getvalue()


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )


def test_migration_creates_the_table_the_code_uses() -> None:
    upgrade = _sql(command.upgrade, "20261231_11:20261231_12")
    created = re.search(r"CREATE TABLE backtest_steps \(.*?\n\)", upgrade, re.DOTALL)
    assert created is not None
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    assert _lines(created[0]) == _lines(str(CreateTable(backtest_steps).compile(dialect=dialect)))
    assert not backtest_steps.indexes
    assert (
        "BEFORE UPDATE OR DELETE ON backtest_steps "
        "FOR EACH ROW EXECUTE FUNCTION refuse_row_change()"
    ) in upgrade


def test_downgrade_drops_only_this_table() -> None:
    downgrade = _sql(command.downgrade, "20261231_12:20261231_11")
    assert re.findall(r"DROP \w+ \w+", downgrade) == ["DROP TABLE backtest_steps"]
