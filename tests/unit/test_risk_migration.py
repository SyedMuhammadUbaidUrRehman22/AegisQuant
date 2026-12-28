"""Render the Stage 7 migrations offline without claiming online PostgreSQL execution."""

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
        (command.upgrade, "20261228_08:20261228_10"),
        (command.downgrade, "20261228_10:20261228_08"),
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
    statement = created[0]
    # Revision 10 replaces a constraint, and the code has the new one.
    for name, condition in re.findall(
        rf"ALTER TABLE {table.name} ADD CONSTRAINT (\w+) (CHECK .*);", upgrade
    ):
        statement, replaced = re.subn(
            rf"CONSTRAINT {name} CHECK .*", f"CONSTRAINT {name} {condition}", statement
        )
        assert replaced == 1
    assert _lines(statement) == _lines(str(CreateTable(table).compile(dialect=dialect)))
    assert not table.indexes


def test_downgrade_keeps_stored_decisions_and_the_old_rules(migration: tuple[str, str]) -> None:
    upgrade, downgrade = migration
    created = re.search(r"CONSTRAINT ck_risk_checks_rule_known (CHECK .*),", upgrade)
    assert created is not None and "input_data" not in created[1]
    assert f"ADD CONSTRAINT ck_risk_checks_rule_known {created[1]} NOT VALID;" in downgrade


def test_downgrade_drops_tables_before_those_they_refer_to(migration: tuple[str, str]) -> None:
    _, downgrade = migration
    assert re.findall(r"DROP TABLE (\w+)", downgrade) == [
        "kill_switch_resets",
        "kill_switch_trips",
        "risk_checks",
        "risk_measures",
        "risk_decisions",
    ]
