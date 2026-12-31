"""Render the Stage 8 migration offline without claiming online PostgreSQL execution."""

import re
from io import StringIO
from typing import get_args

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Table, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import psycopg
from sqlalchemy.schema import CreateTable

from execution_engine.tables import (
    account_cash_movements,
    account_positions,
    account_splits,
    account_values,
    execution_approvals,
    execution_fills,
    execution_order_events,
    execution_orders,
    liquidation_results,
    liquidations,
    simulated_broker_states,
)
from risk_engine.contracts import Outcome
from risk_engine.tables import (
    kill_switch_resets,
    kill_switch_trips,
    risk_checks,
    risk_decisions,
    risk_measures,
    trading_state_events,
)
from risk_engine.trading_state import TRANSITIONS
from tests.unit.test_portfolio_migration import _lines

TABLES = (
    trading_state_events,
    execution_approvals,
    execution_orders,
    execution_order_events,
    execution_fills,
    account_cash_movements,
    account_splits,
    account_values,
    account_positions,
    liquidations,
    liquidation_results,
    simulated_broker_states,
)
RISK_TABLES = (
    risk_decisions,
    risk_measures,
    risk_checks,
    kill_switch_trips,
    kill_switch_resets,
)


@pytest.fixture
def migration(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """The SQL of the upgrade and of the downgrade."""

    monkeypatch.setenv(
        "AEGISQUANT_DATABASE_URL", "postgresql+psycopg://offline:offline@localhost/unused"
    )
    scripts = []
    for move, revisions in (
        (command.upgrade, "20261228_10:20261231_11"),
        (command.downgrade, "20261231_11:20261228_10"),
    ):
        output = StringIO()
        move(Config("alembic.ini", output_buffer=output), revisions, sql=True)
        scripts.append(output.getvalue())
    return scripts[0], scripts[1]


def _function(upgrade: str, name: str) -> str:
    found = re.search(rf"CREATE FUNCTION {name}\(.*?\$\$;", upgrade, re.DOTALL)
    assert found is not None
    return found[0]


@pytest.mark.parametrize("table", TABLES, ids=lambda table: table.name)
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


def test_the_database_allows_exactly_the_transitions_of_the_code(
    migration: tuple[str, str],
) -> None:
    trigger = _function(migration[0], "check_trading_state_event")
    written = re.findall(r"\('(\w+)', (?:'(\w+)'|NULL), '(\w+)'\)", trigger)
    allowed = [
        (cause, before or "", after)
        for cause, changes in TRANSITIONS.items()
        for before, after in changes.items()
    ]
    assert sorted(written) == sorted(allowed)


def test_the_database_allows_each_purpose_only_in_its_states(migration: tuple[str, str]) -> None:
    rule = _function(migration[0], "require_allowed_purpose")
    assert set(re.findall(r"\('(\w+)', '(\w+)'\)", rule)) == {
        ("rebalance", "active"),
        ("risk_reduction", "active"),
        ("risk_reduction", "halted"),
        ("liquidation", "liquidating"),
    }


def test_the_database_wants_a_verdict_that_the_code_calls_accepted(
    migration: tuple[str, str],
) -> None:
    trigger = _function(migration[0], "check_execution_approval")
    written = re.search(r"outcome IN \((.*?)\)", trigger)
    assert written is not None
    assert set(re.findall(r"\w+", written[1])) == set(get_args(Outcome)) - {"vetoed"}


def test_the_functions_reach_the_database_as_they_are_written(migration: tuple[str, str]) -> None:
    """SQLAlchemy reads ``:name`` as a parameter, and the driver reads ``%``."""

    functions = re.findall(r"CREATE FUNCTION .*?\$\$;", migration[0], re.DOTALL)
    assert len(functions) == 9
    for function in functions:
        dialect = psycopg.dialect()  # type: ignore[no-untyped-call]
        sent = text(function).compile(dialect=dialect)
        assert not sent.params
        assert str(sent).replace("%%", "%") == function
        assert "%" not in str(sent).replace("%%", "")


def test_the_lock_comes_before_the_state_is_read(migration: tuple[str, str]) -> None:
    """Otherwise a halt could be committed between reading the state and storing the order."""

    rule = _function(migration[0], "require_allowed_purpose")
    assert rule.index("PERFORM lock_trading_state()") < rule.index("SELECT")
    for name in ("check_execution_approval", "check_execution_order"):
        trigger = _function(migration[0], name)
        locked = trigger.index("PERFORM require_allowed_purpose(NEW.purpose)")
        assert locked < trigger.index("FROM trading_state_events")
    assert "PERFORM require_allowed_purpose(" in _function(migration[0], "check_execution_fill")
    lock = _function(migration[0], "lock_trading_state")
    assert "LOCK TABLE trading_state_events IN SHARE ROW EXCLUSIVE MODE" in lock


def test_every_table_refuses_changes_and_the_right_ones_check_new_rows(
    migration: tuple[str, str],
) -> None:
    upgrade, _ = migration
    row = r"FOR EACH ROW EXECUTE FUNCTION (\w+)\(\)"
    kept = re.findall(rf"BEFORE UPDATE OR DELETE ON (\w+) {row}", upgrade)
    assert kept == [(table.name, "refuse_row_change") for table in (*RISK_TABLES, *TABLES)]
    assert re.findall(rf"BEFORE INSERT ON (\w+) {row}", upgrade) == [
        ("trading_state_events", "check_trading_state_event"),
        ("execution_approvals", "check_execution_approval"),
        ("execution_orders", "check_execution_order"),
        ("execution_fills", "check_execution_fill"),
        ("liquidations", "check_liquidation"),
    ]


def test_downgrade_drops_everything_after_what_depends_on_it(migration: tuple[str, str]) -> None:
    upgrade, downgrade = migration
    assert re.findall(r"DROP TABLE (\w+)", downgrade) == [t.name for t in reversed(TABLES)]
    created = re.findall(r"CREATE FUNCTION (\w+)", upgrade)
    assert sorted(re.findall(r"DROP FUNCTION (\w+)", downgrade)) == sorted(created)
    # The triggers use the functions. They go with their tables, except where the table stays.
    assert re.findall(r"DROP TRIGGER keep_rows ON (\w+)", downgrade) == [
        t.name for t in RISK_TABLES
    ]
    for last in ("DROP TABLE", "DROP TRIGGER"):
        assert downgrade.rindex(last) < downgrade.index("DROP FUNCTION")
