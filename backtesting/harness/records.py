"""The records of a walk-forward run: what is stored about each step, and the digests in them.

A digest is computed from what the tables hold, not from what a step returned. A step that was
interrupted and done again therefore leaves the same record as one that was not.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Column, Date, Engine, Select, Table, func, insert, select

from backtesting.contracts import STEPS, Step, StepRecord
from backtesting.tables import backtest_steps
from data_pipeline.schema.tables import corporate_actions, ohlcv_bars
from execution_engine.contracts import utc_text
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
from feature_engineering.tables import feature_values
from monte_carlo.tables import scenario_runs, scenario_summaries
from portfolio_optimization.tables import portfolio_runs, portfolio_weights
from regime_detection.tables import regime_history, regime_models
from representation_learning.tables import forecast_models, forecasts
from risk_engine.tables import (
    kill_switch_resets,
    kill_switch_trips,
    risk_checks,
    risk_decisions,
    risk_measures,
    trading_state_events,
)

# When something was stored, and by which load. Two runs that did the same differ in these.
_NOT_COMPARED = frozenset({"created_at", "updated_at", "ingestion_run_id"})
# Any number does, as long as nothing else locks it. The lock is only for one database.
_RUN_LOCK = 20261231


@dataclass(frozen=True)
class Stored:
    """The rows of ``table`` that belong to a date, by the column ``time``.

    A table without a time of its own takes that of another, whose key it has as a column.
    """

    table: Table
    time: Column[Any]
    left_out: Collection[str] = ()


_ACCOUNT = (
    Stored(trading_state_events, trading_state_events.c.session),
    Stored(kill_switch_trips, kill_switch_trips.c.session),
    Stored(kill_switch_resets, kill_switch_resets.c.session),
    Stored(execution_approvals, execution_approvals.c.session),
    Stored(execution_orders, execution_orders.c.decided_at),
    Stored(execution_order_events, execution_order_events.c.session),
    Stored(execution_fills, execution_fills.c.session),
    Stored(account_cash_movements, account_cash_movements.c.session),
    Stored(account_splits, account_splits.c.session),
    Stored(account_values, account_values.c.session),
    Stored(account_positions, account_positions.c.session),
    Stored(liquidations, liquidations.c.session),
    Stored(liquidation_results, liquidation_results.c.session),
    # The state contains every order ever sent. Its key is a hash of it.
    Stored(simulated_broker_states, simulated_broker_states.c.session, ("state",)),
)
STORED: Mapping[Step, tuple[Stored, ...]] = {
    "prices": (
        # A bar is flagged by comparing it with the others of the same load.
        Stored(ohlcv_bars, ohlcv_bars.c.bar_end_at, ("quality_flags",)),
        Stored(corporate_actions, corporate_actions.c.effective_date),
    ),
    "features": (Stored(feature_values, feature_values.c.bar_end_at),),
    "regimes": (
        Stored(regime_models, regime_models.c.trained_through),
        Stored(regime_history, regime_history.c.bar_end_at),
    ),
    "account": _ACCOUNT,
    "forecasts": (
        Stored(forecast_models, forecast_models.c.trained_through),
        Stored(forecasts, forecasts.c.bar_end_at),
    ),
    "scenarios": (
        Stored(scenario_runs, scenario_runs.c.as_of),
        Stored(scenario_summaries, scenario_runs.c.as_of),
    ),
    "portfolio": (
        Stored(portfolio_runs, portfolio_runs.c.as_of),
        Stored(portfolio_weights, portfolio_runs.c.as_of),
    ),
    "risk_check": (
        Stored(risk_decisions, portfolio_runs.c.as_of),
        Stored(risk_measures, portfolio_runs.c.as_of),
        Stored(risk_checks, portfolio_runs.c.as_of),
    ),
    # The orders change the same tables as the account, after its record was made.
    "orders": _ACCOUNT,
}


class RunRecords:
    """The records of the one run that a database holds."""

    def __init__(self, engine: Engine, settings_hash: str) -> None:
        self._engine, self._settings_hash = engine, settings_hash

    @contextmanager
    def only_run(self) -> Iterator[None]:
        """Keep a second run out of the database. The lock ends with the process at the latest."""

        with self._engine.connect() as connection:
            connection.execution_options(isolation_level="AUTOCOMMIT")
            if not connection.scalar(select(func.pg_try_advisory_lock(_RUN_LOCK))):
                raise RuntimeError("another run is still working on this database")
            try:
                yield
            finally:
                connection.execute(select(func.pg_advisory_unlock(_RUN_LOCK)))

    def load(self) -> tuple[StepRecord, ...]:
        """All records so far, in the order of the run. Raises if they are from other settings."""

        with self._engine.connect() as connection:
            rows = connection.execute(select(backtest_steps)).all()
        if any(row.settings_hash != self._settings_hash for row in rows):
            raise ValueError(
                "the run in this database was started with other settings, so it cannot go on with "
                "these; use its settings again, or start a new run in an empty database"
            )
        records = (
            StepRecord(row.as_of, row.step, row.outcome, row.digest, row.reason) for row in rows
        )
        return tuple(sorted(records, key=lambda item: (item.as_of, STEPS.index(item.step))))

    def save(self, record: StepRecord) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                insert(backtest_steps).values(
                    as_of=record.as_of,
                    step=record.step,
                    outcome=record.outcome,
                    digest=record.digest,
                    reason=record.reason,
                    settings_hash=self._settings_hash,
                )
            )

    def digest(self, step: Step, after: datetime | None, through: datetime) -> str:
        """SHA-256 of what ``step`` stored for the time after ``after``, up to ``through``."""

        digest = hashlib.sha256()
        with self._engine.connect() as connection:
            for stored in STORED[step]:
                digest.update(f"{stored.table.name}\n".encode())
                for row in connection.execute(_rows(stored, after, through)):
                    text = json.dumps(list(row), sort_keys=True, allow_nan=False, default=_plain)
                    digest.update(f"{text}\n".encode())
        return digest.hexdigest()


def _rows(stored: Stored, after: datetime | None, through: datetime) -> Select[Any]:
    """The rows in the order of their primary key, so that it does not matter how they came in."""

    table, time = stored.table, stored.time
    left_out = _NOT_COMPARED.union(stored.left_out)
    statement = (
        select(*(column for column in table.c if column.name not in left_out))
        .where(time <= _as_stored(time, through))
        .order_by(*table.primary_key)
    )
    if time.table is not table:
        (key,) = time.table.primary_key
        statement = statement.where(table.c[key.name] == key)
    return statement if after is None else statement.where(time > _as_stored(time, after))


def _as_stored(column: Column[Any], close: datetime) -> datetime | date:
    return close.astimezone(UTC).date() if isinstance(column.type, Date) else close


def _plain(value: object) -> str:
    """What JSON has no type for. A ``Decimal`` keeps all its decimals."""

    if isinstance(value, datetime):
        return utc_text(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"{type(value).__name__} cannot be part of a digest")
