"""In-memory stand-ins for the repositories behind the gate, so it can be tested without a database.

``World`` takes the place of the database engine. As in the database, the trading state can be
locked by one user at a time, and everything done under the lock is kept only if nothing raises.
Unlike the database, it has no triggers: whatever it stores, the gate let through.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, cast

import numpy as np
import pytest
from sqlalchemy import Connection, Engine

from execution_engine import gate
from execution_engine.contracts import (
    AccountValue,
    Approval,
    Books,
    Fill,
    Order,
    OrderState,
    Split,
)
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.persistence import CashKind
from portfolio_optimization.artifacts import PortfolioRecord
from risk_engine import service
from risk_engine.account import AccountHistory
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.trading_state import Cause, StateEvent, TradingStateUnreadable, next_event


@dataclass
class Records:
    """Everything that one transaction can change."""

    events: list[StateEvent] = field(default_factory=list)
    trips: list[TripRecord] = field(default_factory=list)
    resets: dict[str, ResetRecord] = field(default_factory=dict)
    approvals: dict[str, Approval] = field(default_factory=dict)
    orders: dict[str, OrderState] = field(default_factory=dict)
    cancellations: dict[str, str] = field(default_factory=dict)
    fills: list[Fill] = field(default_factory=list)
    cash: list[tuple[datetime, CashKind, Decimal]] = field(default_factory=list)
    splits: list[tuple[datetime, Split]] = field(default_factory=list)
    accounts: list[AccountValue] = field(default_factory=list)
    broker: dict[str, Any] | None = None
    liquidations: list[Liquidation] = field(default_factory=list)
    results: dict[str, LiquidationResult] = field(default_factory=dict)

    @property
    def open_trips(self) -> tuple[TripRecord, ...]:
        return tuple(trip for trip in self.trips if trip.trip_key not in self.resets)


class World:
    """``portfolios`` and ``decisions`` are stored by portfolio key, and are never changed."""

    def __init__(self) -> None:
        self.records = Records()
        self.portfolios: dict[str, PortfolioRecord] = {}
        self.decisions: dict[str, DecisionRecord] = {}
        self.readable = True
        self._lock = threading.Lock()

    @property
    def engine(self) -> Engine:
        return cast(Engine, self)

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """Reads without the lock, as ``Engine.connect`` does."""

        yield cast(Connection, self.records)

    @contextmanager
    def transaction(self) -> Iterator[Records]:
        """A copy of the records, kept at the end unless something raises."""

        # A test that locks twice by mistake should fail and not wait forever.
        if not self._lock.acquire(timeout=20):
            raise RuntimeError("the trading state is still locked")
        try:
            working = copy.deepcopy(self.records)
            yield working
            self.records = working
        finally:
            self._lock.release()


def _world(engine: Engine) -> World:
    return cast(World, engine)


class FakeLockedState:
    def __init__(self, records: Records) -> None:
        self._records = records
        self.connection = cast(Connection, records)

    @property
    def state(self) -> StateEvent | None:
        return self._records.events[-1] if self._records.events else None

    def append(
        self,
        cause: Cause,
        session: datetime,
        reason: str,
        *,
        person: str | None = None,
        trip_key: str | None = None,
    ) -> StateEvent:
        event = next_event(self.state, cause, session, reason, person=person, trip_key=trip_key)
        self._records.events.append(event)
        return event

    def open_trips(self) -> tuple[TripRecord, ...]:
        return self._records.open_trips

    def save_reset(self, record: ResetRecord) -> bool:
        new = record.trip.trip_key not in self._records.resets
        self._records.resets.setdefault(record.trip.trip_key, record)
        return new


class FakeTradingStateRepository:
    def __init__(self, engine: Engine) -> None:
        self._world = _world(engine)

    @contextmanager
    def locked(self) -> Iterator[FakeLockedState]:
        with self._world.transaction() as records:
            if not self._world.readable:
                raise TradingStateUnreadable("entry 0 does not match its identity")
            yield FakeLockedState(records)

    def current(self) -> StateEvent | None:
        events = self._world.records.events
        return events[-1] if events else None


class FakeRiskRepository:
    def __init__(self, engine: Engine) -> None:
        self._world = _world(engine)

    def load_decision(self, portfolio_key: str) -> DecisionRecord:
        return self._world.decisions[portfolio_key]

    def is_accepted(self, portfolio_key: str) -> bool | None:
        record = self._world.decisions.get(portfolio_key)
        return None if record is None else record.decision.accepted

    def save_trip(self, record: TripRecord) -> bool:
        """Also halts trading in the same transaction, if the account was opened."""

        with self._world.transaction() as records:
            if record in records.trips:
                return False
            records.trips.append(record)
            if records.events:
                FakeLockedState(records).append(
                    "kill_switch", record.session, "drawdown", trip_key=record.trip_key
                )
        return True

    def open_trips(self, as_of: datetime) -> tuple[TripRecord, ...]:
        return tuple(trip for trip in self._world.records.open_trips if trip.session <= as_of)

    def latest_event(self, family_key: str, as_of: datetime) -> TripRecord | ResetRecord | None:
        """The open trip of a family, or else its last reset."""

        for trip in self.open_trips(as_of):
            if trip.family_key == family_key:
                return trip
        resets = self._world.records.resets.values()
        own = [item for item in resets if item.trip.family_key == family_key]
        return own[-1] if own else None


class FakePortfolioRepository:
    def __init__(self, engine: Engine) -> None:
        self._world = _world(engine)

    def load(self, portfolio_key: str) -> PortfolioRecord:
        return self._world.portfolios[portfolio_key]


class FakeExecutionRepository:
    def __init__(self, connection: Connection) -> None:
        self._records = cast(Records, connection)

    def save_approval(self, approval: Approval, orders: Sequence[Order]) -> None:
        if self.is_submitted(approval.purpose, approval.source_key):
            raise ValueError("there is already an approval for this purpose and source")
        self._records.approvals[approval.approval_key] = approval
        for order in orders:
            self._records.orders[order.order_key] = OrderState(order)

    def load_approval(self, approval_key: str) -> Approval:
        return self._records.approvals[approval_key]

    def is_submitted(self, purpose: str, source_key: str) -> bool:
        stored = self._records.approvals.values()
        return any((item.purpose, item.source_key) == (purpose, source_key) for item in stored)

    def save_fills(self, fills: Sequence[Fill]) -> None:
        for fill in fills:
            state = self._records.orders[fill.order_key]
            self._records.orders[fill.order_key] = state.after_fill(fill.quantity)
            self._records.fills.append(fill)

    def save_cancellation(self, order_key: str, session: datetime, reason: str) -> None:
        self._records.orders[order_key] = self._records.orders[order_key].after_cancellation()
        self._records.cancellations[order_key] = reason

    def orders(self, *, open_only: bool = False) -> tuple[OrderState, ...]:
        states = self._records.orders.values()
        return tuple(item for item in states if item.status == "open" or not open_only)

    def known(self, order_keys: Collection[str]) -> frozenset[str]:
        return frozenset(order_keys) & self._records.orders.keys()

    def fills(self, order_key: str) -> tuple[Fill, ...]:
        return tuple(fill for fill in self._records.fills if fill.order_key == order_key)

    def save_cash(self, session: datetime, kind: CashKind, amount: Decimal) -> None:
        self._records.cash.append((session, kind, amount))

    def save_split(self, session: datetime, split: Split) -> None:
        if split.instrument_id not in self.books().positions:
            raise ValueError("only what is held can be split")
        self._records.splits.append((session, split))

    def split_since(self, session: datetime) -> tuple[int, ...]:
        found = {split.instrument_id for day, split in self._records.splits if day > session}
        return tuple(sorted(found))

    def books(self) -> Books:
        """Replays everything in order, where the database adds up differences."""

        cash = sum((amount for _, _, amount in self._records.cash), Decimal(0))
        positions: dict[int, int] = {}
        steps: list[tuple[datetime, int, Split | Fill]] = [
            *((session, 0, split) for session, split in self._records.splits),
            *((fill.session, 1, fill) for fill in self._records.fills),
        ]
        for _, _, step in sorted(steps, key=lambda step: step[:2]):
            item = step.instrument_id
            held = positions.get(item, 0)
            if isinstance(step, Split):
                positions[item], paid = step.convert(held)
                cash += paid
            else:
                positions[item] = held + step.signed_quantity
                cash += step.cash_change
        return Books(cash, {item: count for item, count in positions.items() if count})

    def save_account(self, value: AccountValue) -> None:
        last = self.last_account()
        if last is not None and value.session <= last.session:
            raise ValueError("the account can only be stored for a later close")
        self._records.accounts.append(value)

    def last_account(self) -> AccountValue | None:
        return self._records.accounts[-1] if self._records.accounts else None

    def save_broker(self, session: datetime, state: Mapping[str, Any]) -> None:
        self._records.broker = json.loads(json.dumps(state, allow_nan=False))

    def load_broker(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._records.broker)

    def save_liquidation(self, liquidation: Liquidation) -> None:
        self._records.liquidations.append(liquidation)

    def open_liquidation(self) -> Liquidation | None:
        results = self._records.results
        for item in self._records.liquidations:
            if item.liquidation_key not in results:
                return item
        return None

    def save_liquidation_result(self, result: LiquidationResult) -> None:
        if result.liquidation_key in self._records.results:
            raise ValueError("this liquidation already has a result")
        self._records.results[result.liquidation_key] = result


def read_account(engine: Engine, as_of: datetime) -> AccountHistory | None:
    accounts = [item for item in _world(engine).records.accounts if item.session <= as_of]
    if not accounts:
        return None
    last = accounts[-1]
    held = last.books.positions.items()
    return AccountHistory(
        sessions=tuple(item.session for item in accounts),
        values=np.array([float(item.value) for item in accounts]),
        positions={item: float(count * last.prices[item]) for item, count in held},
        cash=float(last.books.cash),
    )


def install(monkeypatch: pytest.MonkeyPatch) -> World:
    """An empty world that ``Gate(world.engine, settings)`` works on."""

    monkeypatch.setattr(gate, "TradingStateRepository", FakeTradingStateRepository)
    monkeypatch.setattr(gate, "ExecutionRepository", FakeExecutionRepository)
    monkeypatch.setattr(gate, "PortfolioRepository", FakePortfolioRepository)
    # The gate asks ``require_accepted``, which reads the decision with this one.
    monkeypatch.setattr(service, "RiskRepository", FakeRiskRepository)
    return World()
