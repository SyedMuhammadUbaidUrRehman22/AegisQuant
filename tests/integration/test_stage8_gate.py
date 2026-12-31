"""The gate on PostgreSQL: one transaction for the state, the orders and the broker's record."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest
from sqlalchemy import Engine

from config import load_settings
from execution_engine.broker import SimulatedBroker
from execution_engine.contracts import Liquidity, MarketBar, Order, Purpose, Side
from execution_engine.gate import Gate, OrderRefused, SessionResult
from execution_engine.liquidation import Liquidation, LiquidationResult, liquidation_orders
from execution_engine.persistence import ExecutionRepository
from execution_engine.tables import (
    execution_approvals,
    execution_fills,
    execution_orders,
    simulated_broker_states,
)
from risk_engine.account import ACCOUNT_KEY, Exposure
from risk_engine.artifacts import ResetRecord, TripRecord
from risk_engine.kill_switch import Trip
from risk_engine.persistence import RiskRepository, TradingStateRepository
from risk_engine.trading_state import Authorization
from tests.integration.test_stage5_scenarios import _count
from tests.integration.test_stage6_portfolios import AS_OF
from tests.integration.test_stage7_decisions import SAFE, SPREAD, _judge, _portfolio

pytestmark = pytest.mark.database
SETTINGS = load_settings("dev", environ={}).execution_engine
PERSON = Authorization("A. Person", "Losses reviewed")
PRICE = 100.0


def _day(day: int) -> datetime:
    return AS_OF + timedelta(days=day)


def _accepted(engine: Engine) -> tuple[str, int]:
    """A stored and accepted portfolio of day 0, and the instrument with its largest weight."""

    portfolio = _portfolio(engine)
    record = _judge(portfolio, weights=SPREAD, proposed=SAFE, held=())
    assert record.decision.accepted
    RiskRepository(engine).save_decision(record)
    largest = int(np.argmax(portfolio.target.weights))
    return portfolio.portfolio_key, portfolio.problem.instrument_ids[largest]


def _order(
    key: str,
    item: int,
    quantity: int,
    day: int = 0,
    side: Side = "buy",
    purpose: Purpose = "rebalance",
) -> Order:
    return Order(item, side, quantity, purpose, "twap", _day(day), PRICE, key)


def _settle(gate: Gate, item: int, day: int) -> SessionResult:
    bar = MarketBar(item, _day(day), PRICE, PRICE, 1_000_000, dividend=0.25)
    known = Liquidity(item, PRICE, 0.01, 1e6)
    return gate.settle({item: bar}, {item: known}, _day(day))


def _measure(dollars: Mapping[int, float]) -> Exposure:
    gross = sum(dollars.values())
    return Exposure(gross, 0.02 * gross, 0.03 * gross)


def _trip(engine: Engine, day: int) -> TripRecord:
    record = TripRecord(ACCOUNT_KEY, 1, Trip(_day(day), 1 / 6), 0.15, "c" * 64)
    assert RiskRepository(engine).save_trip(record)
    return record


def test_the_whole_way_from_a_purchase_to_a_liquidation(clean_engine: Engine) -> None:
    gate, (key, item) = Gate(clean_engine, SETTINGS), _accepted(clean_engine)
    gate.open_account(_day(0))
    gate.submit_rebalance(key, [_order(key, item, 1_000)])
    bought = _settle(gate, item, 1)
    assert bought.value.books.positions == {item: 1_000} and bought.differences == ()

    _trip(clean_engine, 1)
    with pytest.raises(OrderRefused, match="trading is halted"):
        gate.submit_rebalance(key, [_order(key, item, 1)])
    sale = _order("e" * 64, item, 200, 1, "sell", "risk_reduction")
    gate.submit_reduction([sale], PERSON, _measure)
    reduced = _settle(gate, item, 2)
    assert reduced.value.books.positions == {item: 800} and reduced.state.state == "halted"
    assert gate.compare_books() == ()

    started = Liquidation(_day(2), PERSON, SETTINGS.liquidation, {item: 800}, 80_000.0, None)
    sales = liquidation_orders(started, {}, SETTINGS, prices={item: PRICE})
    gate.begin_liquidation(started, sales)
    sold = _settle(gate, item, 3)
    assert sold.value.books.positions == {} and sold.state.state == "liquidating"
    result = LiquidationResult(started.liquidation_key, _day(3), "completed", "Sold", 0.0, None)
    assert gate.end_liquidation(result).cause == "liquidation_completed"
    # What the broker reported is what our own rows add up to, dividends of two days included.
    with clean_engine.connect() as connection:
        records = ExecutionRepository(connection)
        assert records.books() == sold.value.books
        assert {state.status for state in records.orders()} == {"filled"}


def test_a_trip_and_a_recovery_leave_an_old_portfolio_blocked(clean_engine: Engine) -> None:
    gate, (key, item) = Gate(clean_engine, SETTINGS), _accepted(clean_engine)
    gate.open_account(_day(0))
    trip = _trip(clean_engine, 0)
    with TradingStateRepository(clean_engine).locked() as locked:
        locked.save_reset(ResetRecord(trip, _day(0), PERSON.person, PERSON.reason))
        locked.append("recovery", _day(0), PERSON.reason, person=PERSON.person)
    with pytest.raises(OrderRefused, match="before the recovery"):
        gate.submit_rebalance(key, [_order(key, item, 1)])
    assert _count(clean_engine, execution_orders) == 0


def test_a_trip_waits_for_a_submission_and_then_blocks_its_orders(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate, (key, item) = Gate(clean_engine, SETTINGS), _accepted(clean_engine)
    gate.open_account(_day(0))
    other = threading.Thread(target=_trip, args=(clean_engine, 0))
    submit = SimulatedBroker.submit

    def interrupted(broker: SimulatedBroker, order: Order) -> None:
        other.start()
        other.join(timeout=0.5)
        assert other.is_alive(), "the trip did not wait for the lock"
        submit(broker, order)

    monkeypatch.setattr(SimulatedBroker, "submit", interrupted)
    gate.submit_rebalance(key, [_order(key, item, 10)])
    other.join(timeout=20)
    assert not other.is_alive()
    result = _settle(gate, item, 1)
    assert result.fills == () and len(result.cancelled) == 1
    assert result.state.cause == "kill_switch"
    assert _count(clean_engine, execution_fills) == 0


def test_a_submission_that_fails_at_the_end_leaves_no_trace(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate, (key, item) = Gate(clean_engine, SETTINGS), _accepted(clean_engine)
    gate.open_account(_day(0))

    def fail(_: SimulatedBroker, order: Order) -> None:
        raise RuntimeError(f"lost the connection at {order.instrument_id}")

    with monkeypatch.context() as patch:
        patch.setattr(SimulatedBroker, "submit", fail)
        with pytest.raises(RuntimeError, match="lost the connection"):
            gate.submit_rebalance(key, [_order(key, item, 10)])
    assert _count(clean_engine, execution_approvals) == _count(clean_engine, execution_orders) == 0
    assert _count(clean_engine, simulated_broker_states) == 1
    gate.submit_rebalance(key, [_order(key, item, 10)])
    with pytest.raises(OrderRefused, match="already sent"):
        gate.submit_rebalance(key, [_order(key, item, 10)])
    value = gate.open_account(_day(1))
    assert (value.session, value.value) == (_day(0), Decimal(1_000_000))
