"""The gate, and every way around the kill switch that a hostile person would try.

The broker and the comparison of the books are the real ones. Only the storage is replaced, and it
has no triggers, so the gate has to stop everything alone. Costs are switched off, so that every
amount can be worked out by hand: stock 7 costs $100, bond 3 costs $50.
"""

from __future__ import annotations

import ast
import logging
import threading
from collections.abc import Iterator, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from config import load_settings
from execution_engine.broker import BrokerError, SimulatedBroker
from execution_engine.contracts import Books, Fill, Liquidity, MarketBar, Order, Purpose, Side
from execution_engine.gate import Gate, OrderRefused, SessionResult
from execution_engine.liquidation import Liquidation, LiquidationResult, liquidation_orders
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.contracts import TargetPortfolio
from risk_engine.account import ACCOUNT_KEY, Exposure
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.kill_switch import Trip
from risk_engine.trading_state import Authorization, TradingStateUnreadable
from tests.execution_fakes import FakeLockedState, FakeRiskRepository, World, install
from tests.unit.test_portfolio_artifacts import _problem, _record
from tests.unit.test_risk_limits import _judge

ROOT = Path(__file__).resolve().parents[2]
STOCK, BOND = 7, 3
PRICES = {STOCK: 100.0, BOND: 50.0}
PERSON = Authorization("A. Person", "The data look wrong")
SETTINGS = load_settings("dev", environ={}).execution_engine.model_copy(
    update={
        "volume_curve": (1.0,),
        "algorithm": "twap",
        "half_spread": 0.0,
        "temporary_impact": 0.0,
        "permanent_impact": 0.0,
    }
)


def _day(day: int) -> datetime:
    return datetime(2026, 9, 1, 20, tzinfo=UTC) + timedelta(days=day)


@pytest.fixture()
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install(monkeypatch)


@pytest.fixture()
def gate(world: World) -> Gate:
    """An account with $1,000,000, opened at the close of day 0."""

    gate = Gate(world.engine, SETTINGS)
    gate.open_account(_day(0))
    return gate


def _portfolio(world: World, day: int, *, accepted: bool = True, stock: float = 0.5) -> str:
    """Store a portfolio decided on ``day`` with its judgement, and return its key."""

    weights, covariance = np.array([stock, 1 - stock]), _problem().covariance
    record: PortfolioRecord = _record(
        problem=_problem(expected_returns=5.0 * covariance @ weights),
        target=TargetPortfolio((STOCK, BOND), weights, cash_weight=0.0, turnover=None),
        as_of=_day(day),
    )
    key = record.portfolio_key
    world.portfolios[key] = record
    world.decisions[key] = DecisionRecord(key, 1, {}, _judge(var=0.01 if accepted else 0.03))
    return key


def _order(
    source_key: str,
    day: int,
    item: int,
    quantity: int,
    side: Side = "buy",
    purpose: Purpose = "rebalance",
) -> Order:
    return Order(item, side, quantity, purpose, "twap", _day(day), PRICES[item], source_key)


def _purchases(key: str, day: int) -> list[Order]:
    """$490,000 of each, which leaves $20,000."""

    return [_order(key, day, STOCK, 4_900), _order(key, day, BOND, 9_800)]


def _reduction(day: int, item: int, quantity: int, source: str = "a") -> Order:
    return _order(source * 64, day, item, quantity, "sell", "risk_reduction")


def _settle(
    gate: Gate, day: int, *, volume: int = 1_000_000, prices: Mapping[int, float] = PRICES
) -> SessionResult:
    """One session at constant prices. An order can take 10% of ``volume``."""

    bars = {item: MarketBar(item, _day(day), at, at, volume) for item, at in prices.items()}
    known = {item: Liquidity(item, at, 0.01, volume) for item, at in prices.items()}
    return gate.settle(bars, known, _day(day))


def _measure(dollars: Mapping[int, float]) -> Exposure:
    """Stocks lose 2% on a bad day, and the bonds gain 1%."""

    risk = abs(0.02 * dollars.get(STOCK, 0.0) - 0.01 * dollars.get(BOND, 0.0))
    return Exposure(sum(dollars.values()), risk, 1.2 * risk)


def _trip(world: World, day: int) -> TripRecord:
    record = TripRecord(ACCOUNT_KEY, 2, Trip(_day(day), 0.16), 0.15, "d" * 64)
    FakeRiskRepository(world.engine).save_trip(record)
    return record


def _recover(world: World, trip: TripRecord, day: int) -> None:
    with world.transaction() as records:
        locked = FakeLockedState(records)
        locked.save_reset(ResetRecord(trip, _day(day), PERSON.person, PERSON.reason))
        locked.append("recovery", _day(day), PERSON.reason, person=PERSON.person)


def _invested(world: World, gate: Gate) -> None:
    """Hold 4,900 stocks and 9,800 bonds from the close of day 1 on."""

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _settle(gate, 1)


def _change_broker(world: World, **changes: Any) -> None:
    """Edit the broker's record behind the gate's back."""

    assert world.records.broker is not None
    world.records.broker.update(changes)


def _statuses(world: World) -> list[tuple[str, str, int]]:
    """Purpose, status and filled shares of every order at the broker, which our records match."""

    assert world.records.broker is not None
    broker = SimulatedBroker.from_json(SETTINGS, world.records.broker)
    assert broker.orders == tuple(world.records.orders.values())
    return [(item.order.purpose, item.status, item.filled) for item in broker.orders]


class _Refused:
    """The block ends with a refusal of ``match``, and nothing was stored or sent."""

    def __init__(self, world: World, match: str) -> None:
        self._world, self._raises = world, pytest.raises(OrderRefused, match=match)

    def __enter__(self) -> None:
        self._before = repr(self._world.records)
        self._raises.__enter__()

    def __exit__(self, *error: Any) -> bool:
        caught = bool(self._raises.__exit__(*error))
        assert repr(self._world.records) == self._before
        return caught


def test_an_accepted_portfolio_is_bought_at_the_next_session(
    world: World, gate: Gate, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    key = _portfolio(world, 0)
    approval = gate.submit_rebalance(key, _purchases(key, 0))
    assert (approval.purpose, approval.source_key, approval.state_position) == ("rebalance", key, 0)
    assert _statuses(world) == [("rebalance", "open", 0)] * 2

    # 10% of 60,000 shares: all stocks, and 6,000 of the bonds.
    first = _settle(gate, 1, volume=60_000)
    assert first.value.books == Books(Decimal(210_000), {STOCK: 4_900, BOND: 6_000})
    assert first.value.value == 1_000_000 and not first.differences and not first.cancelled
    second = _settle(gate, 2, volume=60_000)
    assert [(fill.instrument_id, fill.quantity) for fill in second.fills] == [(BOND, 3_800)]
    assert _statuses(world) == [("rebalance", "filled", 4_900), ("rebalance", "filled", 9_800)]
    assert "execution.partly_filled" in caplog.text and "filled=6000" in caplog.text


def test_dividends_are_booked_on_both_sides(world: World, gate: Gate) -> None:
    """14,700 shares pay $0.50 each."""

    _invested(world, gate)
    bars = {
        item: MarketBar(item, _day(2), at, at, 1_000, dividend=0.5) for item, at in PRICES.items()
    }
    result = gate.settle(bars, {}, _day(2))
    assert result.differences == () and result.value.books.cash == 20_000 + 7_350


# --- Ways around the kill switch ---------------------------------------------------------------


def test_nothing_trades_before_the_account_is_opened(world: World) -> None:
    gate = Gate(world.engine, SETTINGS)
    key = _portfolio(world, 0)
    for attempt in (
        lambda: gate.submit_rebalance(key, _purchases(key, 0)),
        lambda: gate.submit_reduction([_reduction(0, STOCK, 1)], PERSON, _measure),
        lambda: gate.halt(_day(0), PERSON),
        lambda: gate.enforce(_day(0)),
        lambda: _settle(gate, 1),
    ):
        with _Refused(world, "never opened"):
            attempt()
    assert gate.compare_books() == ()


def test_a_new_account_is_no_way_around_a_trip(world: World) -> None:
    _trip(world, 0)
    with _Refused(world, "kill switch tripped on 2026-09-01 and was not reset"):
        Gate(world.engine, SETTINGS).open_account(_day(1))


def test_opening_twice_deposits_once(world: World, gate: Gate) -> None:
    assert gate.open_account(_day(5)).session == _day(0)
    assert len(world.records.cash) == len(world.records.events) == 1


def test_an_account_whose_log_was_emptied_cannot_be_opened_again(world: World, gate: Gate) -> None:
    world.records.events.clear()
    with _Refused(world, "the log of its state is empty"):
        gate.open_account(_day(1))


def test_a_vetoed_or_unjudged_portfolio_is_never_bought(world: World, gate: Gate) -> None:
    vetoed = _portfolio(world, 0, accepted=False)
    with _Refused(world, "was vetoed"):
        gate.submit_rebalance(vetoed, _purchases(vetoed, 0))
    unjudged = _portfolio(world, 0)
    del world.decisions[unjudged]
    with _Refused(world, "has not been judged"):
        gate.submit_rebalance(unjudged, _purchases(unjudged, 0))


def test_a_portfolio_accepted_before_a_trip_is_not_bought_after_it(
    world: World, gate: Gate, caplog: pytest.LogCaptureFixture
) -> None:
    key = _portfolio(world, 0)
    _trip(world, 0)
    with _Refused(world, "trading is halted"):
        gate.submit_rebalance(key, _purchases(key, 0))
    assert "execution.refused action=submit_rebalance reason=trading is halted" in caplog.text


def test_an_open_trip_blocks_even_if_the_state_says_active(world: World, gate: Gate) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _trip(world, 0)
    del world.records.events[-1]
    other = _portfolio(world, 0, stock=0.4)
    with _Refused(world, "was not reset"):
        gate.submit_rebalance(other, [_order(other, 0, STOCK, 1)])
    # The next session notices it, halts and buys nothing.
    result = _settle(gate, 1)
    assert (result.state.state, result.state.cause) == ("halted", "kill_switch")
    assert result.fills == () and len(result.cancelled) == 2


def test_a_trip_stops_orders_that_were_already_sent(world: World, gate: Gate) -> None:
    """The bonds are partly filled when the switch trips. What was bought stays."""

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    held = _settle(gate, 1, volume=60_000).value.books
    _trip(world, 1)
    (cancelled,) = gate.enforce(_day(1))
    assert (cancelled.order.instrument_id, cancelled.filled) == (BOND, 6_000)
    assert gate.enforce(_day(1)) == ()
    result = _settle(gate, 2)
    assert (result.fills, result.value.books, result.differences) == ((), held, ())
    assert _statuses(world) == [("rebalance", "filled", 4_900), ("rebalance", "cancelled", 6_000)]


def test_a_session_after_a_trip_fills_nothing_even_without_enforce(
    world: World, gate: Gate
) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _trip(world, 0)
    result = _settle(gate, 1)
    assert result.fills == () and len(result.cancelled) == 2


def test_a_recovery_does_not_revive_a_portfolio_from_before_the_trip(
    world: World, gate: Gate
) -> None:
    old = _portfolio(world, 0)
    _recover(world, _trip(world, 0), 0)
    with _Refused(world, "may be from before the recovery of 2026-09-01"):
        gate.submit_rebalance(old, _purchases(old, 0))
    _settle(gate, 1)
    with _Refused(world, "decided at 2026-09-01, but the last close of the account"):
        gate.submit_rebalance(old, _purchases(old, 0))
    new = _portfolio(world, 1)
    gate.submit_rebalance(new, _purchases(new, 1))
    assert _statuses(world) == [("rebalance", "open", 0)] * 2


def test_a_state_that_cannot_be_read_stops_everything(
    world: World, gate: Gate, caplog: pytest.LogCaptureFixture
) -> None:
    key = _portfolio(world, 0)
    world.readable = False
    before = repr(world.records)
    with pytest.raises(TradingStateUnreadable):
        gate.submit_rebalance(key, _purchases(key, 0))
    with pytest.raises(TradingStateUnreadable):
        gate.submit_reduction([_reduction(0, STOCK, 1)], PERSON, _measure)
    with pytest.raises(TradingStateUnreadable):
        _settle(gate, 1)
    assert repr(world.records) == before
    assert caplog.text.count("execution.refused") == 3


def test_a_halt_during_a_submission_waits_and_then_cancels_it(
    world: World, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process halts trading at the moment in which an order is handed to the broker."""

    key = _portfolio(world, 0)
    submit = SimulatedBroker.submit
    cancelled: list[object] = []
    other = threading.Thread(
        target=lambda: cancelled.extend(Gate(world.engine, SETTINGS).halt(_day(0), PERSON))
    )

    def interrupted(broker: SimulatedBroker, order: Order) -> None:
        if other.ident is None:
            other.start()
            other.join(timeout=0.3)
            assert other.is_alive(), "the halt did not wait for the lock"
        submit(broker, order)

    monkeypatch.setattr(SimulatedBroker, "submit", interrupted)
    gate.submit_rebalance(key, _purchases(key, 0))
    other.join(timeout=20)
    assert len(cancelled) == 2
    assert world.records.events[-1].cause == "manual_halt"
    assert _statuses(world) == [("rebalance", "cancelled", 0)] * 2


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"purpose": "risk_reduction", "side": "sell"}, "cannot be sent as a rebalance"),
        ({"purpose": "liquidation", "side": "sell"}, "cannot be sent as a rebalance"),
        ({"source_key": "b" * 64}, "belongs to another source"),
        ({"decided_at": _day(-1)}, "decided at 2026-08-31"),
        ({"side": "sell"}, "only 0 are held"),
        ({"quantity": 5_002}, "would lead to 5002, but the accepted weight of 50.00%"),
        ({"instrument_id": 99}, "accepted weight of 0.00%"),
    ],
)
def test_an_accepted_portfolio_is_no_permit_for_other_orders(
    world: World, gate: Gate, change: dict[str, Any], match: str
) -> None:
    key = _portfolio(world, 0)
    order = replace(_order(key, 0, STOCK, 5_001), **change)
    with _Refused(world, match):
        gate.submit_rebalance(key, [order])


def test_a_false_price_does_not_buy_more_of_what_is_held(world: World, gate: Gate) -> None:
    """At $1 a share, half of the account would be 500,000 stocks. They closed at $100."""

    _invested(world, gate)
    key = _portfolio(world, 1)
    with _Refused(world, "would lead to 14900"):
        gate.submit_rebalance(key, [replace(_order(key, 1, STOCK, 10_000), decision_price=1.0)])


def test_one_portfolio_is_sent_once_and_with_one_order_for_each_instrument(
    world: World, gate: Gate
) -> None:
    key = _portfolio(world, 0)
    with _Refused(world, "only one order for each instrument"):
        gate.submit_rebalance(key, [_order(key, 0, STOCK, 100), _order(key, 0, STOCK, 200)])
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 100)])
    with _Refused(world, "already sent"):
        gate.submit_rebalance(key, [_order(key, 0, BOND, 100)])


def test_a_newer_rebalance_replaces_what_is_open(world: World, gate: Gate) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _settle(gate, 1, volume=60_000)
    newer = _portfolio(world, 1)
    gate.submit_rebalance(newer, [_order(newer, 1, BOND, 3_000)])
    assert _statuses(world) == [
        ("rebalance", "filled", 4_900),
        ("rebalance", "cancelled", 6_000),
        ("rebalance", "open", 0),
    ]
    assert list(world.records.cancellations.values()) == ["replaced by a newer rebalance"]


def test_an_order_the_broker_refuses_undoes_the_whole_submission(
    world: World, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The older rebalance was already cancelled then, and comes back."""

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _settle(gate, 1, volume=60_000)
    newer = _portfolio(world, 1)
    submit = SimulatedBroker.submit

    def refuse_bonds(broker: SimulatedBroker, order: Order) -> None:
        if order.instrument_id == BOND:
            raise BrokerError("no bonds today")
        submit(broker, order)

    monkeypatch.setattr(SimulatedBroker, "submit", refuse_bonds)
    with _Refused(world, "no bonds today"):
        gate.submit_rebalance(newer, [_order(newer, 1, STOCK, 50), _order(newer, 1, BOND, 50)])


# --- Sales that reduce risk ---------------------------------------------------------------------


def test_a_person_can_reduce_risk_while_trading_is_halted(world: World, gate: Gate) -> None:
    _invested(world, gate)
    _trip(world, 1)
    approval = gate.submit_reduction([_reduction(1, STOCK, 1_000)], PERSON, _measure)
    assert approval.authorization == PERSON and approval.state_position == 1
    assert any("VaR rises in none of 4 ways" in finding for finding in approval.findings)
    result = _settle(gate, 2)
    assert result.value.books == Books(Decimal(120_000), {STOCK: 3_900, BOND: 9_800})
    assert result.state.state == "halted" and result.cancelled == ()


def test_a_reduction_cannot_sell_the_hedge(world: World, gate: Gate) -> None:
    """Stocks lose $9,800 on a bad day and the bonds gain $4,900 of it back."""

    _invested(world, gate)
    _trip(world, 1)
    with _Refused(world, r"VaR would rise from \$4,900.00 to \$9,800.00"):
        gate.submit_reduction([_reduction(1, BOND, 9_800)], PERSON, _measure)
    # Neither can it be hidden behind a harmless sale of the same authorization.
    with _Refused(world, "would rise"):
        gate.submit_reduction(
            [_reduction(1, STOCK, 10), _reduction(1, BOND, 9_800)], PERSON, _measure
        )


def test_a_reduction_counts_the_shares_that_are_already_offered(world: World, gate: Gate) -> None:
    _invested(world, gate)
    _trip(world, 1)
    gate.submit_reduction([_reduction(1, STOCK, 2_000)], PERSON, _measure)
    # 100 of them are sold, so 1,900 are still offered and 4,800 held.
    _settle(gate, 2, volume=1_000)
    with _Refused(world, "4800 are held and open sales already offer 1900"):
        gate.submit_reduction([_reduction(2, STOCK, 2_901, "b")], PERSON, _measure)
    gate.submit_reduction([_reduction(2, STOCK, 400, "b")], PERSON, _measure)
    assert _statuses(world)[2:] == [("risk_reduction", "open", 100), ("risk_reduction", "open", 0)]


def test_nothing_but_a_checked_sale_passes_as_a_reduction(world: World, gate: Gate) -> None:
    _invested(world, gate)
    _trip(world, 1)
    purchase = _reduction(1, STOCK, 10)
    # The contract refuses such an order, so it is forged after it was made.
    object.__setattr__(purchase, "side", "buy")
    for orders, match in (
        ([purchase], "can only sell"),
        ([_order("a" * 64, 1, STOCK, 10)], "a rebalance order cannot be sent"),
        ([_order("a" * 64, 1, STOCK, 10, "sell", "liquidation")], "a liquidation order cannot be"),
        ([_reduction(1, STOCK, 1), _reduction(1, BOND, 1, "b")], "another source"),
        ([_reduction(0, STOCK, 1)], "decided at 2026-09-01"),
        ([], "no order"),
    ):
        with _Refused(world, match):
            gate.submit_reduction(orders, PERSON, _measure)
    gate.submit_reduction([_reduction(1, STOCK, 1)], PERSON, _measure)
    with _Refused(world, "already sent"):
        gate.submit_reduction([_reduction(1, STOCK, 2)], PERSON, _measure)


def test_a_reduction_waits_for_open_purchases_only_while_trading_is_active(
    world: World, gate: Gate
) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    _settle(gate, 1, volume=60_000)
    with _Refused(world, "halt trading to cancel them"):
        gate.submit_reduction([_reduction(1, STOCK, 100)], PERSON, _measure)
    # After a trip the purchase is cancelled first, even if nobody did that yet.
    _trip(world, 1)
    gate.submit_reduction([_reduction(1, STOCK, 100)], PERSON, _measure)
    assert _statuses(world) == [
        ("rebalance", "filled", 4_900),
        ("rebalance", "cancelled", 6_000),
        ("risk_reduction", "open", 0),
    ]


# --- Halts and different books ------------------------------------------------------------------


def test_a_person_halts_and_only_reductions_stay(world: World, gate: Gate) -> None:
    _invested(world, gate)
    key = _portfolio(world, 1)
    gate.submit_rebalance(key, [_order(key, 1, BOND, 100)])
    (cancelled,) = gate.halt(_day(1), PERSON)
    assert cancelled.order.purpose == "rebalance"
    event = world.records.events[-1]
    assert (event.cause, event.person, event.reason) == (
        "manual_halt",
        "A. Person",
        "The data look wrong",
    )
    gate.submit_reduction([_reduction(1, STOCK, 100)], PERSON, _measure)
    assert gate.halt(_day(1), PERSON) == () and world.records.events[-1] == event
    assert _statuses(world)[-1] == ("risk_reduction", "open", 0)


def test_a_halt_works_although_the_account_cannot_be_read(world: World, gate: Gate) -> None:
    _invested(world, gate)
    _change_broker(world, cash="-1")
    with pytest.raises(OrderRefused, match="the broker's record cannot be used"):
        gate.halt(_day(1), PERSON)
    assert (world.records.events[-1].state, len(world.records.events)) == ("halted", 2)


def test_different_books_stop_trading_before_anything_fills(world: World, gate: Gate) -> None:
    _invested(world, gate)
    assert gate.compare_books() == ()
    key = _portfolio(world, 1)
    gate.submit_rebalance(key, [_order(key, 1, BOND, 100)])
    _change_broker(world, cash="19999")
    before = repr(world.records)
    (difference,) = gate.compare_books()
    assert difference.subject == "cash" and repr(world.records) == before

    result = _settle(gate, 2)
    assert result.fills == () and len(result.cancelled) == 1
    assert result.differences == (difference,)
    assert (result.state.state, result.state.cause) == ("halted", "reconciliation")
    # Nothing can be sent while they differ, and the halt is written only once.
    with _Refused(world, "our books differ"):
        gate.submit_reduction([_reduction(2, STOCK, 1)], PERSON, _measure)
    assert _settle(gate, 3).state == result.state


def test_different_books_after_trading_halt_too(
    world: World, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    trade = SimulatedBroker.trade

    def report_too_little(broker: SimulatedBroker, *args: Any, **options: Any) -> tuple[Fill, ...]:
        return trade(broker, *args, **options)[:-1]

    monkeypatch.setattr(SimulatedBroker, "trade", report_too_little)
    result = _settle(gate, 1)
    assert [item.subject.split()[0] for item in result.differences] == ["cash", "position", "order"]
    assert result.state.cause == "reconciliation"


def test_a_record_that_cannot_be_valued_still_halts(
    world: World, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The broker owes cash after trading. The session is undone, but the halt stays."""

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, _purchases(key, 0))
    trade = SimulatedBroker.trade

    def lose_cash(broker: SimulatedBroker, *args: Any, **options: Any) -> tuple[Fill, ...]:
        fills = trade(broker, *args, **options)
        broker._cash = Decimal(-5)
        return fills

    monkeypatch.setattr(SimulatedBroker, "trade", lose_cash)
    with pytest.raises(OrderRefused, match="the books differ, so trading is halted: cash"):
        _settle(gate, 1)
    assert world.records.fills == [] and len(world.records.accounts) == 1
    assert world.records.events[-1].cause == "reconciliation"
    assert _statuses(world) == [("rebalance", "cancelled", 0)] * 2


def test_an_order_that_only_the_broker_knows_never_trades(world: World, gate: Gate) -> None:
    """Somebody wrote a purchase into the broker's record, past the gate."""

    forged = _order("f" * 64, 0, STOCK, 10)
    _change_broker(world, orders=[{"order": forged.to_json(), "filled": 0, "status": "open"}])
    result = _settle(gate, 1)
    assert result.fills == () and [item.order for item in result.cancelled] == [forged]
    assert result.state.cause == "reconciliation"


def test_a_session_is_settled_once_and_with_its_own_bars(world: World, gate: Gate) -> None:
    _invested(world, gate)
    before = repr(world.records)
    for day in (0, 1):
        with pytest.raises(ValueError, match="already settled up to 2026-09-02"):
            _settle(gate, day)
    with pytest.raises(ValueError, match=r"no bar of 2026-09-03 for the instruments \[3\]"):
        _settle(gate, 2, prices={STOCK: 100.0})
    bars = {STOCK: MarketBar(STOCK, _day(1), 100.0, 100.0, 1)}
    with pytest.raises(ValueError, match="every bar must be of its instrument"):
        gate.settle(bars, {}, _day(2))
    assert repr(world.records) == before


# --- Emergency liquidation ----------------------------------------------------------------------


def _liquidation(day: int = 1, *, held: Mapping[int, int] | None = None) -> Liquidation:
    policy = SETTINGS.liquidation.model_copy(update={"max_participation": 0.3})
    positions = held or {STOCK: 4_900, BOND: 9_800}
    return Liquidation(_day(day), PERSON, policy, positions, 980_000.0, None)


def _sales(liquidation: Liquidation) -> tuple[Order, ...]:
    return liquidation_orders(liquidation, {}, SETTINGS, prices=PRICES)


def test_a_liquidation_replaces_every_other_order_and_sells_by_its_own_policy(
    world: World, gate: Gate
) -> None:
    _invested(world, gate)
    gate.submit_reduction([_reduction(1, STOCK, 100)], PERSON, _measure)
    started = _liquidation()
    approval = gate.begin_liquidation(started, _sales(started))
    causes = [event.cause for event in world.records.events]
    assert causes == ["opened", "manual_halt", "liquidation_started"]
    assert approval.state_position == 2
    assert _statuses(world)[2:] == [
        ("risk_reduction", "cancelled", 0),
        ("liquidation", "open", 0),
        ("liquidation", "open", 0),
    ]
    key = _portfolio(world, 1)
    with _Refused(world, "trading is liquidating"):
        gate.submit_rebalance(key, [_order(key, 1, BOND, 1)])
    with _Refused(world, "nothing else may"):
        gate.submit_reduction([_reduction(1, STOCK, 1, "b")], PERSON, _measure)
    with _Refused(world, "already running"):
        gate.begin_liquidation(started, _sales(started))

    # The policy says 30% of the 20,000 shares. The settings say 20% now, and 10% for a rebalance.
    fills = _settle(gate, 2, volume=20_000).fills
    assert {fill.instrument_id: fill.quantity for fill in fills} == {STOCK: 4_900, BOND: 6_000}
    result = LiquidationResult(started.liquidation_key, _day(2), "failed", "Stopped", 1.0, None)
    with _Refused(world, "not running"):
        gate.end_liquidation(replace(result, liquidation_key="0" * 64))
    ended = gate.end_liquidation(result)
    assert (ended.state, ended.cause) == ("halted", "liquidation_failed")
    # The sales are in the order of the instruments, so the bonds come first.
    assert _statuses(world)[-2:] == [
        ("liquidation", "cancelled", 6_000),
        ("liquidation", "filled", 4_900),
    ]
    with _Refused(world, "not running"):
        gate.end_liquidation(result)


def test_a_liquidation_sends_nothing_but_its_own_sales(world: World, gate: Gate) -> None:
    _invested(world, gate)
    started = _liquidation()
    sales, key = _sales(started), _portfolio(world, 1)
    for orders, match in (
        ((_order(key, 1, BOND, 1, "sell"),), "a rebalance order cannot be sent"),
        ((replace(sales[0], source_key="b" * 64),), "another source"),
        (sales[:1], "not the ones that its policy asks for"),
        ((replace(sales[0], quantity=1), sales[1]), "not the ones that its policy asks for"),
    ):
        with _Refused(world, match):
            gate.begin_liquidation(started, orders)
    old = _liquidation(0)
    with _Refused(world, "decided at 2026-09-01"):
        gate.begin_liquidation(old, _sales(old))
    other = _liquidation(held={STOCK: 5_000})
    with _Refused(world, "planned for other positions"):
        gate.begin_liquidation(other, _sales(other))


def test_a_liquidation_with_different_books_only_halts(world: World, gate: Gate) -> None:
    _invested(world, gate)
    gate.submit_reduction([_reduction(1, STOCK, 100)], PERSON, _measure)
    _change_broker(world, positions={str(STOCK): 4_900})
    started = _liquidation()
    with pytest.raises(OrderRefused, match="nothing is sold and trading is halted: position 3"):
        gate.begin_liquidation(started, _sales(started))
    causes = [event.cause for event in world.records.events]
    assert causes == ["opened", "manual_halt", "reconciliation"]
    assert world.records.liquidations == []
    assert _statuses(world)[2:] == [("risk_reduction", "cancelled", 0)]


@pytest.mark.parametrize("by_a_person", [True, False])
def test_a_halt_ends_a_running_liquidation_as_failed(
    world: World, gate: Gate, by_a_person: bool
) -> None:
    _invested(world, gate)
    started = _liquidation()
    gate.begin_liquidation(started, _sales(started))
    if by_a_person:
        gate.halt(_day(1), PERSON)
    else:
        _change_broker(world, cash="1")
        assert _settle(gate, 2).fills == ()
    result = world.records.results[started.liquidation_key]
    assert (result.outcome, result.gross) == ("failed", 980_000)
    assert world.records.events[-1].state == "halted"
    assert _statuses(world)[2:] == [("liquidation", "cancelled", 0)] * 2


# --- Nobody else reaches the broker -------------------------------------------------------------


def test_the_gate_never_hands_out_the_broker(
    world: World, gate: Gate, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[SimulatedBroker] = []
    initialize = SimulatedBroker.__init__

    def remember(broker: SimulatedBroker, *args: Any, **options: Any) -> None:
        initialize(broker, *args, **options)
        created.append(broker)

    monkeypatch.setattr(SimulatedBroker, "__init__", remember)
    key = _portfolio(world, 0)
    started = _liquidation()
    ended = LiquidationResult(started.liquidation_key, _day(1), "failed", "Stopped", 1.0, None)
    returned: list[object] = [
        gate.open_account(_day(0)),
        gate.submit_rebalance(key, _purchases(key, 0)),
        _settle(gate, 1),
        gate.submit_reduction([_reduction(1, STOCK, 1)], PERSON, _measure),
        gate.compare_books(),
        gate.enforce(_day(1)),
        gate.begin_liquidation(started, _sales(started)),
        gate.end_liquidation(ended),
        gate.halt(_day(1), PERSON),
    ]
    assert created
    assert not any(_holds_a_broker(value) for value in (*returned, *vars(gate).values()))


def _holds_a_broker(value: object, depth: int = 6) -> bool:
    if isinstance(value, SimulatedBroker):
        return True
    if depth == 0 or isinstance(value, World | str):
        return False
    parts: list[object] = list(getattr(value, "__dict__", {}).values())
    if isinstance(value, Mapping):
        parts += value.values()
    elif isinstance(value, tuple | list):
        parts += value
    return any(_holds_a_broker(part, depth - 1) for part in parts)


GATE, STORAGE = "execution_engine/gate.py", "execution_engine/persistence.py"
# Methods of ExecutionRepository that change the account, its orders or the broker's record.
WRITES = {
    "save_account",
    "save_approval",
    "save_broker",
    "save_cancellation",
    "save_cash",
    "save_fills",
    "save_liquidation",
    "save_liquidation_result",
}


def _modules() -> Iterator[tuple[str, ast.Module]]:
    """Every module of the repository but the tests and the evaluation of Stage 8.

    `pip install .` leaves copies of the packages in `build/`, which are not modules of their own.
    """

    for path in sorted(ROOT.glob("*/**/*.py")) + sorted(ROOT.glob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name.startswith((".", "build/", "tests/", "execution_engine/evaluation/")):
            continue
        yield name, ast.parse(path.read_text(encoding="utf-8"), name)


def _names_the_broker(tree: ast.Module, name: str) -> bool:
    """Whether a module imports the broker in any way, even as a text or through the gate."""

    package = name.split("/")[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else []
            origin = ".".join([*above, *filter(None, [node.module])])
            found = [origin, *(f"{origin}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found = [node.value]
        elif isinstance(node, ast.Attribute):
            found = [node.attr]
        else:
            continue
        for text in found:
            if f"{text}.".startswith("execution_engine.broker.") or text.endswith(
                "SimulatedBroker"
            ):
                return True
    return False


def test_only_the_gate_imports_the_broker() -> None:
    importing = [name for name, tree in _modules() if _names_the_broker(tree, name)]
    assert importing == [GATE]


@pytest.mark.parametrize(
    "source",
    [
        "import execution_engine.broker as b",
        "from execution_engine import broker",
        "from execution_engine.broker import BrokerError",
        "from .broker import SimulatedBroker",
        "from . import broker",
        "from execution_engine.gate import SimulatedBroker",
        "from execution_engine import gate\ngate.SimulatedBroker",
        "import importlib\nimportlib.import_module('execution_engine.broker')",
    ],
)
def test_the_search_for_imports_finds_every_way(source: str) -> None:
    assert _names_the_broker(ast.parse(source), "execution_engine/service.py")


def test_only_the_gate_writes_orders_and_the_account() -> None:
    writing = {
        name
        for name, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr in WRITES
    }
    assert GATE in writing and writing <= {GATE, STORAGE}
