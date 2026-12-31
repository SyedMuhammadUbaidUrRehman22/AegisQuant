"""The order of the steps of one day, with fakes for the gate, the storage and the kill switch."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine import service
from execution_engine.contracts import (
    AccountValue,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    Split,
    to_money,
)
from execution_engine.gate import OrderRefused, SessionResult
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.market import MarketDataMissing, PricesChanged
from portfolio_optimization.service import Strategy
from risk_engine.account import AccountHistory, Exposure
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.trading_state import Authorization, Cause, StateEvent, next_event

SETTINGS = load_settings("dev", environ={})
EXECUTION, RISK = SETTINGS.execution_engine, SETTINGS.risk_engine
CALENDAR = SessionCalendar("XNYS")
# A weekend lies between the first two.
FRIDAY, MONDAY, TUESDAY, WEDNESDAY = (
    CALENDAR.bounds(date(2026, 12, day))[1] for day in (4, 7, 8, 9)
)
PERSON = Authorization("A. Person", "Losses reviewed")
PORTFOLIO = "a" * 64
SPY = 7


def _order(quantity: int = 100, **changes: Any) -> Order:
    order = Order(SPY, "buy", quantity, "rebalance", "vwap", FRIDAY, 100.0, PORTFOLIO)
    return replace(order, **changes)


def _account(session: datetime, held: int = 0, cash: str = "50000") -> AccountValue:
    positions = {SPY: held} if held else {}
    prices = {SPY: Decimal(100)} if held else {}
    return AccountValue(session, Books(Decimal(cash), positions), prices)


@dataclass
class World:
    """Everything that is stored, and the gate to it. An open order fills 50 shares a session.

    ``calls`` are the steps in the order in which they happened.
    """

    account: AccountValue | None = None
    states: list[StateEvent] = field(default_factory=list)
    order_states: list[OrderState] = field(default_factory=list)
    stored_fills: list[Fill] = field(default_factory=list)
    liquidation: Liquidation | None = None
    trips_at: datetime | None = None
    missing_bar: datetime | None = None
    lost: frozenset[int] = frozenset()
    restated: bool = False
    splits: tuple[Split, ...] = ()
    settled_until: set[datetime] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)

    def note(self, step: str, session: datetime) -> None:
        self.calls.append(f"{step} {session.day}")

    def append(self, cause: Cause, session: datetime, **given: str) -> StateEvent:
        last = self.states[-1] if self.states else None
        self.states.append(next_event(last, cause, session, "because", **given))
        return self.states[-1]

    # What the storage offers.
    def current(self) -> StateEvent | None:
        return self.states[-1] if self.states else None

    def last_account(self) -> AccountValue | None:
        return self.account

    def orders(self, *, open_only: bool = False) -> tuple[OrderState, ...]:
        return tuple(item for item in self.order_states if item.remaining or not open_only)

    def fills(self, order_key: str) -> tuple[Fill, ...]:
        return tuple(fill for fill in self.stored_fills if fill.order_key == order_key)

    def open_liquidation(self) -> Liquidation | None:
        return self.liquidation

    # What the market and the risk engine offer.
    def read_bars(
        self, _engine: object, ids: Sequence[int], session: datetime
    ) -> dict[int, MarketBar]:
        if session == self.missing_bar:
            raise MarketDataMissing(f"no bar on {session}")
        return {item: MarketBar(item, session, 101.0, 101.0, 1_000_000) for item in ids}

    def read_liquidity(
        self, _engine: object, ids: Sequence[int], as_of: datetime, sessions: int
    ) -> dict[int, Liquidity]:
        assert sessions == EXECUTION.liquidity_sessions
        if self.lost & set(ids):
            raise MarketDataMissing("a bar is gone")
        self.note("liquidity", as_of)
        return {item: Liquidity(item, 100.0, 0.01, 1e6) for item in ids}

    def require_same_prices(self, _engine: object, account: AccountValue) -> None:
        assert self.account is not None and account.session == self.account.session
        if self.restated:
            raise PricesChanged("SPY from 100 to 50")

    def read_splits(
        self, _engine: object, account: AccountValue, orders: Sequence[Order], until: datetime
    ) -> tuple[Split, ...]:
        assert self.account is not None and account.session == self.account.session
        assert list(orders) == [item.order for item in self.orders(open_only=True)]
        self.settled_until.add(until)
        if self.restated:
            raise PricesChanged("SPY from 100 to 50")
        return self.splits

    def split_since(self, session: datetime) -> tuple[int, ...]:
        return tuple(split.instrument_id for split in self.splits)

    def read_account(self, _engine: object, as_of: datetime) -> AccountHistory:
        assert self.account is not None and self.account.session == as_of
        closes = (FRIDAY, MONDAY, TUESDAY, WEDNESDAY)
        sessions = tuple(item for item in closes if item <= as_of)
        return AccountHistory(sessions, np.full(len(sessions), 50_000.0), {}, 50_000.0)

    def watch_account(
        self, _engine: object, history: AccountHistory, settings: object
    ) -> KillSwitch:
        assert settings is RISK
        session = history.sessions[-1]
        self.note("watch", session)
        if self.trips_at is None or session < self.trips_at:
            return KillSwitch()
        if session == self.trips_at and self.states[-1].cause != "kill_switch":
            self.append("kill_switch", session, trip_key="b" * 64)
        return KillSwitch(trip=Trip(self.trips_at, 0.2))

    # The gate.
    def open_account(self, session: datetime) -> AccountValue:
        self.note("open", session)
        self.append("opened", session)
        self.account = _account(session)
        return self.account

    def submit_rebalance(self, portfolio_key: str, orders: Sequence[Order]) -> SimpleNamespace:
        if self.states[-1].state != "active":
            raise OrderRefused(f"trading is {self.states[-1].state}")
        self.calls.append("submit")
        self.order_states += [OrderState(order) for order in orders]
        return SimpleNamespace(source_key=portfolio_key)

    def halt(self, session: datetime, authorization: Authorization) -> tuple[OrderState, ...]:
        self.note("halt", session)
        self.append("manual_halt", session, person=authorization.person)
        return self._cancel()

    def enforce(self, session: datetime) -> tuple[OrderState, ...]:
        self.note("enforce", session)
        return self._cancel() if self.states[-1].state == "halted" else ()

    def _cancel(self) -> tuple[OrderState, ...]:
        cancelled = tuple(item.after_cancellation() for item in self.orders(open_only=True))
        self.order_states = [
            item.after_cancellation() if item.remaining else item for item in self.order_states
        ]
        return cancelled

    def settle(
        self,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        session: datetime,
        splits: Sequence[Split],
    ) -> SessionResult:
        assert splits == self.splits
        self.note("settle", session)
        assert self.account is not None
        fills = []
        for place, item in enumerate(self.order_states):
            if item.remaining:
                order, quantity = item.order, min(50, item.remaining)
                assert order.instrument_id in bars and order.instrument_id in liquidity
                price = to_money(101.0101 if order.side == "buy" else 100.9899)
                fill = Fill(
                    order.order_key, SPY, order.side, session, 0, quantity, price, market_price=101
                )
                fills.append(fill)
                self.order_states[place] = item.after_fill(quantity)
        self.stored_fills += fills
        held = self.account.books.positions.get(SPY, 0) + sum(f.signed_quantity for f in fills)
        self.account = _account(session, held)
        return SessionResult(self.states[-1], tuple(fills), (), self.account, ())

    def begin_liquidation(self, liquidation: Liquidation, orders: Sequence[Order]) -> None:
        self.append("liquidation_started", liquidation.session, person="A. Person")
        self.note("begin", liquidation.session)
        self.liquidation = liquidation
        self.order_states += [OrderState(order) for order in orders]

    def end_liquidation(self, result: LiquidationResult) -> StateEvent:
        self.note("end", result.session)
        self.liquidation = None
        return self.append("liquidation_completed", result.session)


@pytest.fixture()
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    made = World()
    monkeypatch.setattr(service, "Gate", lambda *_: made)
    monkeypatch.setattr(service, "ExecutionRepository", lambda _: made)
    monkeypatch.setattr(service, "TradingStateRepository", lambda _: made)
    for name in (
        "read_bars",
        "read_liquidity",
        "require_same_prices",
        "read_splits",
        "read_account",
        "watch_account",
    ):
        monkeypatch.setattr(service, name, getattr(made, name))
    return made


def _opened(world: World, held: int = 0) -> None:
    world.append("opened", FRIDAY)
    world.account = _account(FRIDAY, held)


def _settle(as_of: datetime, **given: Any) -> service.Settlement:
    return service.settle_account(
        MagicMock(),
        as_of=as_of,
        calendar=CALENDAR,
        settings=EXECUTION,
        risk_settings=RISK,
        **given,
    )


def test_the_kill_switch_sees_every_close_before_the_next_session(world: World) -> None:
    _opened(world)
    done = _settle(WEDNESDAY)
    assert world.calls == [
        "watch 4",
        *("liquidity 4", "settle 7", "watch 7"),
        *("liquidity 7", "settle 8", "watch 8"),
        *("liquidity 8", "settle 9", "watch 9"),
    ]
    assert [item.value.session for item in done.sessions] == [MONDAY, TUESDAY, WEDNESDAY]
    assert (done.account.session, done.state.state) == (WEDNESDAY, "active")
    # Stored prices are in the units of the newest session, so all of them look for splits up to it.
    assert world.settled_until == {WEDNESDAY}


def test_a_session_that_is_not_over_is_not_settled(world: World) -> None:
    _opened(world)
    assert len(_settle(TUESDAY.replace(hour=20)).sessions) == 1
    assert _settle(TUESDAY.replace(hour=20)).sessions == ()


def test_a_trip_at_the_first_of_three_missed_sessions_leaves_no_later_fill(world: World) -> None:
    """The order for 500 shares would need ten sessions. The half that is bought is kept."""

    _opened(world)
    world.order_states, world.trips_at = [OrderState(_order(500))], MONDAY
    done = _settle(WEDNESDAY)
    assert [len(item.fills) for item in done.sessions] == [1, 0, 0]
    enforced = world.calls.index("enforce 7")
    assert world.calls.index("settle 7") < enforced < world.calls.index("settle 8")
    (cancelled,) = done.cancelled
    assert (cancelled.filled, cancelled.status) == (50, "cancelled")
    assert done.state.state == "halted" and done.account.books.positions == {SPY: 50}


def test_a_trip_that_an_interrupted_run_missed_is_found_before_anything_else(world: World) -> None:
    """The run stopped after Friday was settled and before the kill switch saw it."""

    _opened(world)
    world.order_states, world.trips_at = [OrderState(_order())], FRIDAY
    done = _settle(MONDAY)
    assert world.calls[:2] == ["watch 4", "enforce 4"]
    assert len(done.cancelled) == 1 and not done.sessions[0].fills


def test_a_missing_bar_stops_and_keeps_what_was_settled(world: World) -> None:
    _opened(world)
    world.missing_bar = TUESDAY
    with pytest.raises(MarketDataMissing):
        _settle(WEDNESDAY)
    assert world.account is not None and world.account.session == MONDAY
    assert world.calls[-1] == "watch 7"


def test_restated_prices_stop_everything_but_the_kill_switch(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a split the account would seem to have lost half, or a sale would be half too small."""

    _opened(world, held=100)
    world.order_states, world.restated = [OrderState(_order())], True
    with pytest.raises(PricesChanged):
        _settle(MONDAY)
    assert world.calls == ["watch 4"]
    _store_portfolio(monkeypatch, FRIDAY, ())
    with pytest.raises(PricesChanged):
        _submit(FRIDAY)
    with pytest.raises(PricesChanged):
        _reduce(monkeypatch, world)
    with pytest.raises(PricesChanged):
        _liquidate()
    assert world.calls == ["watch 4", "halt 4"]


def test_a_completed_order_logs_its_slippage(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    """Decided at 100. The market is at 101, which costs 100 basis points, and it pays 101.0101."""

    caplog.set_level(logging.INFO)
    _opened(world)
    world.order_states = [OrderState(_order(100))]
    _settle(TUESDAY)
    lines = [item for item in caplog.messages if item.startswith("execution.slippage")]
    assert len(lines) == 2 and "filled=50/100 status=open" in lines[0]
    assert lines[1].endswith(
        "filled=100/100 status=filled cost_bps=1.01 market_move_bps=100.00 total_bps=101.01"
    )


class FakeStrategy:
    """Two ETFs whose last known session is ``cutoff``."""

    def __init__(self, cutoff: datetime) -> None:
        self.panel = SimpleNamespace(sessions=(cutoff,))

    def calibrate(self, _engine: object, _as_of: datetime) -> SimpleNamespace:
        return SimpleNamespace(panel=self.panel)

    def family_key(self, _calibrated: object) -> str:
        return "family"


def _submit(cutoff: datetime) -> service.Submission:
    return service.submit_portfolio(
        MagicMock(),
        cast(Strategy, FakeStrategy(cutoff)),
        as_of=cutoff,
        settings=EXECUTION,
        risk_settings=RISK,
    )


def _store_portfolio(
    monkeypatch: pytest.MonkeyPatch, as_of: datetime, orders: tuple[Order, ...]
) -> MagicMock:
    target = SimpleNamespace(instrument_ids=(SPY, 3), weights=np.array([0.5, 0.25]))
    portfolio = SimpleNamespace(as_of=as_of, portfolio_key=PORTFOLIO, target=target)
    repository, size = MagicMock(), MagicMock(return_value=orders)
    repository.return_value.latest_run.return_value = portfolio
    monkeypatch.setattr(service, "PortfolioRepository", repository)
    monkeypatch.setattr(service, "rebalance_orders", size)
    return size


def test_the_first_portfolio_opens_the_account(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    size = _store_portfolio(monkeypatch, FRIDAY, (_order(),))
    sent = _submit(FRIDAY)
    assert world.calls == ["open 4", "watch 4", "liquidity 4", "submit"]
    weights, account, liquidity, _ = size.call_args.args
    assert weights == {SPY: 0.5, 3: 0.25} and account == _account(FRIDAY)
    assert liquidity.keys() == {SPY, 3}
    assert sent.orders == (_order(),) and world.orders(open_only=True)


def test_a_portfolio_that_fits_already_needs_no_orders(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opened(world)
    _store_portfolio(monkeypatch, FRIDAY, ())
    assert _submit(FRIDAY).orders == () and world.calls[-1] == "submit"


def test_only_the_portfolio_of_the_last_settled_close_is_submitted(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opened(world)
    _store_portfolio(monkeypatch, FRIDAY, ())
    with pytest.raises(ValueError, match="no portfolio of this strategy is stored for 2026-12-07"):
        _submit(MONDAY)
    _store_portfolio(monkeypatch, MONDAY, ())
    with pytest.raises(ValueError, match=r"settle --as-of 2026-12-07T21:00:00\+00:00` first"):
        _submit(MONDAY)
    world.account = _account(TUESDAY)
    with pytest.raises(ValueError, match="already settled up to 2026-12-08"):
        _submit(MONDAY)
    assert world.calls == []


def test_a_loss_that_no_run_has_seen_yet_stops_the_next_portfolio(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opened(world)
    world.trips_at = FRIDAY
    _store_portfolio(monkeypatch, FRIDAY, (_order(),))
    with pytest.raises(OrderRefused, match="halted"):
        _submit(FRIDAY)
    assert not world.order_states


def test_a_halt_by_hand_needs_no_market_data(world: World) -> None:
    with pytest.raises(ValueError, match="never opened"):
        service.halt_trading(MagicMock(), authorization=PERSON, settings=EXECUTION)
    _opened(world)
    world.order_states = [OrderState(_order())]
    (cancelled,) = service.halt_trading(MagicMock(), authorization=PERSON, settings=EXECUTION)
    assert cancelled.status == "cancelled" and world.calls == ["halt 4"]


def _reduce(monkeypatch: pytest.MonkeyPatch, world: World, **changes: Any) -> tuple[Order, Any]:
    """Ask for a sale of 10 shares; the order and the measure that the gate got."""

    gate = MagicMock()
    monkeypatch.setattr(world, "submit_reduction", gate, raising=False)
    monkeypatch.setattr(service, "resolve_instruments", lambda *_: {"SPY": SPY})
    monkeypatch.setattr(service, "choose_algorithm", lambda preferred, _: preferred)
    monkeypatch.setattr(service, "dollar_exposure", lambda *given: given)
    options: dict[str, Any] = {
        "as_of": FRIDAY,
        "symbol": "SPY",
        "quantity": 10,
        "authorization": PERSON,
        "confirmation": "REDUCE RISK",
        "settings": EXECUTION,
        "risk_settings": RISK,
    }
    strategy = cast(Strategy, FakeStrategy(FRIDAY))
    options |= changes
    service.reduce_risk(MagicMock(), strategy, **options)
    (order,), who, measure = gate.call_args.args
    assert who == options["authorization"]
    return order, measure


def test_a_reduction_is_one_sale_that_carries_who_and_why(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _opened(world, held=100)
    order, measure = _reduce(monkeypatch, world)
    assert order == _order(10, side="sell", purpose="risk_reduction", source_key=order.source_key)
    positions, panel, settings = measure({SPY: 5.0})
    assert (positions, panel.sessions, settings) == ({SPY: 5.0}, (FRIDAY,), RISK)

    # The same request again has the same source, which the gate refuses. Another one has not.
    assert _reduce(monkeypatch, world)[0].source_key == order.source_key
    other = Authorization("A. Person", "Another reason")
    for changes in ({"quantity": 11}, {"authorization": other}):
        assert _reduce(monkeypatch, world, **changes)[0].source_key != order.source_key
    with pytest.raises(ValueError, match='type exactly "REDUCE RISK"'):
        _reduce(monkeypatch, world, confirmation="yes")


def _liquidate(as_of: datetime = FRIDAY, **changes: Any) -> Liquidation:
    options: dict[str, Any] = {
        "authorization": PERSON,
        "confirmation": "LIQUIDATE EVERYTHING",
        "settings": EXECUTION,
        "calendar": CALENDAR,
    }
    return service.liquidate(MagicMock(), as_of=as_of, **(options | changes))


def _plan_liquidation(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Sell everything; it is over when nothing is held."""

    key = "c" * 64
    sale = _order(100, side="sell", purpose="liquidation", source_key=key)
    monkeypatch.setattr(Liquidation, "liquidation_key", property(lambda _: key))
    monkeypatch.setattr(service, "liquidation_orders", lambda *_, **__: (sale,))

    def judge(_running: Liquidation, **seen: Any) -> LiquidationResult | None:
        if seen["books"].positions:
            return None
        return LiquidationResult(
            key, seen["session"], "completed", "all sold", seen["gross"], seen["after"]
        )

    judged = MagicMock(side_effect=judge)
    monkeypatch.setattr(service, "judge_progress", judged)
    return judged


def test_a_liquidation_halts_first_and_runs_until_nothing_is_left(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """100 shares of $100 at 50 a session. Without returns there is no VaR, but it still sells."""

    judged = _plan_liquidation(monkeypatch)
    _opened(world, held=100)
    # An order that was still buying, and one that was sold long ago.
    world.order_states = [OrderState(_order())]

    def unmeasurable(_session: datetime) -> Any:
        raise ValueError("only 3 of 160 sessions are available")

    world.splits = (Split(SPY, Decimal(2), Decimal(50)),)
    started = _liquidate(measure_at=unmeasurable)
    assert (started.gross, started.before, started.positions) == (10_000.0, None, {SPY: 100})
    assert "execution.exposure_unknown session=2026-12-04 reason=only 3 of 160" in caplog.text
    assert world.calls == ["halt 4", "liquidity 4", "begin 4"]
    assert world.order_states[0].status == "cancelled"

    done = _settle(WEDNESDAY, measure_at=unmeasurable)
    seen = [call.kwargs for call in judged.call_args_list]
    assert [(item["sessions_since_start"], item["gross"]) for item in seen] == [(1, 5000), (2, 0)]
    assert all(len(item["orders"]) == 1 and item["split"] == (SPY,) for item in seen)
    assert seen[0]["after"] is None and seen[1]["after"] == Exposure(0.0, 0.0, 0.0)
    assert done.ended is not None and done.ended.session == TUESDAY
    assert world.calls.index("end 8") < world.calls.index("settle 9")
    assert (done.state.state, done.state.cause) == ("halted", "liquidation_completed")


def test_a_liquidation_measures_the_dollars_that_are_held(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _plan_liquidation(monkeypatch)
    _opened(world, held=100)
    started = _liquidate(measure_at=lambda _: lambda held: Exposure(held[SPY], 200.0, 300.0))
    assert started.before == Exposure(10_000.0, 200.0, 300.0)


def test_a_position_whose_last_bar_is_gone_is_still_sold(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is sold from the price that the account was valued with, without a known volume."""

    _plan_liquidation(monkeypatch)
    _opened(world, held=100)
    world.lost = frozenset({SPY})
    settle = MagicMock(side_effect=world.settle)
    monkeypatch.setattr(world, "settle", settle)
    _liquidate()
    assert _settle(MONDAY).account.books.positions == {SPY: 50}
    assert settle.call_args.args[1] == {SPY: Liquidity(SPY, 100.0, 0.0, 0.0)}

    # Nothing is known about an instrument that is not held, so its order has to wait.
    world.order_states, world.lost = [OrderState(_order(instrument_id=3))], frozenset({3})
    with pytest.raises(MarketDataMissing):
        _settle(TUESDAY)


def test_a_liquidation_that_cannot_start_still_leaves_trading_halted(world: World) -> None:
    _opened(world, held=100)
    with pytest.raises(ValueError, match='type exactly "LIQUIDATE EVERYTHING"'):
        _liquidate(confirmation="REDUCE RISK")
    assert world.calls == []
    # Monday is over, so a sale decided on Friday's close would use hindsight.
    with pytest.raises(ValueError, match="settle --as-of 2026-12-07"):
        _liquidate(MONDAY)
    assert world.calls == ["halt 4"] and world.states[-1].state == "halted"
    world.account = _account(FRIDAY)
    with pytest.raises(OrderRefused, match="holds nothing"):
        _liquidate()
