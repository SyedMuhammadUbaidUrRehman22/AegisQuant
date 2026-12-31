"""Ways past the kill switch, tried on whole days: the real commands, gate, broker, kill switch and
recovery. Only the storage, the market data and the estimate of the risk are replaced.

As in ``test_execution_gate``, stock 7 costs $100 and bond 3 costs $50 at first, without costs.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from itertools import count
from typing import Any

import numpy as np
import pytest

from config import load_settings
from execution_engine import service
from execution_engine.contracts import Liquidity, MarketBar
from execution_engine.gate import Gate, OrderRefused
from execution_engine.service import Settlement, settle_account
from monte_carlo.calibration import CalibratedMarket, ReturnPanel, calibrate_panel
from portfolio_optimization.service import Strategy
from regime_detection.service import WalkForwardConfig
from risk_engine import service as risk_service
from risk_engine.account import ACCOUNT_KEY
from risk_engine.artifacts import TripRecord
from risk_engine.kill_switch import Trip
from risk_engine.recovery import judge_recovery
from risk_engine.service import Recovery, drawdown_since, recover_trading
from tests import execution_fakes as fakes
from tests.execution_fakes import World
from tests.unit.test_execution_gate import (
    BOND,
    PERSON,
    PRICES,
    SETTINGS,
    STOCK,
    _change_broker,
    _day,
    _invested,
    _measure,
    _order,
    _portfolio,
    _reduction,
    _Refused,
    _settle,
    _statuses,
)
from tests.unit.test_risk_service import _account, _close

RISK = load_settings("dev", environ={}).risk_engine


class Market:
    """The closes of each day and the volume of every session. A day without closes keeps them."""

    def __init__(self) -> None:
        self.closes: dict[int, dict[int, float]] = {}
        self.volume = 1_000_000

    def prices(self, session: datetime) -> dict[int, float]:
        known = [day for day in self.closes if _day(day) <= session]
        return self.closes[max(known)] if known else PRICES

    def bars(self, _engine: object, ids: Sequence[int], session: datetime) -> dict[int, MarketBar]:
        at = self.prices(session)
        return {item: MarketBar(item, session, at[item], at[item], self.volume) for item in ids}

    def liquidity(
        self, _engine: object, ids: Sequence[int], as_of: datetime, _sessions: int
    ) -> dict[int, Liquidity]:
        at = self.prices(as_of)
        return {item: Liquidity(item, at[item], 0.01, self.volume) for item in ids}


@pytest.fixture()
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    made = fakes.install(monkeypatch)
    monkeypatch.setattr(service, "ExecutionRepository", fakes.FakeExecutionRepository)
    monkeypatch.setattr(service, "TradingStateRepository", fakes.FakeTradingStateRepository)
    monkeypatch.setattr(service, "read_account", fakes.read_account)
    monkeypatch.setattr(risk_service, "TradingStateRepository", fakes.FakeTradingStateRepository)
    return made


@pytest.fixture()
def market(monkeypatch: pytest.MonkeyPatch) -> Market:
    made = Market()
    monkeypatch.setattr(service, "read_bars", made.bars)
    monkeypatch.setattr(service, "read_liquidity", made.liquidity)
    monkeypatch.setattr(service, "require_same_prices", lambda *_: None)
    monkeypatch.setattr(service, "read_splits", lambda *_, **__: ())
    monkeypatch.setattr(
        service,
        "_sessions_after",
        lambda _engine, last, as_of, _calendar: tuple(
            _day(day) for day in range(60) if last < _day(day) <= as_of
        ),
    )
    return made


@pytest.fixture()
def gate(world: World) -> Gate:
    gate = Gate(world.engine, SETTINGS)
    gate.open_account(_day(0))
    return gate


class _Calm(Strategy):
    """Both instruments moved by 0.2% a day for 200 sessions, so they carry little risk."""

    def calibrate(self, engine: Any, as_of: datetime) -> CalibratedMarket:
        days = range((as_of - _day(0)).days - 199, (as_of - _day(0)).days + 1)
        values = np.random.default_rng(0).normal(0, 0.002, (200, 2))
        panel = ReturnPanel((BOND, STOCK), tuple(map(_day, days)), values, as_of)
        return calibrate_panel(panel, drift="zero", regimes=None)


def _run(world: World, day: int) -> Settlement:
    return settle_account(
        world.engine, as_of=_day(day), calendar=None, settings=SETTINGS, risk_settings=RISK
    )


def _recover(world: World, day: int) -> Recovery:
    settings = load_settings("dev", environ={})
    regime = settings.regime_detection.model_dump(exclude={"instruments"})
    optimization = settings.portfolio_optimization.model_copy(
        update={"regime_effect": "none", "max_weight": 1.0}
    )
    calm = _Calm(("TLT", "SPY"), 200, optimization, WalkForwardConfig(**regime), "SPY", None)
    return recover_trading(
        world.engine,
        calm,
        as_of=_day(day),
        authorization=PERSON,
        confirmation="RESUME TRADING",
        books_match=not Gate(world.engine, SETTINGS).compare_books(),
        settings=RISK,
        read_account=lambda as_of: fakes.read_account(world.engine, as_of),
    )


def test_a_purchase_from_before_a_trip_never_trades_after_a_recovery(
    world: World, gate: Gate, market: Market
) -> None:
    """Day 1 buys 1,000 stocks and as many bonds, and day 2 ends 20% lower than day 1 began.

    The run stops before the switch sees that close, so the rest of both purchases is still open
    when a person recovers.
    """

    key = _portfolio(world, 0)
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 4_900), _order(key, 0, BOND, 9_800)])
    _settle(gate, 1, volume=20_000)
    gate.settle(
        {item: MarketBar(item, _day(2), 1.0, 1.0, 0) for item in PRICES},
        market.liquidity(None, (STOCK, BOND), _day(1), 20),
        _day(2),
    )
    market.closes[2] = {STOCK: 1.0, BOND: 1.0}
    held = world.records.accounts[-1].books.positions
    _recover(world, 2)
    causes = [event.cause for event in world.records.events]
    assert causes == ["opened", "kill_switch", "recovery"]
    done = _run(world, 5)
    assert all(not session.fills for session in done.sessions)
    assert done.account.books.positions == held
    assert {status for _, status, _ in _statuses(world)} == {"cancelled"}


def test_an_authorized_sale_and_a_rebalance_are_never_open_together(
    world: World, gate: Gate
) -> None:
    """The sale of 2,400 stocks lowers the risk from $4,900 to $100. If the rebalance could sell the
    other 2,500 as well, the rest of the first sale would raise it to $4,900 again, also after a
    trip."""

    _invested(world, gate)
    gate.submit_reduction([_reduction(1, STOCK, 2_400)], PERSON, _measure)
    key = _portfolio(world, 1, stock=0.1)
    with _Refused(world, "authorized sale is still open"):
        gate.submit_rebalance(key, [_order(key, 1, STOCK, 2_500, "sell")])


def test_books_that_differ_halt_although_a_bar_is_missing(world: World, gate: Gate) -> None:
    """The broker suddenly holds an instrument that nobody asked the prices of."""

    _invested(world, gate)
    _change_broker(world, positions={"3": 9_800, "7": 4_900, "99": 5})
    with pytest.raises(OrderRefused, match="the books differ, so trading is halted: position 99"):
        _settle(gate, 2)
    assert world.records.events[-1].cause == "reconciliation"


def test_a_fall_from_a_higher_peak_after_the_trip_does_not_count_as_recovered() -> None:
    """Tripped at 80 of 100. It rose to 200 and fell to 120, which is 40% below its peak."""

    trip = TripRecord(ACCOUNT_KEY, 3, Trip(_close(1), 0.20), 0.15, "c" * 64)
    assert drawdown_since(trip, _account(0, 100.0, 80.0, 200.0, 120.0)) == pytest.approx(0.40)


def test_a_close_that_is_settled_during_a_recovery_is_noticed(
    world: World, gate: Gate, market: Market, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Otherwise the loss of that close would never have been looked at."""

    gate.halt(_day(0), PERSON)

    def interrupted(*args: Any, **options: Any) -> Any:
        _run(world, 1)
        return judge_recovery(*args, **options)

    monkeypatch.setattr(risk_service, "judge_recovery", interrupted)
    with pytest.raises(ValueError, match="not those that were checked"):
        _recover(world, 0)
    assert world.records.events[-1].state == "halted"


STEPS = [
    *((fakes.FakeExecutionRepository, name) for name in vars(fakes.FakeExecutionRepository)),
    (fakes.FakeLockedState, "append"),
    (fakes.FakeRiskRepository, "latest_event"),
    (fakes.FakeRiskRepository, "save_trip"),
]


@pytest.mark.parametrize(("owner", "name"), [item for item in STEPS if item[1][0] != "_"])
def test_a_run_that_stops_anywhere_leaves_no_way_around_the_trip(
    world: World,
    gate: Gate,
    market: Market,
    monkeypatch: pytest.MonkeyPatch,
    owner: type,
    name: str,
) -> None:
    """Prices fall by 80% on day 2 while both purchases are still open. Whichever call of the
    storage fails, the next run finds the trip, and nothing is bought after that close."""

    market.volume, market.closes = 20_000, {0: PRICES, 2: {STOCK: 20.0, BOND: 10.0}}
    key = _portfolio(world, 0)
    gate.submit_rebalance(key, [_order(key, 0, STOCK, 4_900), _order(key, 0, BOND, 9_800)])
    start, original = world.records, getattr(owner, name)
    left = 0

    def fail_once(self: Any, *args: Any, **options: Any) -> Any:
        nonlocal left
        left -= 1
        if left == 0:
            raise ConnectionError("the database is gone")
        return original(self, *args, **options)

    for failing in count(1):
        world.records, left = start, failing
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, fail_once)
            try:
                _run(world, 4)
            except ConnectionError:
                pass
            else:
                break
        done = _run(world, 4)
        assert (done.state.cause, len(world.records.trips)) == ("kill_switch", 1)
        assert {fill.session for fill in world.records.fills} == {_day(1), _day(2)}
        assert done.account.books.positions == {STOCK: 4_000, BOND: 4_000}
        assert {status for _, status, _ in _statuses(world)} == {"cancelled"}
        assert Gate(world.engine, SETTINGS).compare_books() == ()
