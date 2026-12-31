"""The simulated broker with a plan of equal parts and a fixed cost, so results follow by hand.

A session has four intervals. With the usual 4,000 shares of volume, 1,000 trade in each of them,
and all our orders in one instrument may take 100 of those.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from config.settings import ExecutionEngineSettings, load_settings
from execution_engine import broker as broker_module
from execution_engine.broker import BrokerError, Dividend, SimulatedBroker
from execution_engine.contracts import Books, Fill, Liquidity, MarketBar, Order, OrderState, Side
from execution_engine.slippage_models.square_root import SquareRootImpact

SETTINGS = load_settings("dev", environ={}).execution_engine.model_copy(
    update={"volume_curve": (0.25, 0.25, 0.25, 0.25), "max_participation": 0.1}
)
CLOSE = datetime(2024, 1, 2, 21, tzinfo=UTC)
COST = 0.01


def _equal_parts(
    quantity: int, algorithm: str, liquidity: Liquidity, settings: ExecutionEngineSettings
) -> tuple[int, ...]:
    """The rest of the division goes to the last interval."""

    intervals = len(settings.volume_curve)
    part = quantity // intervals
    return (*[part] * (intervals - 1), quantity - part * (intervals - 1))


@pytest.fixture(autouse=True)
def _simple_market(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(broker_module, "plan", _equal_parts)
    _use_cost(monkeypatch, lambda quantity, market: COST)


def _use_cost(
    monkeypatch: pytest.MonkeyPatch, cost: Callable[[float, Mapping[str, float]], float]
) -> None:
    monkeypatch.setattr(
        SquareRootImpact, "cost", lambda self, quantity, **market: cost(quantity, market)
    )


def _session(day: int) -> datetime:
    return CLOSE + timedelta(days=day)


def _bars(
    day: int = 1, *, price: float = 100.0, volume: int = 4000, dividend: float = 0.0
) -> dict[int, MarketBar]:
    return {item: MarketBar(item, _session(day), price, price, volume, dividend) for item in (1, 2)}


LIQUIDITY = {item: Liquidity(item, 100.0, 0.01, 4000.0) for item in (1, 2)}


def _order(side: Side, quantity: int, *, item: int = 1, source: int = 0, day: int = 0) -> Order:
    return Order(item, side, quantity, "rebalance", "vwap", _session(day), 100.0, f"{source:064x}")


def _broker(cash: str = "1000000", **held: int) -> SimulatedBroker:
    """``_broker(i1=50)`` holds 50 shares of instrument 1."""

    positions = {int(name[1:]): quantity for name, quantity in held.items()}
    return SimulatedBroker(SETTINGS, Books(Decimal(cash), positions))


def _submit(broker: SimulatedBroker, *orders: Order) -> None:
    for order in orders:
        broker.submit(order)


def _quantities(fills: tuple[Fill, ...]) -> list[tuple[int, int]]:
    return [(fill.interval, fill.quantity) for fill in fills]


def test_a_purchase_pays_and_a_sale_receives_the_market_price_worsened_by_the_cost() -> None:
    broker = _broker("10000", i2=40)
    _submit(broker, _order("buy", 40, item=1), _order("sell", 40, item=2))
    bars = {
        1: MarketBar(1, _session(1), 100.0, 108.0, 4000),
        2: MarketBar(2, _session(1), 50.0, 50.0, 4000),
    }

    fills = broker.trade(bars, LIQUIDITY)

    # Halfway through each quarter of a move from 100 to 108: 101, 103, 105 and 107, plus 1%.
    bought = [fill.price for fill in fills if fill.side == "buy"]
    assert bought == [Decimal(text) for text in ("102.0100", "104.0300", "106.0500", "108.0700")]
    assert {fill.price for fill in fills if fill.side == "sell"} == {Decimal("49.5000")}
    # 10,000 - 10 x 420.16 + 40 x 49.50
    assert broker.books == Books(Decimal("7778.40"), {1: 40})
    assert [state.status for state in broker.orders] == ["filled", "filled"]


def test_the_cost_is_asked_for_with_the_real_volume_and_what_the_order_already_traded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[float, Mapping[str, float]]] = []

    def cost(quantity: float, market: Mapping[str, float]) -> float:
        asked.append((quantity, market))
        return 0.0

    _use_cost(monkeypatch, cost)
    broker = _broker()
    broker.submit(_order("buy", 40))
    broker.trade(_bars(volume=8000), LIQUIDITY, stop=2)

    known = {"interval_volume": 2000.0, "session_volume": 8000, "volatility": 0.01}
    assert (10, {**known, "traded_before": 0}) in asked
    assert (10, {**known, "traded_before": 10}) in asked


def test_a_sale_never_rounds_to_a_price_of_zero() -> None:
    broker = _broker("0", i1=4)
    broker.submit(_order("sell", 4))

    fills = broker.trade(_bars(price=0.00001), LIQUIDITY)

    assert {fill.price for fill in fills} == {Decimal("0.0001")}


def test_a_large_order_takes_its_share_of_the_volume_over_several_sessions() -> None:
    broker = _broker()
    broker.submit(_order("buy", 1000))

    filled = []
    for day in (1, 2, 3):
        fills = broker.trade(_bars(day), LIQUIDITY)
        filled.append(_quantities(fills))

    # 600 are left for day 2 and 200 for day 3, which are planned as 4 x 50.
    assert filled == [
        [(0, 100), (1, 100), (2, 100), (3, 100)],
        [(0, 100), (1, 100), (2, 100), (3, 100)],
        [(0, 50), (1, 50), (2, 50), (3, 50)],
    ]
    assert broker.orders[0].status == "filled"
    assert broker.books.positions == {1: 1000}


def test_what_an_interval_could_not_trade_is_carried_over_to_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(broker_module, "plan", lambda *given: (250, 0, 0, 0))
    broker = _broker()
    broker.submit(_order("buy", 250))

    fills = broker.trade(_bars(), LIQUIDITY)

    assert _quantities(fills) == [(0, 100), (1, 100), (2, 50)]


def test_two_sales_of_one_instrument_share_the_volume_limit_in_the_order_submitted() -> None:
    broker = _broker("0", i1=600)
    first, second = _order("sell", 280, source=1), _order("sell", 320, source=2)
    _submit(broker, first, second)

    fills = broker.trade(_bars(), LIQUIDITY)

    by_order = {
        order.order_key: [fill.quantity for fill in fills if fill.order_key == order.order_key]
        for order in (first, second)
    }
    # The first sells 70 as planned in every interval, which leaves 30 for the second.
    assert by_order == {first.order_key: [70] * 4, second.order_key: [30] * 4}


def test_a_higher_participation_can_be_given_for_an_emergency() -> None:
    broker = _broker("0", i1=2000)
    broker.submit(_order("sell", 2000))

    fills = broker.trade(_bars(), LIQUIDITY, max_participation=0.2)

    assert [fill.quantity for fill in fills] == [200] * 4


def test_a_sale_pays_for_a_purchase_of_the_same_interval_even_if_submitted_later() -> None:
    broker = _broker("0", i2=40)
    _submit(broker, _order("buy", 36, item=1), _order("sell", 40, item=2))

    fills = broker.trade(_bars(), LIQUIDITY, stop=1)

    # 10 x 99 = 990 pay for 9 x 101 = 909.
    assert [(fill.side, fill.quantity) for fill in fills] == [("sell", 10), ("buy", 9)]
    assert broker.books.cash == Decimal("81")


def test_a_purchase_stops_at_the_cash_and_the_rest_stays_open() -> None:
    broker = _broker("1500")
    broker.submit(_order("buy", 40))

    fills = broker.trade(_bars(), LIQUIDITY)

    # 1,500 pay for 14 shares at 101.
    assert _quantities(fills) == [(0, 10), (1, 4)]
    assert broker.books == Books(Decimal("86"), {1: 14})
    assert (broker.orders[0].status, broker.orders[0].remaining) == ("open", 26)


def test_no_volume_means_no_fill_and_an_abnormal_day_fills_only_its_share() -> None:
    broker = _broker()
    broker.submit(_order("buy", 40))

    assert broker.trade(_bars(1, volume=0), LIQUIDITY) == ()
    assert broker.orders[0].remaining == 40
    # A hundredth of the usual volume: 10 shares per interval, of which one may be ours.
    assert _quantities(broker.trade(_bars(2, volume=40), LIQUIDITY)) == [
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
    ]
    # A hundred times the usual volume does not trade more than was planned.
    assert _quantities(broker.trade(_bars(3, volume=400_000), LIQUIDITY)) == [
        (0, 9),
        (1, 9),
        (2, 9),
        (3, 9),
    ]


def test_cancelling_in_the_middle_of_a_session_keeps_the_filled_part() -> None:
    broker = _broker()
    stopped, kept = _order("buy", 40, item=1), _order("buy", 40, item=2)
    _submit(broker, stopped, kept)
    broker.trade(_bars(), LIQUIDITY, stop=2)

    assert broker.cancel(stopped.order_key) == OrderState(stopped, 20, "cancelled")
    fills = broker.trade(_bars(), LIQUIDITY, first=2)

    assert {fill.order_key for fill in fills} == {kept.order_key}
    assert broker.books.positions == {1: 20, 2: 40}
    with pytest.raises(BrokerError, match="it is cancelled"):
        broker.cancel(stopped.order_key)
    with pytest.raises(BrokerError, match="it is filled"):
        broker.cancel(kept.order_key)
    with pytest.raises(BrokerError, match="unknown"):
        broker.cancel("0" * 64)


def test_an_order_submitted_during_a_session_waits_for_the_next_one() -> None:
    broker = _broker()
    broker.trade(_bars(), LIQUIDITY, stop=2)
    broker.submit(_order("buy", 40))

    assert broker.trade(_bars(), LIQUIDITY, first=2) == ()
    assert len(broker.trade(_bars(2), LIQUIDITY)) == 4


def test_a_sale_of_shares_that_are_not_free_and_a_second_copy_are_refused() -> None:
    broker = _broker("0", i1=100)
    first = _order("sell", 60, source=1)
    broker.submit(first)

    with pytest.raises(BrokerError, match="already submitted"):
        broker.submit(first)
    with pytest.raises(BrokerError, match="only 40 are held and not offered"):
        broker.submit(_order("sell", 41, source=2))
    with pytest.raises(BrokerError, match="only 0 are held"):
        broker.submit(_order("sell", 1, item=2))
    # A cancelled sale no longer offers its shares, but it can never be sent again.
    broker.cancel(first.order_key)
    broker.submit(_order("sell", 100, source=2))
    with pytest.raises(BrokerError, match="already submitted"):
        broker.submit(first)
    assert len(broker.orders) == 2


def test_every_interval_is_worked_once_and_in_order() -> None:
    broker = _broker()
    broker.submit(_order("buy", 400))
    with pytest.raises(BrokerError, match="out of turn"):
        broker.trade(_bars(1), LIQUIDITY, first=1)
    broker.trade(_bars(1), LIQUIDITY, stop=2)
    before = broker.to_json()

    for day, first in ((1, 0), (1, 1), (1, 3), (2, 2), (0, 0)):
        with pytest.raises(BrokerError):
            broker.trade(_bars(day), LIQUIDITY, first=first)
    for first, stop in ((2, 2), (2, 5), (-1, 2)):
        with pytest.raises(BrokerError, match="cannot trade intervals"):
            broker.trade(_bars(1), LIQUIDITY, first=first, stop=stop)
    assert broker.to_json() == before

    broker.trade(_bars(1), LIQUIDITY, first=2)
    with pytest.raises(BrokerError, match="out of turn"):
        broker.trade(_bars(1), LIQUIDITY)


def test_missing_market_data_or_an_order_from_the_future_changes_nothing() -> None:
    broker = _broker()
    _submit(broker, _order("buy", 40, item=1), _order("buy", 40, item=2, day=1))
    before = broker.to_json()
    bars, only_first = _bars(1), {1: LIQUIDITY[1]}

    with pytest.raises(BrokerError, match=r"no bar for instruments \[2\]"):
        broker.trade({1: bars[1]}, LIQUIDITY)
    with pytest.raises(BrokerError, match=r"no liquidity for instruments \[2\]"):
        broker.trade(bars, only_first)
    with pytest.raises(BrokerError, match="same session"):
        broker.trade({1: bars[1], 2: _bars(2)[2]}, LIQUIDITY)
    with pytest.raises(BrokerError, match="not decided before"):
        broker.trade(bars, LIQUIDITY)
    assert broker.to_json() == before


def test_dividends_are_paid_once_and_only_before_trading() -> None:
    broker = _broker("0", i1=30)
    bars = _bars(1, dividend=0.12345)

    # 30 x 0.12345 = 3.7035
    assert broker.pay_dividends(bars) == (Dividend(1, 30, Decimal("3.7035")),)
    assert broker.books.cash == Decimal("3.7035")
    with pytest.raises(BrokerError, match="already paid"):
        broker.pay_dividends(bars)
    broker.trade(_bars(2), LIQUIDITY, stop=1)
    with pytest.raises(BrokerError, match="too late"):
        broker.pay_dividends(_bars(2, dividend=1.0))
    with pytest.raises(BrokerError, match="no bar"):
        broker.pay_dividends({2: _bars(3)[2]})
    assert broker.books.cash == Decimal("3.7035")


def _reload(broker: SimulatedBroker) -> SimulatedBroker:
    """Through text, with the keys in another order, as a database may return them."""

    text = json.dumps(broker.to_json(), sort_keys=True, allow_nan=False)
    return SimulatedBroker.from_json(SETTINGS, json.loads(text))


@pytest.mark.parametrize("seed", range(5))
def test_random_trading_never_overdraws_and_a_reloaded_broker_behaves_the_same(
    monkeypatch: pytest.MonkeyPatch, seed: int
) -> None:
    _use_cost(
        monkeypatch,
        lambda quantity, market: (
            0.0002
            + 0.5 * math.sqrt(quantity / market["interval_volume"])
            + 0.1 * market["traded_before"] / market["session_volume"]
        ),
    )
    rng = random.Random(seed)
    steady = _broker("50000", i1=500)
    cash, held = steady.books.cash, {1: 500, 2: 0}
    source, short_of_cash = 0, 0

    for day in range(1, 31):
        reloaded = _reload(steady)
        for _ in range(rng.randrange(4)):
            source += 1
            side: Side = rng.choice(("buy", "sell"))
            order = _order(
                side, rng.randint(1, 400), item=rng.choice((1, 2)), source=source, day=day - 1
            )
            assert _attempt(steady, order) == _attempt(reloaded, order)
            reloaded = _reload(reloaded)
        bars = {
            item: MarketBar(
                item,
                _session(day),
                rng.uniform(20, 200),
                rng.uniform(20, 200),
                rng.choice((0, 300, 4000, 50_000)),
                rng.choice((0.0, 0.37)),
            )
            for item in (1, 2)
        }
        paid = steady.pay_dividends(bars)
        assert paid == reloaded.pay_dividends(bars)
        cash += sum((dividend.amount for dividend in paid), Decimal(0))

        middle = rng.randint(1, 3)
        for first, stop in ((0, middle), (middle, 4)):
            reloaded = _reload(reloaded)
            fills = steady.trade(bars, LIQUIDITY, first=first, stop=stop)
            assert fills == reloaded.trade(bars, LIQUIDITY, first=first, stop=stop)
            for fill in fills:
                cash += fill.cash_change
                held[fill.instrument_id] += fill.signed_quantity
                assert cash >= 0
                assert min(held.values()) >= 0
            waiting = [state for state in steady.orders if state.remaining]
            short_of_cash += any(state.order.side == "buy" for state in waiting) and cash < 200
            if waiting and rng.random() < 0.3:
                key = rng.choice(waiting).order.order_key
                reloaded = _reload(reloaded)
                assert steady.cancel(key) == reloaded.cancel(key)
        assert steady.to_json() == reloaded.to_json()
        assert steady.books == Books(cash, {item: count for item, count in held.items() if count})

    assert short_of_cash > 0


def _attempt(broker: SimulatedBroker, order: Order) -> str | None:
    """Submit ``order`` and return why it was refused, if it was."""

    try:
        broker.submit(order)
    except BrokerError as error:
        return str(error)
    return None
