"""The simulated broker with the real schedules, costs and settings: nothing is replaced here."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pytest

from config.settings import load_settings
from execution_engine import contracts
from execution_engine.broker import SimulatedBroker
from execution_engine.contracts import (
    Algorithm,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    Side,
    measure_slippage,
)
from execution_engine.scheduling import almgren_chriss_shares

SETTINGS = load_settings("dev", environ={}).execution_engine
CURVE = SETTINGS.volume_curve
CLOSE = datetime(2024, 1, 2, 21, tzinfo=UTC)

# Prices per interval of the session that is worked out by hand below.
PURCHASED = (
    "100.6208 101.6223 102.6238 103.6252 104.6266 105.6280 106.6294 "
    "107.6308 108.6322 109.6336 110.6350 111.6365 112.6382"
).split()
SOLD = (
    "49.9399 49.9399 49.9398 49.9398 49.9397 49.9397 49.9396 "
    "49.9396 49.9396 49.9395 49.9395 49.9394 49.9393"
).split()


def _session(day: int) -> datetime:
    return CLOSE + timedelta(days=day)


def _bar(
    day: int = 1, *, item: int = 1, price: float = 100.0, volume: int = 1_000_000
) -> MarketBar:
    return MarketBar(item, _session(day), price, price, volume)


def _order(
    side: Side,
    quantity: int,
    *,
    item: int = 1,
    price: float = 100.0,
    algorithm: Algorithm = "vwap",
    source: int = 0,
    day: int = 0,
) -> Order:
    return Order(
        item, side, quantity, "rebalance", algorithm, _session(day), price, f"{source:064x}"
    )


def _broker(cash: str = "1000000", held: dict[int, int] | None = None) -> SimulatedBroker:
    return SimulatedBroker(SETTINGS, Books(Decimal(cash), held or {}))


def _trade(
    broker: SimulatedBroker, bar: MarketBar, *, volatility: float = 0.01
) -> tuple[Fill, ...]:
    known = Liquidity(bar.instrument_id, bar.open, volatility, 1_000_000)
    return broker.trade({bar.instrument_id: bar}, {bar.instrument_id: known})


def test_a_whole_session_of_a_purchase_and_a_sale_by_hand() -> None:
    broker = _broker("1200000", {2: 10_000})
    bought, sold = _order("buy", 10_000), _order("sell", 10_000, item=2, price=50.0)
    broker.submit(bought)
    broker.submit(sold)
    bars = {
        1: MarketBar(1, _session(1), 100.0, 113.0, 1_000_000),
        2: MarketBar(2, _session(1), 50.0, 50.0, 4_000_000),
    }
    liquidity = {1: Liquidity(1, 100.0, 0.01, 1e6), 2: Liquidity(2, 50.0, 0.02, 4e6)}

    fills = broker.trade(bars, liquidity)

    purchases = tuple(fill for fill in fills if fill.side == "buy")
    sales = tuple(fill for fill in fills if fill.side == "sell")
    # 10,000 shares times the volume curve.
    quantities = [1300, 800, 700, 600, 550, 500, 500, 500, 550, 600, 700, 900, 1800]
    assert [fill.quantity for fill in purchases] == quantities
    assert [fill.quantity for fill in sales] == quantities
    # From 100 to 113 in 13 intervals: $1 in each, and half of it until the middle of the first.
    assert [fill.market_price for fill in purchases] == pytest.approx(
        [100.5 + interval for interval in range(13)]
    )
    # Purchase: spread 0.0002, temporary 0.01 * sqrt(1%) = 0.001, permanent 0.314 * 0.01 * (traded
    # before + half of the fill) / 1,000,000. First: 100.5 * (1 + 0.0012 + 0.00000204) = 100.6208.
    assert [str(fill.price) for fill in purchases] == PURCHASED
    # Sale: temporary 0.02 * sqrt(0.25%) = 0.001 too. First: 50 * (1 - 0.0012 - 0.00000102).
    assert [str(fill.price) for fill in sales] == SOLD
    # 1,200,000 - 1,069,799.3700 + 499,396.1450
    assert broker.books == Books(Decimal("629596.7750"), {1: 10_000})

    # The market value of the purchase is 1,068,500, and 1,000,000 at the decision.
    slippage = measure_slippage(bought, purchases)
    assert slippage.market_move == pytest.approx(0.0685)
    assert slippage.cost == pytest.approx(0.00129937)
    # 0.0012 + 0.314 * 0.02 * 0.25% / 2 for the average share, up to the rounding of the prices.
    slippage = measure_slippage(sold, sales)
    assert slippage.market_move == pytest.approx(0, abs=1e-12)
    assert slippage.cost == pytest.approx(0.00120785, abs=1e-6)


def test_250000_dollars_in_an_etf_that_trades_100_million_a_day_cost_7_basis_points() -> None:
    broker, order = _broker(), _order("buy", 2500)
    broker.submit(order)

    fills = _trade(broker, _bar())

    # 0.25% of the volume: 0.0002 + 0.01 * sqrt(0.0025) + 0.314 * 0.01 * 0.0025 / 2
    assert measure_slippage(order, fills).cost == pytest.approx(0.000703925, abs=1e-6)


def test_a_single_share_trades_in_the_busiest_interval() -> None:
    broker = _broker()
    broker.submit(_order("buy", 1))

    assert [(fill.interval, fill.quantity) for fill in _trade(broker, _bar())] == [(12, 1)]


def test_an_instrument_that_hardly_trades_fills_nothing_until_a_tenth_is_a_share() -> None:
    broker = _broker()
    broker.submit(_order("buy", 3))

    assert _trade(broker, _bar(1, volume=5)) == ()
    # The last interval has 18% of the volume: a tenth of 9.9 shares, and then of 10.08.
    assert _trade(broker, _bar(2, volume=55)) == ()
    assert [fill.quantity for fill in _trade(broker, _bar(3, volume=56))] == [1]
    assert broker.orders[0].remaining == 2


def test_a_huge_sale_takes_a_tenth_a_day_and_its_permanent_impact_starts_anew() -> None:
    broker = _broker("0", {1: 350_000})
    broker.submit(_order("sell", 350_000))

    days = [_trade(broker, _bar(day)) for day in (1, 2, 3, 4)]

    assert [sum(fill.quantity for fill in fills) for fills in days] == [100_000] * 3 + [50_000]
    assert all(fill.quantity <= 100_000 * CURVE[fill.interval] for fill in sum(days, ()))
    # Within a session every sale is a little worse; the next session starts at the first price.
    prices = [fill.price for fill in days[0]]
    assert prices == sorted(set(prices), reverse=True)
    assert [fill.price for fill in days[1]] == prices
    assert broker.orders[0].status == "filled"
    assert broker.books.positions == {}


def test_a_sale_in_a_crash_receives_less_than_the_falling_market() -> None:
    broker, order = _broker("0", {1: 5000}), _order("sell", 5000)
    broker.submit(order)

    fills = _trade(broker, MarketBar(1, _session(1), 100.0, 60.0, 1_000_000), volatility=0.08)

    assert sum(fill.quantity for fill in fills) == 5000
    assert all(60 < fill.price < fill.market_price for fill in fills)
    # Interval k is at 100 - 40 * (k + 0.5) / 13, and the average k of the volume curve is 6.35.
    slippage = measure_slippage(order, fills)
    assert slippage.market_move == pytest.approx((40 * 6.85 / 13) / 100)
    assert 0.0002 < slippage.cost < 0.0002 + 0.08 * math.sqrt(0.005) + 0.001


def test_a_price_of_one_cent_keeps_exact_books() -> None:
    broker = _broker("5")
    broker.submit(_order("buy", 1000, price=0.01))

    fills = _trade(broker, _bar(price=0.01), volatility=0.05)

    # 0.01 * (1 + 0.0002 + 0.05 * sqrt(0.1%)) rounds to one cent, so $5 pay for 500 shares.
    assert {fill.price for fill in fills} == {Decimal("0.0100")}
    assert broker.books == Books(Decimal(0), {1: 500})


def test_opposite_orders_in_one_instrument_share_the_volume_limit() -> None:
    broker = _broker("100000000", {1: 60_000})
    broker.submit(_order("buy", 60_000, source=1))
    broker.submit(_order("sell", 60_000, source=2))

    fills = _trade(broker, _bar())

    assert sum(fill.quantity for fill in fills if fill.side == "sell") == 60_000
    assert sum(fill.quantity for fill in fills if fill.side == "buy") == 40_000
    for interval, share in enumerate(CURVE):
        traded = sum(fill.quantity for fill in fills if fill.interval == interval)
        assert traded <= 100_000 * share + 1e-6


def test_numpy_numbers_do_not_reach_the_fills_or_the_saved_broker() -> None:
    held = {np.int64(1): np.int64(500)}
    broker = SimulatedBroker(SETTINGS, Books(Decimal(0), held))  # type: ignore[arg-type]
    broker.submit(_order("sell", np.int64(1)))  # type: ignore[arg-type]

    fills = _trade(broker, _bar())

    assert [type(fill.quantity) for fill in fills] == [int]
    assert json.loads(json.dumps(broker.to_json()))["positions"] == {"1": 499}


def test_orders_that_are_done_do_not_slow_down_a_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """An order never leaves the record, and going through all of them means reading their keys."""

    named: list[Order] = []

    def key(order: Order) -> str:
        named.append(order)
        return contracts.content_key(order.to_json())

    def keys_read_in_a_session(done: int) -> int:
        old = [OrderState(_order("buy", 1, source=n + 1), 1, "filled") for n in range(done)]
        broker = SimulatedBroker(SETTINGS, Books(Decimal(1_000_000), {}), old)
        broker.submit(_order("buy", 100))
        named.clear()
        _trade(broker, _bar())
        return len(named)

    monkeypatch.setattr(Order, "order_key", property(key))
    assert keys_read_in_a_session(50) == keys_read_in_a_session(0) > 0


@pytest.mark.parametrize("risk_aversion", [1e-7, 1e-6, 1e-4])
def test_almgren_chriss_is_the_discrete_solution_of_the_paper(risk_aversion: float) -> None:
    settings = SETTINGS.model_copy(update={"risk_aversion": risk_aversion})
    quantity, count = 13_000, 13
    # One interval is the unit of time. Dollars per share: 100 * 2% / sqrt(13) of volatility, and
    # an impact of 100 * 2% * sqrt(1%) at 1,000 shares per interval.
    variance, eta = (100 * 0.02) ** 2 / 13, 100 * 0.02 * math.sqrt(0.01) / 1000
    kappa = math.acosh(1 + risk_aversion * variance / eta / 2)
    # Equation 18, with t the middle of an interval.
    expected = [
        2 * math.sinh(kappa / 2) / math.sinh(kappa * count) * math.cosh(kappa * (count - middle))
        for middle in np.arange(0.5, count)
    ]

    shares = almgren_chriss_shares(quantity, Liquidity(1, 100.0, 0.02, 1_300_000), settings)

    assert shares == pytest.approx(expected, rel=1e-6)


def _reload(broker: SimulatedBroker) -> SimulatedBroker:
    text = json.dumps(broker.to_json(), sort_keys=True, allow_nan=False)
    return SimulatedBroker.from_json(SETTINGS, json.loads(text))


def _random_run(seed: int, *, reload: bool) -> tuple[list[Fill], dict[str, object]]:
    """40 sessions in four instruments, one of which hardly trades. Checks the books on the way."""

    rng = random.Random(seed)
    price = {1: 100.0, 2: 37.0, 3: 8.0, 4: 0.5}
    usual = {1: 1_000_000, 2: 40_000, 3: 3000, 4: 60}
    broker = _broker("200000", {1: 500, 3: 900})
    cash, shares = Decimal(200_000), defaultdict(int, {1: 500, 3: 900})
    everything: list[Fill] = []
    for day in range(1, 41):
        for item in price:
            if rng.random() < 0.4:
                held = broker.books.positions.get(item, 0)
                offered = sum(
                    state.remaining
                    for state in broker.orders
                    if (state.order.side, state.order.instrument_id) == ("sell", item)
                )
                side: Side = "sell" if held > offered and rng.random() < 0.5 else "buy"
                most = held - offered if side == "sell" else rng.choice((1, 50, 20_000))
                algorithm: Algorithm = rng.choice(("vwap", "twap", "almgren_chriss"))
                quantity = rng.randint(1, most)
                broker.submit(
                    _order(
                        side,
                        quantity,
                        item=item,
                        price=price[item],
                        algorithm=algorithm,
                        source=day,
                        day=day - 1,
                    )
                )
        bars, liquidity = {}, {}
        for item, before in price.items():
            liquidity[item] = Liquidity(
                item, before, rng.choice((0.0, 0.01, 0.09)), rng.choice((0, usual[item]))
            )
            opened = before * rng.uniform(0.9, 1.1)
            price[item] = opened * rng.choice((0.6, 0.98, 1.0, 1.02, 1.3))
            volume = int(usual[item] * rng.choice((0, 0.1, 1, 1, 5)))
            dividend = rng.choice((0.0, 0.0, 0.12345))
            bars[item] = MarketBar(item, _session(day), opened, price[item], volume, dividend)

        before_dividends = dict(shares)
        for dividend_paid in broker.pay_dividends(bars):
            assert dividend_paid.quantity == before_dividends[dividend_paid.instrument_id]
            cash += dividend_paid.amount
        limit = rng.choice((None, 0.2))
        middle = rng.randint(1, 12)
        for first, stop in ((0, middle), (middle, 13)):
            if reload:
                broker = _reload(broker)
            fills = broker.trade(bars, liquidity, first=first, stop=stop, max_participation=limit)
            taken: dict[tuple[int, int], int] = defaultdict(int)
            for fill in fills:
                cash += fill.cash_change
                shares[fill.instrument_id] += fill.signed_quantity
                taken[fill.instrument_id, fill.interval] += fill.quantity
                assert cash >= 0
                assert shares[fill.instrument_id] >= 0
            for (item, interval), count in taken.items():
                volume_limit = (limit or 0.1) * bars[item].volume * CURVE[interval]
                assert count <= volume_limit * (1 + 1e-12)
            everything += fills
            waiting = [state.order.order_key for state in broker.orders if state.remaining]
            if waiting and rng.random() < 0.2:
                broker.cancel(rng.choice(waiting))
        assert broker.books == Books(cash, {item: count for item, count in shares.items() if count})

    for state in broker.orders:
        own = [fill for fill in everything if fill.order_key == state.order.order_key]
        assert sum(fill.quantity for fill in own) == state.filled
    assert {state.status for state in broker.orders} == {"open", "filled", "cancelled"}
    return everything, broker.to_json()


@pytest.mark.parametrize("seed", range(8))
def test_random_trading_keeps_exact_books_and_does_not_depend_on_saving(seed: int) -> None:
    result = _random_run(seed, reload=False)

    assert len(result[0]) > 100
    assert _random_run(seed, reload=False) == result
    assert _random_run(seed, reload=True) == result
