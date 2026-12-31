"""Whole-share orders from target weights, with sizes worked out by hand."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from config import load_settings
from execution_engine import sizing
from execution_engine.contracts import (
    AccountValue,
    Algorithm,
    Books,
    Liquidity,
    Order,
    to_money,
)
from execution_engine.sizing import rebalance_orders

CLOSE = datetime(2026, 12, 4, 21, tzinfo=UTC)
SETTINGS = load_settings("dev", environ={}).execution_engine
KEY = "a" * 64


@pytest.fixture(autouse=True)
def _algorithm(monkeypatch: pytest.MonkeyPatch) -> None:
    """``twap`` for an unknown volume, as documented, without the real schedules."""

    def choose(preferred: Algorithm, liquidity: Liquidity) -> Algorithm:
        return preferred if liquidity.volume else "twap"

    monkeypatch.setattr(sizing, "choose_algorithm", choose)


def _market(prices: Mapping[int, float]) -> dict[int, Liquidity]:
    return {item: Liquidity(item, price, 0.01, 1e6) for item, price in prices.items()}


def _account(cash: str, positions: Mapping[int, int], prices: Mapping[int, float]) -> AccountValue:
    closes = {item: to_money(prices[item]) for item in positions}
    return AccountValue(CLOSE, Books(Decimal(cash), positions), closes)


def _orders(
    weights: Mapping[int, float],
    account: AccountValue,
    market: Mapping[int, Liquidity],
    *,
    cash_buffer: float = 0.005,
    decided_at: datetime = CLOSE,
) -> tuple[Order, ...]:
    settings = SETTINGS.model_copy(update={"cash_buffer": cash_buffer})
    return rebalance_orders(
        weights, account, market, settings, portfolio_key=KEY, decided_at=decided_at
    )


def _trades(orders: tuple[Order, ...]) -> list[tuple[int, str, int]]:
    return [(order.instrument_id, order.side, order.quantity) for order in orders]


def test_orders_lead_from_the_account_to_the_weights_and_sales_come_first() -> None:
    """The account is worth 10,000: 2,000 cash, 30 at 100, 60 at 50 and 80 at 25.

    0.5% stays in cash, so 9,950 is invested: 40% is 3,980 or 39.8 shares at 100, 25% is 2,487.50 or
    49.75 shares at 50, and 35% is 3,482.50 or 87.06 shares at 40. The fourth has no weight.
    """

    prices = {9: 100.0, 4: 50.0, 7: 40.0, 2: 25.0}
    account = _account("2000", {9: 30, 4: 60, 2: 80}, prices)
    orders = _orders({9: 0.40, 4: 0.25, 7: 0.35}, account, _market(prices))
    assert _trades(orders) == [(2, "sell", 80), (4, "sell", 11), (7, "buy", 87), (9, "buy", 9)]
    assert [order.decision_price for order in orders] == [25.0, 50.0, 40.0, 100.0]
    assert {(order.purpose, order.source_key, order.decided_at) for order in orders} == {
        ("rebalance", KEY, CLOSE)
    }


def test_a_position_that_is_already_right_has_no_order() -> None:
    prices = {1: 100.0, 2: 50.0}
    account = _account("50", {1: 49, 2: 101}, prices)  # Worth 10,000.
    # 50% of 9,950 is 49.75 shares at 100 and 99.5 at 50.
    assert _trades(_orders({1: 0.5, 2: 0.5}, account, _market(prices))) == [(2, "sell", 2)]


def test_decimal_weights_do_not_lose_a_share_to_rounding() -> None:
    """30% of 1,000 is exactly 30 shares at 10, although the float 0.3 is a little below 30%."""

    account = _account("1000", {}, {})
    orders = _orders({1: 0.3, 2: 0.7}, account, _market({1: 10.0, 2: 10.0}), cash_buffer=0.0)
    assert _trades(orders) == [(1, "buy", 30), (2, "buy", 70)]


def test_a_weight_worth_less_than_a_share_buys_nothing() -> None:
    """The solver leaves traces near 1e-10 in assets that it does not want."""

    account = _account("1000000", {}, {})
    assert _orders({1: 1e-10}, account, _market({1: 10.0})) == ()


def test_each_order_uses_the_algorithm_that_its_liquidity_allows() -> None:
    account = _account("1000", {}, {})
    market = _market({1: 10.0}) | {2: Liquidity(2, 10.0, 0.0, 0.0)}
    orders = _orders({1: 0.5, 2: 0.5}, account, market)
    assert [order.algorithm for order in orders] == ["vwap", "twap"]


@pytest.mark.parametrize(
    ("weights", "changes", "message"),
    [
        ({1: -0.1, 2: 0.5}, {}, "between 0 and 1"),
        ({1: float("nan")}, {}, "between 0 and 1"),
        ({1: 0.6, 2: 0.41}, {}, "sum to more than one"),
        # Instrument 3 is held, instrument 4 is wanted, and neither has a price.
        ({1: 0.5}, {"account": _account("1", {3: 5}, {3: 10.0})}, r"instruments \[3\]"),
        ({1: 0.5, 4: 0.5}, {}, r"instruments \[4\]"),
        ({1: 0.5}, {"decided_at": CLOSE + timedelta(days=1)}, "settle` first"),
    ],
)
def test_unusable_inputs_are_refused(
    weights: dict[int, float], changes: dict[str, Any], message: str
) -> None:
    values: dict[str, Any] = {"account": _account("1000", {}, {}), "decided_at": CLOSE}
    values |= changes
    with pytest.raises(ValueError, match=message):
        _orders(
            weights,
            values["account"],
            _market({1: 10.0, 2: 10.0}),
            decided_at=values["decided_at"],
        )


def test_random_rebalances_are_paid_for_and_end_within_one_share_of_their_targets() -> None:
    rng = np.random.default_rng(8)
    for _ in range(300):
        items = range(1, 9)
        prices = {item: float(rng.uniform(5, 700)) for item in items}
        positions = {item: int(rng.integers(1, 3000)) for item in items if rng.random() < 0.6}
        account = _account(str(round(rng.uniform(0, 1e6), 4)), positions, prices)
        raw = rng.dirichlet(np.full(8, 0.5))
        weights = {item: float(raw[item - 1]) for item in items if rng.random() < 0.9}
        buffer = float(rng.choice([0.0, 0.005]))
        orders = _orders(weights, account, _market(prices), cash_buffer=buffer)

        cash, held = account.books.cash, dict(positions)
        for order in orders:  # Sales come first, so the cash may never run out on the way.
            signed = order.quantity if order.side == "buy" else -order.quantity
            cash -= signed * to_money(order.decision_price)
            held[order.instrument_id] = held.get(order.instrument_id, 0) + signed
            assert cash >= 0
        for item in items:
            price = float(to_money(prices[item]))
            target = (1 - buffer) * weights.get(item, 0.0) * float(account.value)
            assert -1e-6 <= target - held.get(item, 0) * price < price + 1e-6
