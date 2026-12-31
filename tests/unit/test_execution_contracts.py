"""Stage 8 contract: exact money, orders that cannot be misread, and costs with the right sign."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, cast

import numpy as np
import pytest

from execution_engine.contracts import (
    AccountValue,
    Approval,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    measure_slippage,
    to_money,
    utc_text,
)
from risk_engine.trading_state import Authorization

CLOSE = datetime(2026, 3, 2, 21, tzinfo=UTC)
NEXT_CLOSE = CLOSE + timedelta(days=1)
SOURCE = "a" * 64
PERSON = Authorization("Dana", "less risk before the holidays")


def _order(**changes: Any) -> Order:
    values: dict[str, Any] = {
        "instrument_id": 7,
        "side": "buy",
        "quantity": 10,
        "purpose": "rebalance",
        "algorithm": "vwap",
        "decided_at": CLOSE,
        "decision_price": 100.0,
        "source_key": SOURCE,
    }
    return Order(**(values | changes))


def _fill(order: Order, quantity: int, price: str, market_price: float, **changes: Any) -> Fill:
    values: dict[str, Any] = {
        "order_key": order.order_key,
        "instrument_id": order.instrument_id,
        "side": order.side,
        "session": NEXT_CLOSE,
        "interval": 0,
        "quantity": quantity,
        "price": Decimal(price),
        "market_price": market_price,
    }
    return Fill(**(values | changes))


def _approval(**changes: Any) -> Approval:
    values: dict[str, Any] = {
        "purpose": "risk_reduction",
        "source_key": SOURCE,
        "session": CLOSE,
        "state_position": 3,
        "findings": ("VaR falls", "CVaR falls"),
        "authorization": PERSON,
    }
    return Approval(**(values | changes))


def test_money_is_rounded_to_a_hundredth_of_a_cent() -> None:
    assert to_money(0.1) == Decimal("0.1")
    assert to_money(12.34567) == Decimal("12.3457")
    assert [to_money(Decimal(text)) for text in ("1.00005", "1.00015")] == [
        Decimal("1.0000"),
        Decimal("1.0002"),
    ]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), Decimal("NaN")])
def test_money_is_never_an_undefined_number(value: float | Decimal) -> None:
    with pytest.raises(ValueError, match="not an amount of money"):
        to_money(value)


def test_the_market_price_moves_in_a_straight_line_through_the_session() -> None:
    bar = MarketBar(7, NEXT_CLOSE, open=100, close=104, volume=1000)

    assert [bar.market_price(item, 4) for item in range(4)] == [100.5, 101.5, 102.5, 103.5]
    for outside in (-1, 4):
        with pytest.raises(ValueError, match="between 0 and 3"):
            bar.market_price(outside, 4)


def test_a_volatility_in_percent_is_refused() -> None:
    Liquidity(7, price=100, volatility=0.0, volume=0)  # Both unknown.
    for wrong in (1.2, -0.01, float("nan")):
        with pytest.raises(ValueError, match="not percent"):
            Liquidity(7, price=100, volatility=wrong, volume=1000)


@pytest.mark.parametrize("purpose", ["risk_reduction", "liquidation"])
def test_an_order_that_is_not_a_rebalance_can_only_sell(purpose: str) -> None:
    assert _order(purpose=purpose, side="sell").side == "sell"
    with pytest.raises(ValueError, match=f"a {purpose} order can only sell"):
        _order(purpose=purpose, side="buy")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"side": "Buy"}, "side must be one of buy, sell"),
        ({"purpose": "manual", "side": "sell"}, "purpose must be one of"),
        ({"algorithm": "market"}, "algorithm must be one of"),
        ({"quantity": 0}, "whole shares"),
        ({"quantity": -5}, "whole shares"),
        # It would have the identity of an order for 10 shares.
        ({"quantity": 10.5}, "whole shares"),
        ({"decision_price": float("nan")}, "decision_price must be positive"),
        ({"decided_at": datetime(2026, 3, 2, 21)}, "timezone-aware"),
        ({"source_key": "portfolio"}, "SHA-256"),
    ],
)
def test_an_order_that_makes_no_sense_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _order(**changes)


def test_the_identity_of_an_order_survives_storage_and_changes_with_every_field() -> None:
    order = _order(decision_price=0.1 + 0.2)
    stored = json.loads(json.dumps(order.to_json()))
    assert Order(**stored | {"decided_at": datetime.fromisoformat(stored["decided_at"])}) == order

    same = replace(
        order,
        instrument_id=cast(int, np.int64(7)),
        quantity=cast(int, np.int64(10)),
        decision_price=np.float64(0.1 + 0.2),
        decided_at=CLOSE.astimezone(timezone(timedelta(hours=-5))),
    )
    assert same.order_key == order.order_key

    others = [
        replace(order, instrument_id=8),
        replace(order, side="sell"),
        replace(order, quantity=11),
        replace(order, side="sell", purpose="liquidation"),
        replace(order, algorithm="twap"),
        replace(order, decided_at=NEXT_CLOSE),
        replace(order, decision_price=0.3),
        replace(order, source_key="b" * 64),
    ]
    assert len({order.order_key, *(other.order_key for other in others)}) == 9


def test_a_time_without_a_zone_has_no_stored_form() -> None:
    """Python would silently take it for the local time of this computer."""

    with pytest.raises(ValueError, match="timezone-aware"):
        utc_text(datetime(2026, 3, 2, 21))


def test_a_partly_filled_order_stays_open_until_it_is_complete() -> None:
    part = OrderState(_order()).after_fill(4)
    assert (part.filled, part.remaining, part.status) == (4, 6, "open")

    done = part.after_fill(6)
    assert (done.filled, done.remaining, done.status) == (10, 0, "filled")
    for wrong in (0, -1, 7):
        with pytest.raises(ValueError, match="at most what is still open"):
            part.after_fill(wrong)


def test_a_cancelled_order_keeps_its_fills_and_can_do_nothing_more() -> None:
    cancelled = OrderState(_order()).after_fill(4).after_cancellation()
    assert (cancelled.filled, cancelled.remaining, cancelled.status) == (4, 0, "cancelled")

    with pytest.raises(ValueError, match="still open"):
        cancelled.after_fill(1)
    with pytest.raises(ValueError, match="a cancelled order cannot be cancelled"):
        cancelled.after_cancellation()
    with pytest.raises(ValueError, match="a filled order cannot be cancelled"):
        OrderState(_order()).after_fill(10).after_cancellation()


@pytest.mark.parametrize(
    ("filled", "status", "message"),
    [
        (11, "filled", "beyond its quantity"),
        (-1, "open", "beyond its quantity"),
        (10, "open", "exactly when"),
        (10, "cancelled", "exactly when"),
        (9, "filled", "exactly when"),
        (2.5, "open", "whole shares"),
        (4, "canceled", "status must be one of"),
    ],
)
def test_an_impossible_order_state_is_refused(filled: Any, status: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        OrderState(_order(), filled, status)


def test_the_cash_of_a_fill_is_exact() -> None:
    bought = _fill(_order(), 3, "33.3333", 33.3)
    sold = _fill(_order(side="sell"), 3, "33.3333", 33.3)

    assert (bought.signed_quantity, bought.cash_change) == (3, Decimal("-99.9999"))
    assert (sold.signed_quantity, sold.cash_change) == (-3, Decimal("99.9999"))
    # Three times 0.1 is not 0.3 as a float.
    assert sum(_fill(_order(), 1, "0.1", 0.1).cash_change for _ in range(3)) == Decimal("-0.3")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"price": Decimal("100.00001")}, "steps of 0.0001"),
        ({"price": Decimal(0)}, "price must be positive"),
        ({"price": Decimal("NaN")}, "price must be positive"),
        ({"price": Decimal("Infinity")}, "price must be positive"),
        ({"side": "BUY"}, "side must be one of"),
        ({"quantity": 0}, "whole shares"),
        ({"quantity": 1.5}, "whole shares"),
        ({"interval": -1}, "interval must not be negative"),
        ({"market_price": 0.0}, "market_price must be positive"),
    ],
)
def test_a_fill_that_makes_no_sense_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_fill(_order(), 5, "100", 100.0), **changes)


def test_slippage_of_a_purchase_worked_out_by_hand() -> None:
    """Ten shares decided at 100, so 1000. The market asked 1014, the account paid 1014.32."""

    order = _order()
    fills = (_fill(order, 6, "101.02", 101.0), _fill(order, 4, "102.05", 102.0))
    slippage = measure_slippage(order, fills)

    assert slippage.cost == pytest.approx(0.00032)
    assert slippage.market_move == pytest.approx(0.014)
    assert slippage.total == pytest.approx(1014.32 / 1000 - 1)


def test_slippage_of_a_sale_worked_out_by_hand() -> None:
    """The same rise of the market is a gain for a sale, but the cost is still a loss."""

    order = _order(side="sell")
    fills = (_fill(order, 6, "100.98", 101.0), _fill(order, 4, "101.95", 102.0))
    slippage = measure_slippage(order, fills)

    assert slippage.cost == pytest.approx(0.00032)
    assert slippage.market_move == pytest.approx(-0.014)
    assert slippage.total == pytest.approx(1 - 1013.68 / 1000)


def test_slippage_of_a_partly_filled_order_counts_only_what_traded() -> None:
    small, large = _order(quantity=4), _order(quantity=1000)

    measured = [
        measure_slippage(order, (_fill(order, 4, "102.05", 102.0),)) for order in (small, large)
    ]
    assert measured[0] == measured[1]
    assert measured[0].total == pytest.approx(0.0205)


def test_slippage_refuses_fills_that_are_not_the_ones_of_the_order() -> None:
    order = _order()
    fill = _fill(order, 6, "101", 101.0)

    foreign = _fill(_order(quantity=20), 6, "101", 101.0)
    for wrong in ((), (fill, foreign), (replace(fill, side="sell"),)):
        with pytest.raises(ValueError, match="the fills of this order"):
            measure_slippage(order, wrong)
    with pytest.raises(ValueError, match="counted twice"):
        measure_slippage(order, (fill, fill))


def test_the_account_is_worth_its_cash_and_its_positions() -> None:
    books = Books(Decimal("50.25"), {7: 3, 9: 2})
    account = AccountValue(CLOSE, books, {7: Decimal("10.01"), 9: Decimal("5")})
    assert account.value == Decimal("90.28")
    assert AccountValue(CLOSE, Books(Decimal(100), {}), {}).value == 100


@pytest.mark.parametrize(
    ("cash", "positions", "prices", "message"),
    [
        ("100", {7: 3}, {}, "every position needs a price"),
        ("100", {}, {7: "10"}, "every position needs a price"),
        ("100", {7: 3}, {7: "0"}, "prices must be positive"),
        ("100", {7: 3}, {7: "NaN"}, "prices must be positive"),
        ("100", {7: -3}, {7: "10"}, "must not owe cash or shares"),
        ("-0.01", {7: 3}, {7: "10"}, "must not owe cash or shares"),
    ],
)
def test_an_account_that_cannot_be_valued_is_refused(
    cash: str, positions: dict[int, int], prices: dict[int, str], message: str
) -> None:
    books = Books(Decimal(cash), positions)
    with pytest.raises(ValueError, match=message):
        AccountValue(CLOSE, books, {item: Decimal(price) for item, price in prices.items()})


def test_books_keep_wrong_signs_for_the_comparison_but_no_undefined_numbers() -> None:
    assert Books(Decimal(-5), {7: -3}).positions == {7: -3}

    with pytest.raises(ValueError, match="zero shares"):
        Books(Decimal(5), {7: 0})
    with pytest.raises(ValueError, match="whole shares"):
        Books(Decimal(5), {7: 1.5})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="finite"):
        Books(Decimal("NaN"), {})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"authorization": None}, "a risk_reduction needs the authorization"),
        ({"purpose": "liquidation", "authorization": None}, "a liquidation needs"),
        ({"purpose": "rebalance"}, "not by a person"),
        ({"purpose": "other"}, "purpose must be one of"),
        ({"source_key": "x"}, "SHA-256"),
        ({"state_position": -1}, "state_position"),
        ({"session": datetime(2026, 3, 2, 21)}, "timezone-aware"),
    ],
)
def test_an_approval_that_permits_nothing_valid_is_refused(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _approval(**changes)


def test_the_identity_of_an_approval_changes_with_every_field() -> None:
    approval = _approval()
    others = [
        _approval(purpose="liquidation"),
        _approval(purpose="rebalance", authorization=None),
        _approval(source_key="b" * 64),
        _approval(session=NEXT_CLOSE),
        _approval(state_position=4),
        _approval(findings=("VaR falls",)),
        _approval(findings=("VaR falls, CVaR falls",)),
        _approval(authorization=Authorization("Robin", PERSON.reason)),
        _approval(authorization=Authorization(PERSON.person, "another reason")),
    ]
    assert len({approval.approval_key, *(other.approval_key for other in others)}) == 10
    assert json.loads(json.dumps(approval.to_json())) == approval.to_json()
