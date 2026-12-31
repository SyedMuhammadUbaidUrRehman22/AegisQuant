"""Comparing our books with the broker's, one kind of difference at a time."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from execution_engine.contracts import Books, Order, OrderState
from execution_engine.reconciliation import Difference, reconcile

CLOSE = datetime(2026, 9, 4, 20, tzinfo=UTC)
BOOKS = Books(Decimal("1000.0000"), {7: 100, 12: 50})


def _order(quantity: int = 100, instrument_id: int = 7) -> Order:
    return Order(instrument_id, "buy", quantity, "rebalance", "vwap", CLOSE, 50.0, "a" * 64)


def test_equal_books_have_no_difference_whatever_their_order() -> None:
    first, second = OrderState(_order(), 30), OrderState(_order(instrument_id=12), 100, "filled")
    same = Books(Decimal("1000"), {12: 50, 7: 100})
    assert reconcile(BOOKS, same, [first, second], [second, first]) == ()


def test_the_smallest_step_of_cash_is_a_difference() -> None:
    broker = Books(Decimal("1000.0001"), BOOKS.positions)
    (found,) = reconcile(BOOKS, broker, [], [])
    assert found == Difference("cash", Decimal("1000.0000"), Decimal("1000.0001"))
    assert str(found) == "cash: 1000.0000 in our books, 1000.0001 at the broker"


def test_positions_differ_in_size_or_are_missing_on_one_side() -> None:
    broker = Books(BOOKS.cash, {7: 99, 3: 5})
    assert reconcile(BOOKS, broker, [], []) == (
        Difference("position 3", 0, 5),
        Difference("position 7", 100, 99),
        Difference("position 12", 50, 0),
    )


def test_an_order_differs_in_what_was_filled_or_in_its_status() -> None:
    order = _order()
    key = f"order {order.order_key}"
    open_order = OrderState(order, 30)
    assert reconcile(BOOKS, BOOKS, [open_order], [OrderState(order, 40)]) == (
        Difference(key, "open with 30 of 100 shares filled", "open with 40 of 100 shares filled"),
    )
    assert reconcile(BOOKS, BOOKS, [open_order], [open_order.after_cancellation()]) == (
        Difference(
            key, "open with 30 of 100 shares filled", "cancelled with 30 of 100 shares filled"
        ),
    )


def test_an_order_is_missing_on_either_side_or_listed_twice() -> None:
    state = OrderState(_order())
    key, text = f"order {state.order.order_key}", "open with 0 of 100 shares filled"
    assert reconcile(BOOKS, BOOKS, [state], []) == (Difference(key, text, "missing"),)
    assert reconcile(BOOKS, BOOKS, [], [state]) == (Difference(key, "missing", text),)
    assert reconcile(BOOKS, BOOKS, [state], [state, state]) == (
        Difference(key, text, f"{text} and {text}"),
    )


def test_an_order_with_another_quantity_is_missing_on_both_sides() -> None:
    """The quantity is part of the key, so these are two different orders."""

    ours, theirs = OrderState(_order(100)), OrderState(_order(200))
    found = reconcile(BOOKS, BOOKS, [ours], [theirs])
    assert {item.subject: (item.ours, item.broker) for item in found} == {
        f"order {ours.order.order_key}": ("open with 0 of 100 shares filled", "missing"),
        f"order {theirs.order.order_key}": ("missing", "open with 0 of 200 shares filled"),
    }


def test_every_difference_is_reported_in_a_stable_order() -> None:
    states = [OrderState(_order(quantity)) for quantity in (1, 2, 3)]
    empty = Books(Decimal(0), {})
    found = reconcile(BOOKS, empty, states, [])
    keys = sorted(f"order {state.order.order_key}" for state in states)
    assert [item.subject for item in found] == ["cash", "position 7", "position 12", *keys]
    assert reconcile(BOOKS, empty, states[::-1], []) == found
