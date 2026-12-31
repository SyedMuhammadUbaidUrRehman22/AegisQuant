"""What reading stored rows refuses. Writing them needs PostgreSQL: see test_stage8_storage.py."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from sqlalchemy.dialects.postgresql import psycopg

from execution_engine.contracts import Approval, Books, Order
from execution_engine.persistence import (
    ExecutionRepository,
    _account,
    _approval,
    _broker_key,
    _broker_state,
    _history,
    _order_state,
)
from risk_engine.persistence import _replay
from risk_engine.trading_state import (
    Authorization,
    StateEvent,
    TradingStateUnreadable,
    next_event,
)

CLOSE = datetime(2026, 12, 4, 21, tzinfo=UTC)
SOURCE = "a" * 64
ORDER = Order(1, "buy", 10, "rebalance", "vwap", CLOSE, 100.1, SOURCE)


def _row(*parts: dict[str, Any], **changes: Any) -> Any:
    """Stands for a row of the database."""

    values: dict[str, Any] = {}
    for part in parts:
        values |= part
    return SimpleNamespace(**(values | changes))


def _stored_order(**changes: Any) -> Any:
    return _row(ORDER.to_json(), {"order_key": ORDER.order_key, "decided_at": CLOSE}, **changes)


def _events(*names: str, filled: int = 0) -> list[Any]:
    return [
        _row(event=name, filled=filled if position else 0) for position, name in enumerate(names)
    ]


@pytest.mark.parametrize(
    ("events", "filled", "status", "remaining"),
    [
        (_events("submitted"), 0, "open", 10),
        (_events("submitted"), 4, "open", 6),
        (_events("submitted", "filled", filled=10), 10, "filled", 0),
        (_events("submitted", "cancelled", filled=4), 4, "cancelled", 0),
    ],
)
def test_an_order_is_rebuilt_from_its_events_and_fills(
    events: list[Any], filled: int, status: str, remaining: int
) -> None:
    state = _order_state(_stored_order(), events, filled)
    assert state.order == ORDER
    assert (state.status, state.filled, state.remaining) == (status, filled, remaining)


@pytest.mark.parametrize(
    ("changes", "events", "filled"),
    [
        ({"quantity": 11}, _events("submitted"), 0),
        ({"side": "sell"}, _events("submitted"), 0),
        ({"side": "steal"}, _events("submitted"), 0),
        ({"decision_price": 100.2}, _events("submitted"), 0),
        ({}, [], 0),
        ({}, _events("filled"), 0),
        ({}, _events("submitted"), 10),
        ({}, _events("submitted"), 11),
        ({}, _events("submitted", "submitted"), 0),
        ({}, _events("submitted", "filled", filled=10), 9),
        ({}, _events("submitted", "cancelled", filled=4), 5),
        ({}, _events("submitted", "cancelled", "cancelled", filled=4), 4),
    ],
)
def test_an_order_that_contradicts_its_events_or_fills_is_refused(
    changes: dict[str, Any], events: list[Any], filled: int
) -> None:
    with pytest.raises(ValueError, match="order"):
        _order_state(_stored_order(**changes), events, filled)


def test_an_approval_is_verified() -> None:
    approval = Approval(
        "risk_reduction", SOURCE, CLOSE, 3, ("CVaR falls", "é"), Authorization("A. Person", "Risk")
    )
    stored = approval.to_json() | {"approval_key": approval.approval_key, "session": CLOSE}
    assert _approval(_row(stored)) == approval
    for change in (
        {"findings": ["nothing was checked"]},
        {"person": "B. Person"},
        {"person": None, "reason": None},
        {"purpose": "liquidation"},
        {"state_position": 2},
        {"session": CLOSE + timedelta(days=1)},
    ):
        with pytest.raises(ValueError, match="stored approval"):
            _approval(_row(stored, change))


def test_orders_must_belong_to_their_approval() -> None:
    connection = Mock()
    for approval in (
        Approval("rebalance", "b" * 64, CLOSE, 0, ()),
        Approval("liquidation", SOURCE, CLOSE, 0, (), Authorization("A. Person", "Risk")),
    ):
        with pytest.raises(ValueError, match="purpose and the source of its approval"):
            ExecutionRepository(connection).save_approval(approval, [ORDER])
    connection.execute.assert_not_called()


def _compiled(statement: Any) -> str:
    """The SQL that PostgreSQL would get, on one line."""

    dialect = psycopg.dialect()  # type: ignore[no-untyped-call]
    return " ".join(str(statement.compile(dialect=dialect)).split())


def test_the_books_are_added_up_by_instrument() -> None:
    """Bought 3 shares of the first for 30.0003, and as many of the second were sold as bought.

    15 shares of the third became 7, with $0.5 for the half that was left.
    """

    connection = Mock()
    connection.scalar.return_value = Decimal("100.0000")
    fills = [
        _row(instrument_id=1, quantity=Decimal(3), paid=Decimal("30.0003")),
        _row(instrument_id=2, quantity=Decimal(0), paid=Decimal("-1.0000")),
        _row(instrument_id=3, quantity=Decimal(15), paid=Decimal(0)),
    ]
    splits = [_row(instrument_id=3, added=Decimal(-8), cash=Decimal("0.5000"))]
    connection.execute.return_value.all.side_effect = [fills, splits]
    assert ExecutionRepository(connection).books() == Books(Decimal("71.4997"), {1: 3, 3: 7})
    query = _compiled(connection.execute.call_args_list[0].args[0])
    assert (
        "JOIN execution_orders ON execution_orders.order_key = execution_fills.order_key" in query
    )
    assert "ELSE -execution_fills.quantity END * execution_fills.price) AS paid" in query


def test_open_orders_need_three_queries_however_many_there_are() -> None:
    connection = Mock()
    stored = _stored_order(number=0)
    events = [_row(order_key=ORDER.order_key, event="submitted", filled=0)]
    fills = [_row(order_key=ORDER.order_key, quantity=Decimal(4))]
    connection.execute.side_effect = [events, fills, [stored]]
    (state,) = ExecutionRepository(connection).orders(open_only=True)
    assert (state.status, state.filled) == ("open", 4)
    queries = [_compiled(call.args[0]) for call in connection.execute.call_args_list]
    assert len(queries) == 3
    for query in queries:
        assert "NOT IN (SELECT execution_order_events.order_key" in query
    assert queries[-1].endswith("ORDER BY execution_orders.number")


def _close(**changes: Any) -> list[Any]:
    """Cash of 20, two shares at 10.5 and one at 9: 50 dollars."""

    close = {"session": CLOSE, "cash": Decimal("20.0000"), "value": Decimal("50.0000")}
    return [
        _row(close, {"instrument_id": 1, "quantity": 2, "price": Decimal("10.5000")}, **changes),
        _row(close, {"instrument_id": 2, "quantity": 1, "price": Decimal("9.0000")}, **changes),
    ]


def test_the_account_must_add_up_to_its_value() -> None:
    account = _account(_close())
    assert (account.value, account.books.positions) == (Decimal(50), {1: 2, 2: 1})
    for rows in (
        _close()[:1],
        _close(cash=Decimal("20.0001")),
        _close(value=Decimal(51)),
        _close(price=Decimal("NaN")),
    ):
        with pytest.raises(ValueError, match="stored account of 2026-12-04"):
            _account(rows)


def test_the_history_of_the_account_is_in_dollars() -> None:
    first = _row(session=CLOSE - timedelta(days=1), cash=Decimal(60), worth=0, value=Decimal(60))
    last = _row(session=CLOSE, cash=Decimal(20), worth=Decimal(30), value=Decimal(50))
    history = _history([first, last], _account(_close()))
    assert history.values.tolist() == [60.0, 50.0]
    assert (history.positions, history.cash) == ({1: 21.0, 2: 9.0}, 20.0)
    first.worth = Decimal("0.0001")
    with pytest.raises(ValueError, match=r"2026-12-03 adds up to 60\.0001 instead of 60"):
        _history([first, last], _account(_close()))


def test_the_broker_record_is_verified_with_its_place() -> None:
    state = {"cash": "1000000.0000", "positions": {"1": 10}, "third": 1 / 3}
    stored = {"position": 4, "session": CLOSE, "state": state}
    stored["state_key"] = _broker_key(4, CLOSE, state)
    assert _broker_state(_row(stored)) == state
    for change in ({"state": state | {"cash": "2000000.0000"}}, {"position": 5}):
        with pytest.raises(ValueError, match="simulated broker does not match"):
            _broker_state(_row(stored, change))


def _log() -> tuple[StateEvent, StateEvent, StateEvent]:
    """Opened, halted by a person, and resumed."""

    opened = next_event(None, "opened", CLOSE, "Account opened")
    halted = next_event(opened, "manual_halt", CLOSE, "Holiday", person="A. Person")
    return opened, halted, next_event(halted, "recovery", CLOSE, "Back", person="A. Person")


def _stored(event: StateEvent, **changes: Any) -> Any:
    return _row(vars(event), {"event_key": event.event_key}, **changes)


def test_the_trading_state_is_the_last_entry_of_a_log_that_was_allowed() -> None:
    log = _log()
    assert _replay([]) is None
    for length in (1, 2, 3):
        assert _replay([_stored(event) for event in log[:length]]) == log[length - 1]


def test_a_trading_state_that_cannot_be_trusted_is_refused() -> None:
    opened, halted, active = _log()
    rows = [_stored(opened), _stored(halted), _stored(active)]
    # This entry has a valid identity, but nothing leads from open trading to a recovery.
    jump = StateEvent(1, "active", "recovery", CLOSE, "Back", "A. Person")
    for broken in (
        rows[1:],
        [rows[0], rows[2]],
        [rows[0], _stored(jump)],
        [rows[0], _stored(halted, state="active")],
        [rows[0], _stored(halted, reason="None"), rows[2]],
        [rows[0], _stored(halted, person=None)],
        [rows[0], _stored(halted, person="")],
        [rows[0], _stored(halted, cause="luck")],
        [_stored(opened, event_key="9" * 64)],
    ):
        with pytest.raises(TradingStateUnreadable, match="of the trading state"):
            _replay(broken)
