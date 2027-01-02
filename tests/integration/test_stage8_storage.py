"""Stage 8 storage and its triggers against PostgreSQL."""

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import CheckConstraint, Engine, Table, insert, inspect, text, update
from sqlalchemy.exc import IntegrityError, OperationalError

from config.settings import LiquidationSettings
from data_pipeline.schema.tables import metadata
from execution_engine.contracts import (
    AccountValue,
    Approval,
    Books,
    Fill,
    Order,
    OrderState,
    Split,
)
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.persistence import ExecutionRepository, read_account
from execution_engine.tables import (
    account_cash_movements,
    account_positions,
    account_splits,
    account_values,
    execution_approvals,
    execution_fills,
    execution_order_events,
    execution_orders,
    liquidation_results,
    liquidations,
    simulated_broker_states,
)
from portfolio_optimization.tables import portfolio_runs
from risk_engine import persistence
from risk_engine.account import ACCOUNT_KEY, Exposure
from risk_engine.artifacts import ResetRecord, TripRecord
from risk_engine.kill_switch import Trip
from risk_engine.persistence import RiskRepository, TradingStateRepository
from risk_engine.tables import kill_switch_trips, risk_decisions, trading_state_events
from risk_engine.trading_state import (
    Authorization,
    Cause,
    State,
    StateEvent,
    TradingStateUnreadable,
)
from tests.integration.test_stage5_scenarios import _count, _instruments
from tests.integration.test_stage6_portfolios import AS_OF
from tests.integration.test_stage7_decisions import _edit, _save_reset

WHO = Authorization("A. Person", "Losses reviewed")
SOURCE = "a" * 64
TABLES = {
    table.name: table
    for table in (
        trading_state_events,
        execution_approvals,
        execution_orders,
        execution_order_events,
        execution_fills,
        account_cash_movements,
        account_splits,
        account_values,
        account_positions,
        liquidations,
        liquidation_results,
        simulated_broker_states,
    )
}
# From an account that was just opened to each state.
PATHS: dict[State, tuple[Cause, ...]] = {
    "active": (),
    "halted": ("manual_halt",),
    "liquidating": ("manual_halt", "liquidation_started"),
}
pytestmark = pytest.mark.database


def _day(number: int) -> datetime:
    return AS_OF + timedelta(days=number)


def _open(engine: Engine, state: State = "active") -> StateEvent:
    """Open the account and lead it to ``state``."""

    with TradingStateRepository(engine).locked() as locked:
        event = locked.append("opened", AS_OF, "Account opened")
        for cause in PATHS[state]:
            event = locked.append(cause, AS_OF, WHO.reason, person=WHO.person)
    assert event.state == state
    return event


def _accept(engine: Engine, *sources: str, outcome: str = "accepted") -> None:
    """Store a verdict of the risk engine on the portfolio behind each source."""

    for source in sources:
        portfolio = insert(portfolio_runs).values(
            portfolio_key=source,
            family_key="f" * 64,
            optimizer_name="mean_variance",
            optimizer_version=1,
            instrument_ids=[1],
            problem={},
            settings={},
            calibration_config={},
            input_hash="e" * 64,
            as_of=AS_OF,
            risk_estimate="normal",
            cash_weight=0.0,
        )
        verdict = insert(risk_decisions).values(
            portfolio_key=source,
            decision_key="d" * 64,
            engine_version=1,
            settings={},
            outcome=outcome,
        )
        _execute(engine, portfolio, verdict)


def _order(instrument_id: int, side: Any = "buy", quantity: int = 10, **changes: Any) -> Order:
    order = Order(instrument_id, side, quantity, "rebalance", "vwap", AS_OF, 100 / 3, SOURCE)
    return replace(order, **changes)


def _approval(position: int = 0, purpose: Any = "rebalance", source: str = SOURCE) -> Approval:
    who = None if purpose == "rebalance" else WHO
    return Approval(purpose, source, AS_OF, position, ("all checks passed", "é"), who)


def _fill(order: Order, quantity: int, price: str, *, day: int = 1, interval: int = 0) -> Fill:
    return Fill(
        order.order_key,
        order.instrument_id,
        order.side,
        _day(day),
        interval,
        quantity,
        Decimal(price),
        100 / 7,
    )


def _trip(day: int = 1, family: str = ACCOUNT_KEY) -> TripRecord:
    return TripRecord(family, 1, Trip(_day(day), 1 / 6), 0.15, "c" * 64)


def _store[T](engine: Engine, action: Callable[[ExecutionRepository], T]) -> T:
    """Do ``action`` in one transaction, as the gate does."""

    with TradingStateRepository(engine).locked() as locked:
        return action(ExecutionRepository(locked.connection))


def _execute(engine: Engine, *statements: Any) -> None:
    """Plain SQL, past every check in the code."""

    with engine.begin() as connection:
        for statement in statements:
            connection.execute(statement)


def _approval_row(approval: Approval) -> Any:
    return insert(execution_approvals).values(
        approval.to_json() | {"approval_key": approval.approval_key, "session": approval.session}
    )


def _order_row(order: Order, approval: Approval, number: int = 0) -> Any:
    return insert(execution_orders).values(
        order.to_json()
        | {
            "order_key": order.order_key,
            "approval_key": approval.approval_key,
            "number": number,
            "decided_at": order.decided_at,
        }
    )


def _state_row(event: StateEvent) -> Any:
    return insert(trading_state_events).values(vars(event) | {"event_key": event.event_key})


def test_orders_fills_and_cancellations_round_trip(clean_engine: Engine) -> None:
    first, second, third = _instruments(clean_engine, "SPY", "QQQ", "TLT")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    bought, partly, waiting = _order(third), _order(first), _order(second)
    approval = _approval()
    _store(clean_engine, lambda r: r.save_approval(approval, [bought, partly, waiting]))
    fills = [
        _fill(bought, 6, "33.4001", interval=1),
        _fill(bought, 4, "33.5000", interval=12),
        _fill(partly, 3, "50.0000"),
    ]

    def trade(repository: ExecutionRepository) -> None:
        repository.save_cash(AS_OF, "deposit", Decimal("1000.0000"))
        repository.save_cash(_day(1), "dividend", Decimal("0.0003"))
        repository.save_fills(fills)

    _store(clean_engine, trade)
    expected = (
        OrderState(bought, 10, "filled"),
        OrderState(partly, 3, "open"),
        OrderState(waiting, 0, "open"),
    )
    # The order of sending counts, not that of the instruments.
    assert _store(clean_engine, lambda r: r.orders()) == expected
    assert _store(clean_engine, lambda r: r.orders(open_only=True)) == expected[1:]
    asked = (bought.order_key, waiting.order_key, "0" * 64)
    assert _store(clean_engine, lambda r: r.known(asked)) == set(asked[:2])
    assert _store(clean_engine, lambda r: r.known(())) == set()
    assert _store(clean_engine, lambda r: r.fills(bought.order_key)) == tuple(fills[:2])
    assert _store(clean_engine, lambda r: r.load_approval(approval.approval_key)) == approval
    # 1000 + 0.0003 - 6 * 33.4001 - 4 * 33.5 - 3 * 50 = 515.5997
    books = _store(clean_engine, lambda r: r.books())
    assert books == Books(Decimal("515.5997"), {third: 10, first: 3})

    _store(clean_engine, lambda r: r.save_cancellation(partly.order_key, _day(1), "halted"))
    cancelled = OrderState(partly, 3, "cancelled")
    assert _store(clean_engine, lambda r: r.orders())[1] == cancelled
    assert _store(clean_engine, lambda r: r.orders(open_only=True)) == expected[2:]
    with pytest.raises(ValueError, match="cancelled order cannot be cancelled"):
        _store(clean_engine, lambda r: r.save_cancellation(partly.order_key, _day(2), "again"))
    with pytest.raises(ValueError, match="at most what is still open"):
        _store(clean_engine, lambda r: r.save_fills([_fill(partly, 1, "50", day=2)]))
    with pytest.raises(ValueError, match="at most what is still open"):
        _store(clean_engine, lambda r: r.save_fills([_fill(waiting, 11, "50", day=2)]))
    with pytest.raises(KeyError):
        _store(clean_engine, lambda r: r.fills("9" * 64))


def test_a_position_that_was_sold_again_disappears_from_the_books(clean_engine: Engine) -> None:
    (item,) = _instruments(clean_engine, "SPY")
    _open(clean_engine)
    _accept(clean_engine, SOURCE, "b" * 64)
    bought, sold = _order(item), _order(item, "sell", source_key="b" * 64)

    def trade(repository: ExecutionRepository) -> None:
        repository.save_cash(AS_OF, "deposit", Decimal(1000))
        repository.save_approval(_approval(), [bought])
        repository.save_fills([_fill(bought, 10, "20.0000")])
        repository.save_approval(_approval(source="b" * 64), [sold])
        repository.save_fills([_fill(sold, 10, "21.0001", day=2)])

    _store(clean_engine, trade)
    assert _store(clean_engine, lambda r: r.books()) == Books(Decimal("1010.0010"), {})


def test_a_split_counts_between_the_fills_before_and_after_it(clean_engine: Engine) -> None:
    """15 shares bought at $20 become 7 of $40 and $20 in cash. Then 10 more are bought."""

    item, other = _instruments(clean_engine, "SPY", "TLT")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    bought = _order(item, quantity=25)
    split = Split(item, Decimal("0.5"), Decimal(40))

    def trade(repository: ExecutionRepository) -> None:
        repository.save_cash(AS_OF, "deposit", Decimal(1000))
        repository.save_approval(_approval(), [bought])
        repository.save_fills([_fill(bought, 15, "20.0000")])
        repository.save_split(_day(2), split)
        assert repository.books() == Books(Decimal(720), {item: 7})
        repository.save_fills([_fill(bought, 10, "41.0000", day=2)])
        with pytest.raises(ValueError, match="is not held"):
            repository.save_split(_day(2), replace(split, instrument_id=other))

    _store(clean_engine, trade)
    assert _store(clean_engine, lambda r: r.books()) == Books(Decimal(310), {item: 17})
    assert _store(clean_engine, lambda r: r.split_since(_day(1))) == (item,)
    assert _store(clean_engine, lambda r: r.split_since(_day(2))) == ()


def test_a_source_is_approved_only_once(clean_engine: Engine) -> None:
    (item,) = _instruments(clean_engine, "SPY")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    assert not _store(clean_engine, lambda r: r.is_submitted("rebalance", SOURCE))
    # Without orders too: the portfolio was already what the account held.
    _store(clean_engine, lambda r: r.save_approval(_approval(), []))
    assert _store(clean_engine, lambda r: r.is_submitted("rebalance", SOURCE))
    assert not _store(clean_engine, lambda r: r.is_submitted("liquidation", SOURCE))
    again = replace(_approval(), findings=("other words",))
    with pytest.raises(ValueError, match="was already sent"):
        _store(clean_engine, lambda r: r.save_approval(again, [_order(item)]))
    with pytest.raises(IntegrityError, match="uq_execution_approvals_purpose_source_key"):
        _execute(clean_engine, _approval_row(again))
    assert _count(clean_engine, execution_orders) == 0


def test_the_account_is_read_as_of_a_close(clean_engine: Engine) -> None:
    first, second = _instruments(clean_engine, "SPY", "QQQ")
    opened = AccountValue(AS_OF, Books(Decimal("1000.5000"), {}), {})
    traded = AccountValue(
        _day(1),
        Books(Decimal("100.2500"), {first: 3, second: 40}),
        {first: Decimal("200.0100"), second: Decimal("7.5000")},
    )
    assert _store(clean_engine, lambda r: r.last_account()) is None
    for value in (opened, traded):
        _store(clean_engine, lambda r, value=value: r.save_account(value))  # type: ignore[misc]
        assert _store(clean_engine, lambda r: r.last_account()) == value
        with pytest.raises(ValueError, match="already stored up to"):
            _store(clean_engine, lambda r, value=value: r.save_account(value))  # type: ignore[misc]
    fractions = replace(opened, session=_day(2), books=Books(Decimal("0.00001"), {}))
    with pytest.raises(ValueError, match="cash must be in steps"):
        _store(clean_engine, lambda r: r.save_account(fractions))

    assert read_account(clean_engine, AS_OF - timedelta(microseconds=1)) is None
    before = read_account(clean_engine, _day(1) - timedelta(microseconds=1))
    assert before is not None and before.sessions == (AS_OF,)
    history = read_account(clean_engine, _day(9))
    assert history is not None and history.sessions == (AS_OF, _day(1))
    # 100.25 + 3 * 200.01 + 40 * 7.5 = 1000.28
    assert history.values.tolist() == [1000.5, 1000.28]
    assert (history.positions, history.cash) == ({first: 600.03, second: 300.0}, 100.25)

    # An edit of an earlier close is noticed too, although only its sum is read.
    _store(clean_engine, lambda r: r.save_account(replace(opened, session=_day(2))))
    history = read_account(clean_engine, _day(9))
    assert history is not None and history.positions == {}
    edit = update(account_positions).values(quantity=41)
    _edit(clean_engine, edit.where(account_positions.c.instrument_id == second))
    with pytest.raises(ValueError, match=r"stored account .* adds up to 1007\.7800 instead of"):
        read_account(clean_engine, _day(9))


def test_the_latest_record_of_the_broker_is_read(clean_engine: Engine) -> None:
    assert _store(clean_engine, lambda r: r.load_broker()) is None
    for cash in ("1.0000", "2.0000"):
        # The keys are not sorted and the number has no exact decimal form.
        state = {"z": cash, "orders": [{"b": 1 / 3, "a": None}]}
        _store(clean_engine, lambda r, state=state: r.save_broker(AS_OF, state))  # type: ignore[misc]
        assert _store(clean_engine, lambda r: r.load_broker()) == state


@pytest.mark.parametrize("before", [None, Exposure(1000.0, 1 / 30, 1 / 24)])
def test_only_one_liquidation_is_open(clean_engine: Engine, before: Exposure | None) -> None:
    policy = LiquidationSettings(fraction=1.0, max_participation=0.2, max_sessions=5)
    started = Liquidation(AS_OF, WHO, policy, {7: 10, 12: 3}, 1000 / 3, before)
    second = replace(started, session=_day(3))
    result = LiquidationResult(started.liquidation_key, _day(2), "completed", "all sold", 0, before)
    assert _store(clean_engine, lambda r: r.open_liquidation()) is None
    with pytest.raises(ValueError, match="no open liquidation"):
        _store(clean_engine, lambda r: r.save_liquidation_result(result))
    _store(clean_engine, lambda r: r.save_liquidation(started))
    assert _store(clean_engine, lambda r: r.open_liquidation()) == started
    with pytest.raises(ValueError, match="has not ended yet"):
        _store(clean_engine, lambda r: r.save_liquidation(second))
    columns = [column.name for column in liquidations.c if column.name != "liquidation_key"]
    copied = ", ".join(columns)
    with pytest.raises(IntegrityError, match="another liquidation has not ended yet"):
        _execute(
            clean_engine,
            text(
                f"INSERT INTO liquidations (liquidation_key, {copied}) "
                f"SELECT repeat('9', 64), {copied} FROM liquidations"
            ),
        )
    _store(clean_engine, lambda r: r.save_liquidation_result(result))
    assert _store(clean_engine, lambda r: r.open_liquidation()) is None
    _store(clean_engine, lambda r: r.save_liquidation(second))
    assert _store(clean_engine, lambda r: r.open_liquidation()) == second


def _fill_every_table(engine: Engine) -> tuple[Order, Approval]:
    """One row or more in each table of Stage 8."""

    (item,) = _instruments(engine, "SPY")
    _open(engine)
    _accept(engine, SOURCE)
    order, approval = _order(item), _approval()
    policy = LiquidationSettings(fraction=1.0, max_participation=0.2, max_sessions=5)
    liquidation = Liquidation(AS_OF, WHO, policy, {item: 1}, 100.0, None)
    ended = LiquidationResult(liquidation.liquidation_key, _day(1), "failed", "too slow", 1.0, None)

    def store(repository: ExecutionRepository) -> None:
        repository.save_approval(approval, [order])
        repository.save_fills([_fill(order, 4, "10.0000")])
        repository.save_split(_day(1), Split(item, Decimal(1), Decimal(10)))
        repository.save_cancellation(order.order_key, _day(1), "halted")
        repository.save_cash(AS_OF, "deposit", Decimal(1000))
        value = AccountValue(AS_OF, Books(Decimal(960), {item: 4}), {item: Decimal(10)})
        repository.save_account(value)
        repository.save_broker(AS_OF, {"cash": "960.0000"})
        repository.save_liquidation(liquidation)
        repository.save_liquidation_result(ended)

    _store(engine, store)
    for table in TABLES.values():
        assert _count(engine, table) > 0
    return order, approval


def test_no_row_can_be_changed_or_deleted(clean_engine: Engine) -> None:
    _fill_every_table(clean_engine)
    for table in TABLES.values():
        refused = f"rows of {table.name} are only added"
        with pytest.raises(IntegrityError, match=refused):
            _execute(clean_engine, update(table).values(created_at=AS_OF))
        with pytest.raises(IntegrityError, match=refused):
            _execute(clean_engine, table.delete())


@pytest.mark.parametrize(
    ("table", "values"),
    [
        (execution_approvals, {"findings": ["nothing was checked"]}),
        (execution_approvals, {"session": _day(1)}),
        (execution_orders, {"side": "sell"}),
        (execution_orders, {"quantity": 11}),
        (execution_orders, {"decision_price": 33.0}),
        (execution_order_events, {"filled": 5}),
        (execution_fills, {"quantity": 5}),
        (account_values, {"cash": Decimal(961)}),
        (account_positions, {"quantity": 5}),
        (account_positions, {"price": Decimal(11)}),
        (simulated_broker_states, {"state": {"cash": "961.0000"}}),
    ],
)
def test_edited_rows_are_refused(
    clean_engine: Engine, table: Table, values: dict[str, Any]
) -> None:
    order, approval = _fill_every_table(clean_engine)
    edit = update(table).values(values)
    if table is execution_order_events:
        edit = edit.where(table.c.position == 1)
    _edit(clean_engine, edit)
    readers: dict[Table, Callable[[ExecutionRepository], object]] = {
        execution_approvals: lambda r: r.load_approval(approval.approval_key),
        account_values: lambda r: r.last_account(),
        account_positions: lambda r: r.last_account(),
        simulated_broker_states: lambda r: r.load_broker(),
    }
    with pytest.raises(ValueError, match="stored"):
        _store(clean_engine, readers.get(table, lambda r: r.orders()))
    if table in (account_values, account_positions):
        with pytest.raises(ValueError, match="stored account"):
            read_account(clean_engine, _day(9))
    if table in (execution_orders, execution_fills):
        with pytest.raises(ValueError, match="stored"):
            _store(clean_engine, lambda r: r.fills(order.order_key))


@pytest.mark.parametrize(
    ("table", "values", "constraint"),
    [
        (execution_approvals, {"person": "A. Person"}, "authorization_present"),
        (execution_approvals, {"findings": {}}, "findings_array"),
        (execution_orders, {"purpose": "liquidation"}, "only_a_rebalance_buys"),
        (execution_orders, {"decision_price": float("nan")}, "decision_price_positive"),
        (execution_orders, {"quantity": 0}, "quantity_positive"),
        (execution_order_events, {"position": 2}, "one_start_one_end"),
        (execution_order_events, {"reason": None}, "cancellation_explained"),
        (execution_fills, {"price": Decimal("NaN")}, "price_positive"),
        (execution_fills, {"market_price": float("inf")}, "market_price_positive"),
        (account_cash_movements, {"amount": Decimal(-1)}, "amount_nonnegative"),
        (account_cash_movements, {"amount": Decimal("NaN")}, "amount_nonnegative"),
        (account_splits, {"ratio": Decimal("NaN")}, "ratio_positive"),
        (account_splits, {"shares_before": 0}, "shares_range"),
        (account_splits, {"cash": Decimal(-1)}, "cash_nonnegative"),
        (account_values, {"cash": Decimal(-1)}, "cash_nonnegative"),
        (account_values, {"value": Decimal("NaN")}, "value_range"),
        (account_positions, {"quantity": -4}, "quantity_positive"),
        (liquidations, {"gross": float("nan")}, "gross_nonnegative"),
        (liquidation_results, {"outcome": "maybe"}, "outcome_known"),
        (trading_state_events, {"cause": "manual_halt"}, "person_present"),
        (trading_state_events, {"cause": "kill_switch"}, "trip_present"),
    ],
)
def test_database_rejects_invalid_rows(
    clean_engine: Engine, table: Table, values: dict[str, Any], constraint: str
) -> None:
    _fill_every_table(clean_engine)
    edit = update(table).values(values)
    if table is execution_order_events:
        edit = edit.where(table.c.position == 1)
    with pytest.raises(IntegrityError, match=f"ck_{table.name}_{constraint}"):
        _edit(clean_engine, edit)


def _start_liquidation(engine: Engine) -> str:
    """Store a liquidation and return its key."""

    policy = LiquidationSettings(fraction=1.0, max_participation=0.2, max_sessions=5)
    started = Liquidation(AS_OF, WHO, policy, {1: 10}, 1000.0, None)
    _store(engine, lambda r: r.save_liquidation(started))
    return started.liquidation_key


@pytest.mark.parametrize("state", ["active", "halted", "liquidating"])
@pytest.mark.parametrize("purpose", ["rebalance", "risk_reduction", "liquidation"])
def test_plain_sql_cannot_send_an_order_that_the_state_forbids(
    clean_engine: Engine, state: State, purpose: Any
) -> None:
    (item,) = _instruments(clean_engine, "SPY")
    position = _open(clean_engine, state).position
    _accept(clean_engine, SOURCE)
    source = _start_liquidation(clean_engine) if purpose == "liquidation" else SOURCE
    approval = _approval(position, purpose, source)
    order = _order(item, "sell", purpose=purpose, source_key=source)
    statements = _approval_row(approval), _order_row(order, approval)
    allowed = {
        ("rebalance", "active"),
        ("risk_reduction", "active"),
        ("risk_reduction", "halted"),
        ("liquidation", "liquidating"),
    }
    if (purpose, state) in allowed:
        _execute(clean_engine, *statements)
        return
    with pytest.raises(IntegrityError, match=f"{purpose} order is not allowed while .* {state}"):
        _execute(clean_engine, *statements)
    assert _count(clean_engine, execution_orders) == 0


def test_nothing_is_approved_before_the_account_is_opened(clean_engine: Engine) -> None:
    _accept(clean_engine, SOURCE)
    with pytest.raises(IntegrityError, match="not allowed while trading is not opened"):
        _execute(clean_engine, _approval_row(_approval()))


def test_plain_sql_can_only_rebalance_into_an_accepted_portfolio(clean_engine: Engine) -> None:
    _open(clean_engine)
    unjudged, vetoed, reducing = "1" * 64, "2" * 64, "3" * 64
    _accept(clean_engine, vetoed, outcome="vetoed")
    _accept(clean_engine, reducing, outcome="accepted_reducing_risk")
    for source in (unjudged, vetoed):
        with pytest.raises(IntegrityError, match=f"has not accepted the portfolio {source}"):
            _execute(clean_engine, _approval_row(_approval(source=source)))
    _execute(clean_engine, _approval_row(_approval(source=reducing)))


def test_plain_sql_can_only_sell_for_a_liquidation_that_is_open(clean_engine: Engine) -> None:
    position = _open(clean_engine, "liquidating").position
    key = _start_liquidation(clean_engine)
    with pytest.raises(IntegrityError, match="there is no open liquidation a"):
        _execute(clean_engine, _approval_row(_approval(position, "liquidation")))
    ended = LiquidationResult(key, AS_OF, "completed", "all sold", 0.0, None)
    _store(clean_engine, lambda r: r.save_liquidation_result(ended))
    with pytest.raises(IntegrityError, match=f"there is no open liquidation {key}"):
        _execute(clean_engine, _approval_row(_approval(position, "liquidation", key)))


def test_plain_sql_cannot_rebalance_while_a_trip_is_open(clean_engine: Engine) -> None:
    """The trip is from before the account here, so it did not halt trading."""

    first, second = _instruments(clean_engine, "SPY", "QQQ")
    RiskRepository(clean_engine).save_trip(_trip())
    assert _open(clean_engine).state == "active"
    _accept(clean_engine, SOURCE)
    reduction = _approval(purpose="risk_reduction", source="b" * 64)
    sale = _order(second, "sell", purpose="risk_reduction", source_key="b" * 64)
    _execute(clean_engine, _approval_row(reduction), _order_row(sale, reduction))
    statements = _approval_row(_approval()), _order_row(_order(first), _approval(), 1)
    with pytest.raises(IntegrityError, match="while the kill switch is tripped"):
        _execute(clean_engine, *statements)
    _save_reset(clean_engine, ResetRecord(_trip(), _day(2), "A. Person", "Reviewed"))
    _execute(clean_engine, *statements)


def test_plain_sql_cannot_stretch_an_approval(clean_engine: Engine) -> None:
    first, second = _instruments(clean_engine, "SPY", "QQQ")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    approval = _approval()
    approve = _approval_row(approval)
    for other in (
        _order(first, source_key="b" * 64),
        _order(first, "sell", purpose="risk_reduction"),
    ):
        with pytest.raises(IntegrityError, match="must be those of its approval"):
            _execute(clean_engine, approve, _order_row(other, approval))
    unknown = _order_row(_order(first), replace(approval, findings=()))
    with pytest.raises(IntegrityError, match="needs a stored approval"):
        _execute(clean_engine, approve, unknown)
    # Even in one transaction, a halt and a recovery end what was approved before them.
    halt = StateEvent(1, "halted", "manual_halt", AS_OF, "Holiday", "A. Person")
    resumed = StateEvent(2, "active", "recovery", AS_OF, "Back", "A. Person")
    order = _order_row(_order(first), approval)
    with pytest.raises(IntegrityError, match="has changed since the order was approved"):
        _execute(clean_engine, approve, _state_row(halt), _state_row(resumed), order)
    _execute(clean_engine, approve, order)
    # Nobody checked this one when the approval was given.
    with pytest.raises(IntegrityError, match="same transaction as its approval"):
        _execute(clean_engine, _order_row(_order(second), approval, 1))


def test_a_sale_that_reduces_risk_cannot_become_a_purchase(clean_engine: Engine) -> None:
    (item,) = _instruments(clean_engine, "SPY")
    _open(clean_engine)
    approval = _approval(purpose="risk_reduction")
    row = _order(item, "sell", purpose="risk_reduction").to_json() | {
        "side": "buy",
        "order_key": "9" * 64,
        "approval_key": approval.approval_key,
        "number": 0,
        "decided_at": AS_OF,
    }
    with pytest.raises(IntegrityError, match="only_a_rebalance_buys"):
        _execute(clean_engine, _approval_row(approval), insert(execution_orders).values(row))


def test_an_approval_must_name_the_last_entry_of_the_state(clean_engine: Engine) -> None:
    last = _open(clean_engine, "halted").position
    with pytest.raises(IntegrityError, match="under the last entry"):
        _execute(clean_engine, _approval_row(_approval(last - 1, "risk_reduction")))
    _execute(clean_engine, _approval_row(_approval(last, "risk_reduction")))


def test_an_order_cannot_be_checked_against_an_old_snapshot(clean_engine: Engine) -> None:
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    old = clean_engine.execution_options(isolation_level="REPEATABLE READ")
    with pytest.raises(IntegrityError, match="READ COMMITTED"):
        _execute(old, _approval_row(_approval()))


def _fill_row(order: Order, quantity: int, interval: int = 0) -> Any:
    return insert(execution_fills).values(
        order_key=order.order_key,
        session=_day(1),
        interval=interval,
        quantity=quantity,
        price=Decimal("10.0000"),
        market_price=10.0,
    )


def test_plain_sql_cannot_fill_more_than_what_is_open(clean_engine: Engine) -> None:
    first, second = _instruments(clean_engine, "SPY", "QQQ")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    order, cancelled = _order(first), _order(second)
    _store(clean_engine, lambda r: r.save_approval(_approval(), [order, cancelled]))
    _store(clean_engine, lambda r: r.save_cancellation(cancelled.order_key, _day(1), "replaced"))
    with pytest.raises(IntegrityError, match="has ended cannot be filled"):
        _execute(clean_engine, _fill_row(cancelled, 1))
    with pytest.raises(IntegrityError, match="needs a stored order"):
        _execute(clean_engine, _fill_row(replace(order, quantity=99), 1))
    _execute(clean_engine, _fill_row(order, 6))
    # Two rows of one statement: the second must see the first.
    copied = text(
        "INSERT INTO execution_fills (order_key, session, interval, quantity, price, market_price) "
        "SELECT order_key, session, number, 3, price, market_price "
        "FROM execution_fills, generate_series(1, 2) AS number"
    )
    for statement in (_fill_row(order, 5, 1), copied):
        with pytest.raises(IntegrityError, match="must not be more than the order"):
            _execute(clean_engine, statement)
    _execute(clean_engine, _fill_row(order, 4, 1))


def test_a_halt_or_a_trip_stops_orders_that_are_still_open(clean_engine: Engine) -> None:
    """The gate cancels them. Until then, plain SQL cannot fill them either."""

    (item,) = _instruments(clean_engine, "SPY")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    order, trip = _order(item), _trip()
    _store(clean_engine, lambda r: r.save_approval(_approval(), [order]))
    alone = insert(kill_switch_trips).values(
        trip_key=trip.trip_key,
        family_key=trip.family_key,
        engine_version=1,
        session=trip.session,
        drawdown=trip.trip.drawdown,
        max_drawdown=trip.max_drawdown,
        data_hash=trip.data_hash,
    )
    with pytest.raises(IntegrityError, match="while the kill switch is tripped"):
        _execute(clean_engine, alone, _fill_row(order, 1))
    RiskRepository(clean_engine).save_trip(trip)
    with pytest.raises(IntegrityError, match="not allowed while trading is halted"):
        _execute(clean_engine, _fill_row(order, 1))
    assert _count(clean_engine, execution_fills) == 0


def test_a_temporary_table_cannot_stand_in_for_the_trading_state(clean_engine: Engine) -> None:
    _open(clean_engine, "halted")
    _accept(clean_engine, SOURCE)
    pretend = text(
        "CREATE TEMPORARY TABLE trading_state_events ON COMMIT DROP AS "
        "SELECT 1 AS position, 'active' AS state"
    )
    with pytest.raises(IntegrityError, match="not allowed while trading is halted"):
        _execute(clean_engine, pretend, _approval_row(_approval(1)))


def test_trading_cannot_recover_while_a_trip_is_open(clean_engine: Engine) -> None:
    _open(clean_engine)
    RiskRepository(clean_engine).save_trip(_trip())
    recovery = StateEvent(2, "active", "recovery", _day(2), "Back", "A. Person")
    with pytest.raises(IntegrityError, match="needs every trip of the kill switch to be reset"):
        _execute(clean_engine, _state_row(recovery))
    with TradingStateRepository(clean_engine).locked() as locked:
        locked.save_reset(ResetRecord(_trip(), _day(2), "A. Person", "Reviewed"))
        locked.append("recovery", _day(2), "Back", person="A. Person")
    assert TradingStateRepository(clean_engine).current() == recovery


@pytest.mark.parametrize(
    ("state", "event", "refusal"),
    [
        ("active", StateEvent(2, "halted", "manual_halt", AS_OF, "Later", "P"), "position 1, not"),
        ("halted", StateEvent(1, "halted", "reconciliation", AS_OF, "Same place"), "position 2"),
        ("active", StateEvent(1, "active", "recovery", AS_OF, "x", "P"), "lead from active to"),
        ("active", StateEvent(1, "liquidating", "liquidation_started", AS_OF, "x", "P"), "lead"),
        ("liquidating", StateEvent(3, "active", "recovery", AS_OF, "x", "P"), "cannot lead"),
        ("halted", StateEvent(2, "active", "recovery", _day(-1), "x", "P"), "dated before"),
    ],
)
def test_plain_sql_cannot_make_the_state_jump(
    clean_engine: Engine, state: State, event: StateEvent, refusal: str
) -> None:
    last = _open(clean_engine, state)
    with pytest.raises(IntegrityError, match=refusal):
        _execute(clean_engine, _state_row(event))
    assert TradingStateRepository(clean_engine).current() == last


def test_the_log_must_begin_with_the_opening(clean_engine: Engine) -> None:
    repository = TradingStateRepository(clean_engine)
    assert repository.current() is None
    halt = StateEvent(0, "halted", "manual_halt", AS_OF, "Holiday", "A. Person")
    with pytest.raises(IntegrityError, match="cannot lead from not opened to halted"):
        _execute(clean_engine, _state_row(halt))
    with repository.locked() as locked, pytest.raises(ValueError, match="not opened"):
        locked.append("manual_halt", AS_OF, "Holiday", person="A. Person")


def test_an_edited_or_shortened_log_is_unreadable(clean_engine: Engine) -> None:
    repository, events = TradingStateRepository(clean_engine), trading_state_events
    _open(clean_engine, "liquidating")
    original = update(events).where(events.c.position == 1)
    for statement in (
        original.values(reason="None"),
        original.values(reason=WHO.reason, person="B. Person"),
        events.delete().where(events.c.position == 1),
    ):
        _edit(clean_engine, statement)
        with pytest.raises(TradingStateUnreadable):
            repository.current()
        with pytest.raises(TradingStateUnreadable), repository.locked():
            pytest.fail("a broken log must not be handed over")


def test_whatever_is_done_under_the_lock_is_stored_together(clean_engine: Engine) -> None:
    repository = TradingStateRepository(clean_engine)
    with pytest.raises(RuntimeError, match="broker"), repository.locked() as locked:
        locked.append("opened", AS_OF, "Account opened")
        ExecutionRepository(locked.connection).save_cash(AS_OF, "deposit", Decimal(1))
        raise RuntimeError("the broker did not answer")
    assert repository.current() is None
    assert _count(clean_engine, account_cash_movements) == 0


def test_nobody_can_halt_or_trip_while_the_state_is_held(clean_engine: Engine) -> None:
    """A halt during a check would come too late for the order that the check allows."""

    last = _open(clean_engine)
    halt = StateEvent(1, "halted", "manual_halt", AS_OF, "Holiday", "A. Person")
    lock_timeout = text("SET LOCAL lock_timeout = '200ms'")
    lock = text("LOCK TABLE trading_state_events IN SHARE ROW EXCLUSIVE MODE")
    with TradingStateRepository(clean_engine).locked() as locked:
        assert locked.state == last
        # Plain SQL has to wait as well as the code, which takes this lock first.
        for statement in (_state_row(halt), lock):
            with pytest.raises(OperationalError, match="lock timeout"):
                _execute(clean_engine, lock_timeout, statement)
        # Showing the state does not need to wait.
        assert TradingStateRepository(clean_engine).current() == last
    _execute(clean_engine, lock_timeout, _state_row(halt))
    assert TradingStateRepository(clean_engine).current() == halt


def test_an_order_waits_for_a_halt_that_is_not_committed_yet(clean_engine: Engine) -> None:
    (item,) = _instruments(clean_engine, "SPY")
    _open(clean_engine)
    _accept(clean_engine, SOURCE)
    approval = _approval()
    order = (
        text("SET LOCAL lock_timeout = '200ms'"),
        _approval_row(approval),
        _order_row(_order(item), approval),
    )
    halt = StateEvent(1, "halted", "manual_halt", AS_OF, "Holiday", "A. Person")
    with clean_engine.begin() as connection:
        connection.execute(_state_row(halt))
        with pytest.raises(OperationalError, match="lock timeout"):
            _execute(clean_engine, *order)
    with pytest.raises(IntegrityError, match="not allowed while trading is halted"):
        _execute(clean_engine, *order)


@pytest.mark.parametrize("state", ["active", "halted", "liquidating"])
def test_a_trip_stops_trading_and_keeps_a_liquidation_going(
    clean_engine: Engine, state: State
) -> None:
    last = _open(clean_engine, state)
    assert RiskRepository(clean_engine).save_trip(_trip()) is True
    event = TradingStateRepository(clean_engine).current()
    assert event is not None
    assert event.state == ("liquidating" if state == "liquidating" else "halted")
    assert (event.position, event.cause) == (last.position + 1, "kill_switch")
    assert (event.trip_key, event.session) == (_trip().trip_key, _day(1))
    assert event.reason == "the drawdown of 16.67% is above the limit of 15.00%"
    assert RiskRepository(clean_engine).save_trip(_trip()) is False
    assert TradingStateRepository(clean_engine).current() == event


def test_a_trip_and_its_halt_are_stored_together_or_not_at_all(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    last = _open(clean_engine)

    def fail(*_: object) -> None:
        raise RuntimeError("connection lost")

    monkeypatch.setattr(persistence, "_insert_state", fail)
    with pytest.raises(RuntimeError, match="connection lost"):
        RiskRepository(clean_engine).save_trip(_trip())
    assert _count(clean_engine, kill_switch_trips) == 0
    assert TradingStateRepository(clean_engine).current() == last


def test_without_an_account_a_trip_is_stored_alone(clean_engine: Engine) -> None:
    assert RiskRepository(clean_engine).save_trip(_trip()) is True
    assert _count(clean_engine, kill_switch_trips) == 1
    assert _count(clean_engine, trading_state_events) == 0


def test_trips_are_seen_and_reset_under_the_lock(clean_engine: Engine) -> None:
    trips = _trip(1), _trip(2, "d" * 64)
    for trip in reversed(trips):
        RiskRepository(clean_engine).save_trip(trip)
    reset = ResetRecord(trips[0], _day(3), "A. Person", "Reviewed")
    with TradingStateRepository(clean_engine).locked() as locked:
        assert locked.open_trips() == trips
        assert locked.save_reset(reset) is True
        assert locked.save_reset(reset) is False
        assert locked.open_trips() == trips[1:]
        # Nobody else sees the reset before the end.
        assert RiskRepository(clean_engine).open_trips(_day(9)) == trips
    assert RiskRepository(clean_engine).open_trips(_day(9)) == trips[1:]


def test_migration_downgrades_and_upgrades_and_matches_metadata(migrated_engine: Engine) -> None:
    configuration = Config("alembic.ini")
    functions = text(
        "SELECT proname FROM pg_proc WHERE pronamespace = 'public'::regnamespace "
        "AND proname IN ('refuse_row_change', 'lock_trading_state', 'has_open_trip', "
        "'require_allowed_purpose', 'check_trading_state_event', 'check_execution_approval', "
        "'check_execution_order', 'check_execution_fill', 'check_liquidation')"
    )
    try:
        command.downgrade(configuration, "20261228_10")
        remaining = set(inspect(migrated_engine).get_table_names())
        assert not TABLES.keys() & remaining
        assert {"kill_switch_trips", "instruments"} <= remaining
        with migrated_engine.connect() as connection:
            assert connection.scalars(functions).all() == []
    finally:
        command.upgrade(configuration, "head")
    with migrated_engine.connect() as connection:
        assert len(connection.scalars(functions).all()) == 9
        context = MigrationContext.configure(
            connection,
            opts={
                "include_name": lambda name, kind, _parents: kind != "table" or name in TABLES,
                "include_object": lambda item, _name, kind, _reflected, _other: (
                    kind != "table" or item.name in TABLES
                ),
            },
        )
        assert compare_metadata(context, metadata) == []
        # Autogenerate ignores CHECK constraints, so compare their names separately.
        stored = set(
            connection.scalars(
                text(
                    "SELECT conname FROM pg_constraint JOIN pg_class ON pg_class.oid = conrelid "
                    "WHERE contype = 'c' AND relname = ANY(:names)"
                ),
                {"names": list(TABLES)},
            )
        )
    declared = {
        str(item.name)
        for table in TABLES.values()
        for item in table.constraints
        if isinstance(item, CheckConstraint)
    }
    assert stored == declared
