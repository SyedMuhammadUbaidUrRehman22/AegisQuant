"""Storage of orders, fills, the account, liquidations and the simulated broker's own record.

``ExecutionRepository`` works on one open connection, so the gate can commit an order together with
the trading state it was checked against. Rows are only added, never changed. Reading an edited row
raises ``ValueError``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

import numpy as np
from sqlalchemy import (
    ColumnElement,
    Connection,
    Engine,
    Row,
    Table,
    case,
    func,
    insert,
    select,
    true,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from config.settings import LiquidationSettings
from execution_engine.contracts import (
    PRICE_STEP,
    AccountValue,
    Approval,
    Books,
    Fill,
    Order,
    OrderState,
    Split,
    content_key,
    utc_text,
)
from execution_engine.liquidation import Liquidation, LiquidationResult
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
from monte_carlo.contracts import FloatArray
from risk_engine.account import AccountHistory, Exposure
from risk_engine.trading_state import Authorization

CashKind = Literal["deposit", "dividend"]


class ExecutionRepository:
    """Use it inside ``TradingStateRepository.locked()``, which keeps every other writer out."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection

    def save_approval(self, approval: Approval, orders: Sequence[Order]) -> None:
        """Store an approval with its orders and the event ``submitted`` for each.

        A second approval for the same purpose and source raises ``ValueError``.
        """

        source = (approval.purpose, approval.source_key)
        if any((order.purpose, order.source_key) != source for order in orders):
            raise ValueError("every order must have the purpose and the source of its approval")
        created = self._connection.execute(
            pg_insert(execution_approvals)
            .values(
                approval.to_json()
                | {"approval_key": approval.approval_key, "session": approval.session}
            )
            .on_conflict_do_nothing()
            .returning(execution_approvals.c.approval_key)
        ).first()
        if created is None:
            raise ValueError(f"the {approval.purpose} of {approval.source_key} was already sent")
        if not orders:
            return
        first = self._next(execution_orders, "number")
        self._connection.execute(
            insert(execution_orders),
            [
                order.to_json()
                | {
                    "order_key": order.order_key,
                    "approval_key": approval.approval_key,
                    "number": number,
                    "decided_at": order.decided_at,
                }
                for number, order in enumerate(orders, start=first)
            ],
        )
        self._connection.execute(
            insert(execution_order_events),
            [
                {
                    "order_key": order.order_key,
                    "position": 0,
                    "event": "submitted",
                    "session": approval.session,
                    "filled": 0,
                }
                for order in orders
            ],
        )

    def load_approval(self, approval_key: str) -> Approval:
        """Raises ``KeyError`` if there is none."""

        approvals = execution_approvals
        row = self._connection.execute(
            select(approvals).where(approvals.c.approval_key == approval_key)
        ).one_or_none()
        if row is None:
            raise KeyError(f"there is no approval {approval_key}")
        return _approval(row)

    def is_submitted(self, purpose: str, source_key: str) -> bool:
        approvals = execution_approvals
        key = self._connection.scalar(
            select(approvals.c.approval_key).where(
                approvals.c.purpose == purpose, approvals.c.source_key == source_key
            )
        )
        return key is not None

    def save_fills(self, fills: Sequence[Fill]) -> None:
        """Store fills, and the event ``filled`` for each order that is now complete.

        Raises ``ValueError`` for more shares than an order still has open.
        """

        if not fills:
            return
        keys = {fill.order_key for fill in fills}
        states = {
            state.order.order_key: state
            for state in self._load_orders(execution_orders.c.order_key.in_(keys))
        }
        ends = []
        for fill in sorted(fills, key=lambda item: (item.session, item.interval)):
            state = states.get(fill.order_key)
            if state is None:
                raise ValueError(f"there is no order {fill.order_key} to fill")
            if (fill.instrument_id, fill.side) != (state.order.instrument_id, state.order.side):
                raise ValueError("a fill must have the instrument and the side of its order")
            state = states[fill.order_key] = state.after_fill(fill.quantity)
            if state.status == "filled":
                ends.append(_end(fill.order_key, "filled", fill.session, state.filled))
        self._connection.execute(
            insert(execution_fills),
            [
                {
                    "order_key": fill.order_key,
                    "session": fill.session,
                    "interval": fill.interval,
                    "quantity": int(fill.quantity),
                    "price": fill.price,
                    "market_price": float(fill.market_price),
                }
                for fill in fills
            ],
        )
        if ends:
            self._connection.execute(insert(execution_order_events), ends)

    def save_cancellation(self, order_key: str, session: datetime, reason: str) -> None:
        """Raises ``ValueError`` if the order is not open."""

        state = self._load_order(order_key).after_cancellation()
        end = _end(order_key, "cancelled", session, state.filled)
        self._connection.execute(insert(execution_order_events).values(end | {"reason": reason}))

    def orders(self, *, open_only: bool = False) -> tuple[OrderState, ...]:
        """Our orders as our own records have them, in the order in which they were sent."""

        if not open_only:
            return self._load_orders(true())
        events = execution_order_events
        ended = select(events.c.order_key).where(events.c.position > 0)
        return self._load_orders(execution_orders.c.order_key.not_in(ended))

    def known(self, order_keys: Collection[str]) -> frozenset[str]:
        """Those of ``order_keys`` that we have an order for, whether it is open or not."""

        if not order_keys:
            return frozenset()
        keys = execution_orders.c.order_key
        return frozenset(self._connection.scalars(select(keys).where(keys.in_(order_keys))))

    def fills(self, order_key: str) -> tuple[Fill, ...]:
        """In the order in which they traded. Raises ``KeyError`` if there is no such order."""

        order, fills = self._load_order(order_key).order, execution_fills
        rows = self._connection.execute(
            select(fills)
            .where(fills.c.order_key == order_key)
            .order_by(fills.c.session, fills.c.interval)
        ).all()
        return tuple(_fill(order, row) for row in rows)

    def save_cash(self, session: datetime, kind: CashKind, amount: Decimal) -> None:
        """Store all cash of one kind that arrived in a session, as one amount."""

        _require_steps("amount", amount)
        self._connection.execute(
            insert(account_cash_movements).values(session=session, kind=kind, amount=amount)
        )

    def save_split(self, session: datetime, split: Split) -> None:
        """Convert our own position. Call it before the fills of ``session`` are stored.

        The shares before are added up here, so an earlier fill counts in old shares and a later one
        in new ones. Raises ``ValueError`` if we hold nothing that could be converted.
        """

        before = self.books().positions.get(split.instrument_id, 0)
        if before < 1:
            raise ValueError(f"instrument {split.instrument_id} is not held, so it cannot be split")
        shares, cash = split.convert(before)
        self._connection.execute(
            insert(account_splits).values(
                session=session,
                instrument_id=split.instrument_id,
                ratio=split.ratio,
                shares_before=before,
                shares_after=shares,
                cash=cash,
            )
        )

    def split_since(self, session: datetime) -> tuple[int, ...]:
        """The instruments whose shares were converted after the close ``session``."""

        splits = account_splits.c
        return tuple(
            self._connection.scalars(
                select(splits.instrument_id)
                .distinct()
                .where(splits.session > session)
                .order_by(splits.instrument_id)
            )
        )

    def books(self) -> Books:
        """Our cash and positions, added up from the stored cash movements, fills and splits.

        A split counts as the shares and the cash that it added at its time, so the order in which
        it is added to the fills does not matter.
        """

        cash = self._connection.scalar(select(func.sum(account_cash_movements.c.amount)))
        fills, orders = execution_fills.c, execution_orders.c
        signed = case((orders.side == "buy", fills.quantity), else_=-fills.quantity)
        # PostgreSQL adds NUMERIC without rounding.
        rows = self._connection.execute(
            select(
                orders.instrument_id,
                func.sum(signed).label("quantity"),
                func.sum(signed * fills.price).label("paid"),
            )
            .select_from(execution_fills.join(execution_orders))
            .group_by(orders.instrument_id)
            .order_by(orders.instrument_id)
        ).all()
        splits = account_splits.c
        converted = self._connection.execute(
            select(
                splits.instrument_id,
                func.sum(splits.shares_after - splits.shares_before).label("added"),
                func.sum(splits.cash).label("cash"),
            ).group_by(splits.instrument_id)
        ).all()
        positions = {row.instrument_id: int(row.quantity) for row in rows}
        for row in converted:
            positions[row.instrument_id] = positions.get(row.instrument_id, 0) + int(row.added)
        return Books(
            cash=(cash or Decimal(0))
            - sum((row.paid for row in rows), Decimal(0))
            + sum((row.cash for row in converted), Decimal(0)),
            positions={item: count for item, count in positions.items() if count},
        )

    def save_account(self, value: AccountValue) -> None:
        """Store the account after a close, which must be later than the last stored one."""

        last = self._connection.scalar(select(func.max(account_values.c.session)))
        if last is not None and value.session <= last:
            raise ValueError(
                f"the account is already stored up to {_day(last)}, so the close of "
                f"{_day(value.session)} cannot be added"
            )
        _require_steps("cash", value.books.cash)
        for price in value.prices.values():
            _require_steps("price", price)
        self._connection.execute(
            insert(account_values).values(
                session=value.session, cash=value.books.cash, value=value.value
            )
        )
        if value.books.positions:
            self._connection.execute(
                insert(account_positions),
                [
                    {
                        "session": value.session,
                        "instrument_id": item,
                        "quantity": int(quantity),
                        "price": value.prices[item],
                    }
                    for item, quantity in value.books.positions.items()
                ],
            )

    def last_account(self) -> AccountValue | None:
        """The account at its last stored close, None before it was opened."""

        latest = select(func.max(account_values.c.session)).scalar_subquery()
        accounts = _load_accounts(self._connection, account_values.c.session == latest)
        return accounts[-1] if accounts else None

    def save_broker(self, session: datetime, state: Mapping[str, Any]) -> None:
        """Store the simulated broker's whole record after an instruction or a session."""

        position = self._next(simulated_broker_states, "position")
        self._connection.execute(
            insert(simulated_broker_states).values(
                position=position,
                session=session,
                state=dict(state),
                state_key=_broker_key(position, session, state),
            )
        )

    def load_broker(self) -> dict[str, Any] | None:
        """The latest record of the simulated broker, None before the account was opened."""

        states = simulated_broker_states
        row = self._connection.execute(
            select(states).order_by(states.c.position.desc()).limit(1)
        ).first()
        return None if row is None else _broker_state(row)

    def save_liquidation(self, liquidation: Liquidation) -> None:
        """Raises ``ValueError`` while another one has no result."""

        if self.open_liquidation() is not None:
            raise ValueError("another liquidation has not ended yet")
        who, positions = liquidation.authorization, liquidation.positions
        self._connection.execute(
            insert(liquidations).values(
                liquidation_key=liquidation.liquidation_key,
                session=liquidation.session,
                person=who.person,
                reason=who.reason,
                policy=liquidation.policy.model_dump(mode="json"),
                positions={str(item): int(quantity) for item, quantity in positions.items()},
                gross=float(liquidation.gross),
                exposure_before=_exposure_json(liquidation.before),
            )
        )

    def open_liquidation(self) -> Liquidation | None:
        """The liquidation that has no result yet."""

        ended = select(liquidation_results.c.liquidation_key)
        row = self._connection.execute(
            select(liquidations).where(liquidations.c.liquidation_key.not_in(ended))
        ).one_or_none()
        return None if row is None else _liquidation(row)

    def save_liquidation_result(self, result: LiquidationResult) -> None:
        """Raises ``ValueError`` unless it belongs to the open liquidation."""

        started = self.open_liquidation()
        if started is None or started.liquidation_key != result.liquidation_key:
            raise ValueError(f"there is no open liquidation {result.liquidation_key}")
        self._connection.execute(
            insert(liquidation_results).values(
                liquidation_key=result.liquidation_key,
                session=result.session,
                outcome=result.outcome,
                reason=result.reason,
                gross=float(result.gross),
                exposure_after=_exposure_json(result.after),
            )
        )

    def _next(self, table: Table, column: str) -> int:
        """The number after the largest one stored in ``column``, from 0."""

        largest = self._connection.scalar(select(func.max(table.c[column])))
        return 0 if largest is None else int(largest) + 1

    def _load_order(self, order_key: str) -> OrderState:
        states = self._load_orders(execution_orders.c.order_key == order_key)
        if not states:
            raise KeyError(f"there is no order {order_key}")
        return states[0]

    def _load_orders(self, chosen: ColumnElement[bool]) -> tuple[OrderState, ...]:
        orders, events, fills = execution_orders, execution_order_events, execution_fills
        keys = select(orders.c.order_key).where(chosen)
        log: dict[str, list[Row[Any]]] = defaultdict(list)
        for event in self._connection.execute(
            select(events).where(events.c.order_key.in_(keys)).order_by(events.c.position)
        ):
            log[event.order_key].append(event)
        filled = {
            row.order_key: int(row.quantity)
            for row in self._connection.execute(
                select(fills.c.order_key, func.sum(fills.c.quantity).label("quantity"))
                .where(fills.c.order_key.in_(keys))
                .group_by(fills.c.order_key)
            )
        }
        rows = self._connection.execute(select(orders).where(chosen).order_by(orders.c.number))
        return tuple(
            _order_state(row, log[row.order_key], filled.get(row.order_key, 0)) for row in rows
        )


def read_account(engine: Engine, as_of: datetime) -> AccountHistory | None:
    """The account at every close up to ``as_of``, None if it was not open by then."""

    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    closes, held = account_values.c, account_positions.c
    # This runs after every session, so the database adds up the positions of the earlier closes.
    worth = func.coalesce(func.sum(held.quantity * held.price), 0).label("worth")
    with engine.connect() as connection:
        rows = connection.execute(
            select(closes.session, closes.cash, closes.value, worth)
            .select_from(account_values.outerjoin(account_positions))
            .where(closes.session <= as_of)
            .group_by(closes.session)
            .order_by(closes.session)
        ).all()
        if not rows:
            return None
        # A stored close never changes, so this is still the last one of those above.
        last = _load_accounts(connection, closes.session == rows[-1].session)[0]
    return _history(rows, last)


def read_held_weights(
    engine: Engine, cutoff: datetime, instrument_ids: tuple[int, ...]
) -> FloatArray | None:
    """What the account holds at ``cutoff``, None if nothing or if it was never opened."""

    account = read_account(engine, cutoff)
    if account is None:
        return None
    if account.sessions[-1] != cutoff:
        raise ValueError(
            f"the account was last settled for {utc_text(account.sessions[-1])}, so its holdings "
            f"at {utc_text(cutoff)} are unknown; run `python -m execution_engine settle` first"
        )
    return account.weights(instrument_ids)


def _history(rows: Sequence[Row[Any]], last: AccountValue) -> AccountHistory:
    """``rows`` are all closes, each with the worth of its positions, and ``last`` the last one."""

    for row in rows:
        _require_sum(row.session, row.cash + row.worth, row.value)
    return AccountHistory(
        sessions=tuple(row.session for row in rows),
        values=np.array([float(row.value) for row in rows], dtype=np.float64),
        positions={
            item: float(quantity * last.prices[item])
            for item, quantity in last.books.positions.items()
        },
        cash=float(last.books.cash),
    )


def _load_accounts(connection: Connection, chosen: ColumnElement[bool]) -> list[AccountValue]:
    """The account at the ``chosen`` closes, oldest first."""

    held = account_positions.c
    # One statement, because without a lock a close could be added between two.
    rows = connection.execute(
        select(account_values, held.instrument_id, held.quantity, held.price)
        .select_from(account_values.outerjoin(account_positions))
        .where(chosen)
        .order_by(account_values.c.session, held.instrument_id)
    )
    closes: dict[datetime, list[Row[Any]]] = defaultdict(list)
    for row in rows:
        closes[row.session].append(row)
    return [_account(close) for close in closes.values()]


def _account(rows: Sequence[Row[Any]]) -> AccountValue:
    """One close: a row for each position, or a single row without one if nothing was held."""

    close, held = rows[0], [row for row in rows if row.instrument_id is not None]
    try:
        account = AccountValue(
            session=close.session,
            books=Books(close.cash, {row.instrument_id: row.quantity for row in held}),
            prices={row.instrument_id: row.price for row in held},
        )
    except ValueError as error:
        raise ValueError(f"stored account of {_day(close.session)} is invalid: {error}") from error
    _require_sum(close.session, account.value, close.value)
    return account


def _require_sum(session: datetime, total: Decimal, stored: Decimal) -> None:
    if total != stored:
        raise ValueError(
            f"stored account of {_day(session)} adds up to {total} instead of {stored}"
        )


def _approval(row: Row[Any]) -> Approval:
    key = row.approval_key
    try:
        approval = Approval(
            purpose=row.purpose,
            source_key=row.source_key,
            session=row.session,
            state_position=row.state_position,
            findings=tuple(row.findings),
            authorization=None if row.person is None else Authorization(row.person, row.reason),
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"stored approval {key} is invalid: {error}") from error
    if approval.approval_key != key:
        raise ValueError(f"stored approval {key} does not match its identity")
    return approval


def _order_state(row: Row[Any], events: Sequence[Row[Any]], filled: int) -> OrderState:
    """A stored order, with its events in order and the sum of its fills, which must agree."""

    key, names = row.order_key, tuple(event.event for event in events)
    try:
        order = Order(
            instrument_id=row.instrument_id,
            side=row.side,
            quantity=row.quantity,
            purpose=row.purpose,
            algorithm=row.algorithm,
            decided_at=row.decided_at,
            decision_price=row.decision_price,
            source_key=row.source_key,
        )
        # OrderState refuses an order that is filled completely without the event or against it.
        state = OrderState(order, filled, events[1].event if len(events) == 2 else "open")
    except ValueError as error:
        raise ValueError(f"stored order {key} is invalid: {error}") from error
    if order.order_key != key:
        raise ValueError(f"stored order {key} does not match its identity")
    if names not in (("submitted",), ("submitted", state.status)):
        raise ValueError(f"stored order {key} has events that cannot follow each other: {names}")
    if len(events) == 2 and events[1].filled != filled:
        raise ValueError(f"the stored fills of order {key} do not match its last event")
    return state


def _fill(order: Order, row: Row[Any]) -> Fill:
    try:
        return Fill(
            order_key=row.order_key,
            instrument_id=order.instrument_id,
            side=order.side,
            session=row.session,
            interval=row.interval,
            quantity=row.quantity,
            price=row.price,
            market_price=row.market_price,
        )
    except ValueError as error:
        raise ValueError(f"stored fill of order {row.order_key} is invalid: {error}") from error


def _end(order_key: str, event: str, session: datetime, filled: int) -> dict[str, Any]:
    return {
        "order_key": order_key,
        "position": 1,
        "event": event,
        "session": session,
        "filled": int(filled),
    }


def _broker_key(position: int, session: datetime, state: Mapping[str, Any]) -> str:
    return content_key({"position": position, "session": utc_text(session), "state": dict(state)})


def _broker_state(row: Row[Any]) -> dict[str, Any]:
    if _broker_key(row.position, row.session, row.state) != row.state_key:
        raise ValueError("the stored record of the simulated broker does not match its identity")
    return dict(row.state)


def _liquidation(row: Row[Any]) -> Liquidation:
    key, before = row.liquidation_key, row.exposure_before
    try:
        liquidation = Liquidation(
            session=row.session,
            authorization=Authorization(row.person, row.reason),
            policy=LiquidationSettings(**row.policy),
            positions={int(item): quantity for item, quantity in row.positions.items()},
            gross=row.gross,
            before=None if before is None else Exposure(**before),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"stored liquidation {key} is invalid: {error}") from error
    if liquidation.liquidation_key != key:
        raise ValueError(f"stored liquidation {key} does not match its identity")
    return liquidation


def _exposure_json(exposure: Exposure | None) -> dict[str, float] | None:
    if exposure is None:
        return None
    return {name: float(getattr(exposure, name)) for name in ("gross", "var", "cvar")}


def _require_steps(name: str, amount: Decimal) -> None:
    """The database would round an amount with more decimals without saying so."""

    if not amount.is_finite() or amount != amount.quantize(PRICE_STEP):
        raise ValueError(f"{name} must be in steps of {PRICE_STEP}, not {amount}")


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
