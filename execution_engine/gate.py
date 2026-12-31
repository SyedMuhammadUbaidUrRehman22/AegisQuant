"""The only way to the broker. Every order, cancellation and fill passes through ``Gate``.

Each method locks the trading state first and keeps the lock until the broker has answered and
everything is stored. The simulated broker's record is part of the same transaction, so either all
of it happened or nothing did. A state that cannot be read raises, and nothing is sent.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from sqlalchemy import Engine

from config.settings import ExecutionEngineSettings
from execution_engine.broker import BrokerError, SimulatedBroker
from execution_engine.contracts import (
    AccountValue,
    Approval,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    Purpose,
    Split,
    to_money,
)
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.persistence import ExecutionRepository
from execution_engine.reconciliation import Difference, reconcile
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.persistence import PortfolioRepository
from risk_engine.account import Exposure
from risk_engine.exposure import check_reduction
from risk_engine.persistence import LockedState, TradingStateRepository
from risk_engine.service import NotAcceptedError, require_accepted
from risk_engine.trading_state import Authorization, State, StateEvent, TradingStateUnreadable

# Dollars held by instrument -> what is at risk.
MeasureExposure = Callable[[Mapping[int, float]], Exposure]

# What may trade in each state. A liquidation order must also belong to the one that is running.
_ALLOWED: dict[State, frozenset[Purpose]] = {
    "active": frozenset({"rebalance", "risk_reduction"}),
    "halted": frozenset({"risk_reduction"}),
    "liquidating": frozenset({"liquidation"}),
}
# Largest relative change of a position's value by a split, apart from the rounding of shares.
MAX_SPLIT_ERROR = Decimal("0.002")
logger = logging.getLogger(__name__)


class OrderRefused(Exception):
    """The gate sent nothing. The message says which rule forbids it."""


class _BooksUnusable(Exception):
    """The books differ, and with what the broker reports the account cannot even be valued."""

    def __init__(self, differences: tuple[Difference, ...]) -> None:
        super().__init__(_listed(differences))
        self.differences = differences


@dataclass(frozen=True)
class SessionResult:
    """What one session did to the account. ``differences`` are from comparing the books before and
    after trading; if there are any, trading is halted."""

    state: StateEvent
    fills: tuple[Fill, ...]
    cancelled: tuple[OrderState, ...]
    value: AccountValue
    differences: tuple[Difference, ...]


class Gate:
    def __init__(self, engine: Engine, settings: ExecutionEngineSettings) -> None:
        self._engine = engine
        self._settings = settings

    def open_account(self, session: datetime) -> AccountValue:
        """Deposit the starting cash at the close ``session``. An open account stays as it is.

        Refused while a trip is open, because a new account must not be a way around it.
        """

        with _locked(self._engine, "open_account") as locked:
            records = ExecutionRepository(locked.connection)
            last = records.last_account()
            if locked.state is not None:
                return _require_account(last)
            if last is not None or records.load_broker() is not None:
                raise OrderRefused("the account has records, but the log of its state is empty")
            _require_no_trip(locked)
            cash = to_money(self._settings.starting_cash)
            broker = SimulatedBroker(self._settings, Books(cash, {}))
            value = AccountValue(session, broker.books, {})
            locked.append("opened", session, f"the account was opened with ${cash:,.2f}")
            records.save_cash(session, "deposit", cash)
            records.save_broker(session, broker.to_json())
            records.save_account(value)
        logger.info("execution.opened session=%s cash=%s", _day(session), cash)
        return value

    def compare_books(self) -> tuple[Difference, ...]:
        """Every difference between our books and the broker's now; empty if they match or if the
        account was never opened. Changes nothing."""

        with _locked(self._engine, "compare_books") as locked:
            return () if locked.state is None else self._load(locked).compare()

    def submit_rebalance(self, portfolio_key: str, orders: Sequence[Order]) -> Approval:
        """Send the orders of an accepted portfolio.

        Refused unless trading is active, no trip is open, the risk engine accepted the portfolio,
        it was decided at the account's last close and after the last recovery, it was not sent
        before, no authorized sale is open, and no purchase goes beyond its weights. Open orders of
        an earlier rebalance are cancelled first.
        """

        with self._desk("submit_rebalance") as desk:
            if desk.state.state != "active":
                raise OrderRefused(f"trading is {desk.state.state}: {desk.state.reason}")
            _require_no_trip(desk.locked)
            try:
                require_accepted(self._engine, portfolio_key)
            except NotAcceptedError as error:
                raise OrderRefused(str(error)) from error
            portfolio = PortfolioRepository(self._engine).load(portfolio_key)
            _require_current(portfolio.as_of, desk)
            _require_orders(orders, "rebalance", portfolio_key, desk.last.session)
            desk.require_new("rebalance", portfolio_key)
            desk.require_same_books()
            older = [item for item in desk.open_orders if item.order.purpose == "rebalance"]
            desk.cancel(older, desk.last.session, "replaced by a newer rebalance")
            if desk.open_orders:
                raise OrderRefused(
                    "an authorized sale is still open, and it was only checked against what is "
                    "held without this rebalance; wait until it is filled"
                )
            desk.require_held(orders)
            _require_within_weights(orders, portfolio, desk.last)
            findings = (
                "trading is active and no trip of the kill switch is open",
                "the risk engine accepted the portfolio",
                "the portfolio was decided at the last close of the account",
                "our books match the broker's",
                "no sale is larger than what is held, and no purchase goes beyond the weights",
            )
            return desk.send("rebalance", portfolio_key, orders, findings, None)

    def submit_reduction(
        self,
        orders: Sequence[Order],
        authorization: Authorization,
        measure: MeasureExposure,
    ) -> Approval:
        """Send sales that a person authorized, also while trading is halted.

        Refused if a sale could oversell a position or raise VaR or CVaR in dollars, however much of
        it and of the open orders is filled.
        """

        with self._desk("submit_reduction") as desk:
            if desk.state.state == "liquidating":
                raise OrderRefused("an emergency liquidation is selling, so nothing else may")
            if not orders:
                raise OrderRefused("there is no order to send")
            source_key, session = orders[0].source_key, desk.last.session
            _require_orders(orders, "risk_reduction", source_key, session)
            desk.require_new("risk_reduction", source_key)
            desk.enforce(session)
            if any(item.order.purpose != "risk_reduction" for item in desk.open_orders):
                raise OrderRefused(
                    "orders of a rebalance are still open, so nobody knows what will be held; "
                    "halt trading to cancel them, or wait until they are filled"
                )
            desk.require_same_books()
            findings = _check_sales(orders, desk, measure)
            return desk.send("risk_reduction", source_key, orders, findings, authorization)

    def halt(self, session: datetime, authorization: Authorization) -> tuple[OrderState, ...]:
        """Stop trading by hand and cancel what may no longer trade; returns those orders.

        A running liquidation ends as failed. If trading is already halted, the log gets no entry.
        """

        # Stored on its own first, so that a damaged record of the account cannot prevent a halt.
        with _locked(self._engine, "halt") as locked:
            last, halted = locked.state, None
            if last is not None and last.state == "active":
                halted = locked.append(
                    "manual_halt", session, authorization.reason, person=authorization.person
                )
        if halted is not None:
            logger.error("%s", _state_text(halted))
        with self._desk("halt") as desk:
            if desk.state.state != "halted":
                desk.halt("manual_halt", session, authorization.reason, authorization.person)
            return desk.enforce(session)

    def enforce(self, session: datetime) -> tuple[OrderState, ...]:
        """Cancel every open order that the trading state does not allow, and return them.

        Halted: all but authorized risk reductions. Liquidating: all but the liquidation's own.
        """

        with self._desk("enforce") as desk:
            return desk.enforce(session)

    def settle(
        self,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        session: datetime,
        splits: Sequence[Split] = (),
    ) -> SessionResult:
        """One completed session: enforce the state, pay dividends, trade, value and compare.

        ``session`` must be later than the account's last one. ``splits`` are converted first,
        because ``bars`` are in new shares; that cancels the open orders in them. If the books
        differ, trading halts, and if they differ before trading, no order fills. If what the broker
        reports cannot even be valued, only the halt is stored, and it raises ``OrderRefused``.
        """

        if any(item != bar.instrument_id or bar.session != session for item, bar in bars.items()):
            raise ValueError(f"every bar must be of its instrument and of {_day(session)}")
        try:
            return self._settle(bars, liquidity, session, splits)
        except _BooksUnusable as error:
            # The session was rolled back, and the halt with it, so the halt is stored on its own.
            with self._desk("settle") as desk:
                desk.halt_for(error.differences, session)
            raise _refused("settle", f"the books differ, so trading is halted: {error}") from error

    def _settle(
        self,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        session: datetime,
        splits: Sequence[Split],
    ) -> SessionResult:
        with self._desk("settle") as desk:
            if session <= desk.last.session:
                raise ValueError(f"the account is already settled up to {_day(desk.last.session)}")
            cancelled = desk.enforce(session)
            before = desk.compare()
            if before:
                cancelled += desk.halt_for(before, session)
            cancelled += desk.convert_splits(splits, session)
            try:
                desk.receive_dividends(bars, session)
            except ValueError as error:
                if before:
                    raise _BooksUnusable(before) from error
                raise
            fills = () if before else desk.trade(bars, liquidity)
            differences = before or desk.compare()
            value = desk.value_account(bars, session, differences)
            if differences and not before:
                cancelled += desk.halt_for(differences, session)
            desk.records.save_broker(session, desk.broker.to_json())
            return SessionResult(desk.state, fills, cancelled, value, differences)

    def begin_liquidation(self, liquidation: Liquidation, orders: Sequence[Order]) -> Approval:
        """Halt if necessary, cancel all orders, compare the books, and send the sales.

        If the books differ, nothing is sold, trading stays halted, and it raises ``OrderRefused``.
        """

        key, session = liquidation.liquidation_key, liquidation.session
        who = liquidation.authorization
        with self._desk("begin_liquidation") as desk:
            if desk.state.state == "liquidating":
                raise OrderRefused("an emergency liquidation is already running")
            _require_orders(orders, "liquidation", key, desk.last.session)
            desk.require_new("liquidation", key)
            if desk.state.state == "active":
                desk.halt("manual_halt", session, who.reason, who.person)
            desk.cancel(desk.open_orders, session, "an emergency liquidation starts")
            differences = desk.compare()
            if not differences:
                if dict(liquidation.positions) != dict(desk.broker.books.positions):
                    raise OrderRefused("the liquidation was planned for other positions")
                if {item.instrument_id: item.quantity for item in orders} != (
                    liquidation.shares_to_sell()
                ):
                    raise OrderRefused("the sales are not the ones that its policy asks for")
                desk.locked.append("liquidation_started", session, who.reason, person=who.person)
                desk.note_state()
                desk.records.save_liquidation(liquidation)
                findings = (
                    "a person authorized the liquidation",
                    "every other open order was cancelled",
                    "our books match the broker's",
                    "the sales are the ones that its policy asks for",
                )
                return desk.send("liquidation", key, orders, findings, who)
            desk.halt_for(differences, session)
        # Raised only now that the halt is stored, because an exception above would undo it.
        raise _refused(
            "begin_liquidation",
            f"the books differ, so nothing is sold and trading is halted: {_listed(differences)}",
        )

    def end_liquidation(self, result: LiquidationResult) -> StateEvent:
        """Store how it ended, cancel what is left of it, and go back to ``halted``."""

        with self._desk("end_liquidation") as desk:
            running = desk.records.open_liquidation()
            if (
                desk.state.state != "liquidating"
                or running is None
                or running.liquidation_key != result.liquidation_key
            ):
                raise OrderRefused("this liquidation is not running")
            desk.records.save_liquidation_result(result)
            desk.locked.append(
                "liquidation_completed" if result.outcome == "completed" else "liquidation_failed",
                result.session,
                result.reason,
            )
            desk.note_state()
            desk.enforce(result.session)
            return desk.state

    @contextmanager
    def _desk(self, action: str) -> Iterator[_Desk]:
        """The account and the broker while the state is locked. Refused before it was opened."""

        with _locked(self._engine, action) as locked:
            if locked.state is None:
                raise OrderRefused("the account was never opened, so nothing may trade")
            desk = self._load(locked)
            yield desk
        # Logged after the commit, so the log never tells of something that was rolled back.
        for level, message in desk.messages:
            logger.log(level, "%s", message)

    def _load(self, locked: LockedState) -> _Desk:
        records = ExecutionRepository(locked.connection)
        last, stored = _require_account(records.last_account()), records.load_broker()
        if stored is None:
            raise OrderRefused("the broker has no record of the account")
        try:
            broker = SimulatedBroker.from_json(self._settings, stored)
        except (KeyError, TypeError, ValueError) as error:
            raise OrderRefused(f"the broker's record cannot be used: {error}") from error
        return _Desk(locked, records, broker, last)


@dataclass
class _Desk:
    """What a method of the gate works with while it holds the lock. It must never be returned.

    After an exception the broker may have done only a part, so nothing of it is stored then.
    """

    locked: LockedState
    records: ExecutionRepository
    broker: SimulatedBroker
    last: AccountValue
    messages: list[tuple[int, str]] = field(default_factory=list)

    @property
    def state(self) -> StateEvent:
        if self.locked.state is None:
            raise TradingStateUnreadable("the trading state has no entry")
        return self.locked.state

    @property
    def open_orders(self) -> tuple[OrderState, ...]:
        return tuple(item for item in self.broker.orders if item.status == "open")

    def require_new(self, purpose: Purpose, source_key: str) -> None:
        if self.records.is_submitted(purpose, source_key):
            raise OrderRefused(f"the orders of this {purpose} were already sent: {source_key}")

    def compare(self) -> tuple[Difference, ...]:
        return reconcile(
            self.records.books(), self.broker.books, self.records.orders(), self.broker.orders
        )

    def require_same_books(self) -> None:
        differences = self.compare()
        if differences:
            raise OrderRefused(f"our books differ from the broker's: {_listed(differences)}")

    def require_held(self, orders: Sequence[Order]) -> None:
        """No sale may be larger than what is held and not offered by another open order."""

        held, offered = self.broker.books.positions, _open_sales(self.open_orders)
        for order in orders:
            free = held.get(order.instrument_id, 0) - offered.get(order.instrument_id, 0)
            if order.side == "sell" and order.quantity > free:
                raise OrderRefused(
                    f"cannot sell {order.quantity} shares of instrument {order.instrument_id}: "
                    f"only {free} are held and not offered by another order"
                )

    def send(
        self,
        purpose: Purpose,
        source_key: str,
        orders: Sequence[Order],
        findings: tuple[str, ...],
        authorization: Authorization | None,
    ) -> Approval:
        """Store the approval with its orders and hand them to the broker."""

        session, position = self.last.session, self.state.position
        approval = Approval(purpose, source_key, session, position, findings, authorization)
        self.records.save_approval(approval, orders)
        for order in orders:
            try:
                self.broker.submit(order)
            except BrokerError as error:
                raise OrderRefused(f"the broker refused an order: {error}") from error
            self.note(logging.INFO, f"execution.submitted {_described(order)}")
        self.records.save_broker(session, self.broker.to_json())
        return approval

    def cancel(
        self, orders: Iterable[OrderState], session: datetime, reason: str
    ) -> tuple[OrderState, ...]:
        """Cancel ``orders`` at the broker and in our records.

        An order that only the broker knows is cancelled there and stays a difference of the books.
        """

        ours = {item.order.order_key for item in self.records.orders(open_only=True)}
        cancelled = []
        for item in orders:
            key = item.order.order_key
            cancelled.append(self.broker.cancel(key))
            if key in ours:
                self.records.save_cancellation(key, session, reason)
            text = f"{_described(item.order)} filled={item.filled} reason={reason}"
            self.note(logging.WARNING, f"execution.cancelled {text}")
        if cancelled:
            self.records.save_broker(session, self.broker.to_json())
        return tuple(cancelled)

    def enforce(self, session: datetime) -> tuple[OrderState, ...]:
        """Cancel what the state forbids. An open trip halts trading if nothing else did.

        A recovery does not revive a rebalance that was still open when trading halted, even if
        nobody cancelled it in between.
        """

        trips = self.locked.open_trips()
        if trips and self.state.state == "active":
            reason = f"the kill switch tripped on {_day(trips[-1].session)}"
            self.locked.append("kill_switch", session, reason, trip_key=trips[-1].trip_key)
            self.note_state()
        known = self.records.known([item.order.order_key for item in self.open_orders])
        running = self.records.open_liquidation()
        own = None if running is None else running.liquidation_key

        recovered = self.state.session if self.state.cause == "recovery" else None

        def allowed(order: Order) -> bool:
            if order.purpose == "rebalance" and recovered and order.decided_at <= recovered:
                return False
            return (
                order.order_key in known
                and order.purpose in _ALLOWED[self.state.state]
                and (order.purpose != "liquidation" or order.source_key == own)
            )

        forbidden = [item for item in self.open_orders if not allowed(item.order)]
        reason = f"trading is {self.state.state} since {_day(self.state.session)}"
        return self.cancel(forbidden, session, reason)

    def halt(
        self,
        cause: Literal["manual_halt", "reconciliation"],
        session: datetime,
        reason: str,
        person: str | None = None,
    ) -> None:
        """Halt trading. A running liquidation ends as failed, because it cannot go on."""

        running = self.records.open_liquidation()
        if running is not None:
            gross = float(self.last.value - self.last.books.cash)
            self.records.save_liquidation_result(
                LiquidationResult(running.liquidation_key, session, "failed", reason, gross, None)
            )
        self.locked.append(cause, session, reason, person=person)
        self.note_state()

    def halt_for(
        self, differences: tuple[Difference, ...], session: datetime
    ) -> tuple[OrderState, ...]:
        """Halt because the books differ, once, and cancel what may no longer trade."""

        if self.state.cause != "reconciliation":
            self.halt("reconciliation", session, f"the books differ: {_listed(differences)}")
        return self.enforce(session)

    def convert_splits(self, splits: Sequence[Split], session: datetime) -> tuple[OrderState, ...]:
        """Count positions in new shares, in our books and at the broker, each from its own record.

        The quantity of an order cannot change, so open orders in these instruments are cancelled
        first; those are returned. Differing books are converted too, because they are valued at
        new prices.
        """

        items = {split.instrument_id for split in splits}
        waiting = [item for item in self.open_orders if item.order.instrument_id in items]
        cancelled = self.cancel(waiting, session, "a split changed what one share is")
        held = self.records.books().positions
        for split in splits:
            item, last = split.instrument_id, self.last.prices.get(split.instrument_id)
            if last is not None and abs(split.ratio * split.price / last - 1) > MAX_SPLIT_ERROR:
                raise ValueError(f"the split of instrument {item} would change its value")
            if held.get(item, 0) > 0:
                self.records.save_split(session, split)
            self.broker.convert_split(split)
            self.note(
                logging.WARNING,
                f"execution.split session={_day(session)} instrument={item} ratio={split.ratio} "
                f"before={held.get(item, 0)} now={self.broker.books.positions.get(item, 0)}",
            )
        return cancelled

    def receive_dividends(self, bars: Mapping[int, MarketBar], session: datetime) -> None:
        missing = sorted(self.broker.books.positions.keys() - bars.keys())
        if missing:
            raise ValueError(f"there is no bar of {_day(session)} for the instruments {missing}")
        paid = sum((item.amount for item in self.broker.pay_dividends(bars)), Decimal(0))
        if paid:
            self.records.save_cash(session, "dividend", paid)
            self.note(logging.INFO, f"execution.dividends session={_day(session)} cash={paid}")

    def trade(
        self, bars: Mapping[int, MarketBar], liquidity: Mapping[int, Liquidity]
    ) -> tuple[Fill, ...]:
        """Work the open orders through the session and store what was filled.

        A liquidation keeps the policy that it was started with, whatever the settings are now.
        """

        running = self.records.open_liquidation()
        limit = None if running is None else running.policy.max_participation
        fills = self.broker.trade(bars, liquidity, max_participation=limit)
        if fills:
            self.records.save_fills(fills)
            self._note_fills(fills)
        return fills

    def value_account(
        self,
        bars: Mapping[int, MarketBar],
        session: datetime,
        differences: tuple[Difference, ...],
    ) -> AccountValue:
        """Value what the broker holds at the closes of ``session``, and store it."""

        books = self.broker.books
        try:
            prices = {item: to_money(bars[item].close) for item in books.positions}
            self.last = AccountValue(session, books, prices)
        except (KeyError, ValueError) as error:
            if differences:
                raise _BooksUnusable(differences) from error
            raise
        self.records.save_account(self.last)
        return self.last

    def note(self, level: int, message: str) -> None:
        self.messages.append((level, message))

    def note_state(self) -> None:
        self.note(logging.ERROR, _state_text(self.state))

    def _note_fills(self, fills: tuple[Fill, ...]) -> None:
        """One line for each order that traded."""

        traded = {fill.order_key for fill in fills}
        for item in self.broker.orders:
            if item.order.order_key in traded:
                event = "filled" if item.status == "filled" else "partly_filled"
                text = f"{_described(item.order)} filled={item.filled}"
                self.note(logging.INFO, f"execution.{event} {text}")


@contextmanager
def _locked(engine: Engine, action: str) -> Iterator[LockedState]:
    """The locked trading state. A refusal is logged and rolls everything back."""

    try:
        with TradingStateRepository(engine).locked() as locked:
            yield locked
    except (OrderRefused, TradingStateUnreadable) as error:
        logger.warning("execution.refused action=%s reason=%s", action, error)
        raise


def _refused(action: str, reason: str) -> OrderRefused:
    """A refusal after something was stored, which ``_locked`` therefore cannot log."""

    logger.warning("execution.refused action=%s reason=%s", action, reason)
    return OrderRefused(reason)


def _require_account(value: AccountValue | None) -> AccountValue:
    if value is None:
        raise OrderRefused("the account has a trading state but no stored value")
    return value


def _require_no_trip(locked: LockedState) -> None:
    trips = locked.open_trips()
    if trips:
        days = ", ".join(_day(trip.session) for trip in trips)
        raise OrderRefused(f"the kill switch tripped on {days} and was not reset")


def _require_current(as_of: datetime, desk: _Desk) -> None:
    """A portfolio must know the account's last close, and must not be from before a recovery."""

    if as_of != desk.last.session:
        raise OrderRefused(
            f"the portfolio was decided at {_day(as_of)}, but the last close of the account is "
            f"{_day(desk.last.session)}"
        )
    if desk.state.cause == "recovery" and as_of <= desk.state.session:
        raise OrderRefused(
            f"the portfolio may be from before the recovery of {_day(desk.state.session)}; "
            "decide a new one at the next close"
        )


def _require_orders(
    orders: Sequence[Order], purpose: Purpose, source_key: str, session: datetime
) -> None:
    """Every order must be exactly what the caller says it is."""

    for order in orders:
        if order.purpose != purpose:
            raise OrderRefused(f"a {order.purpose} order cannot be sent as a {purpose}")
        if purpose != "rebalance" and order.side != "sell":
            raise OrderRefused(f"a {purpose} can only sell")
        if order.source_key != source_key:
            raise OrderRefused(f"an order belongs to another source: {order.source_key}")
        if order.decided_at != session:
            raise OrderRefused(
                f"an order was decided at {_day(order.decided_at)}, but the last close of the "
                f"account is {_day(session)}"
            )
    if len({order.instrument_id for order in orders}) != len(orders):
        raise OrderRefused("there can be only one order for each instrument")


def _require_within_weights(
    orders: Sequence[Order], portfolio: PortfolioRecord, account: AccountValue
) -> None:
    """No purchase may lead to more than the accepted weight, apart from one share of rounding.

    Otherwise the approval of one portfolio could be used to buy another.
    """

    target = portfolio.target
    weights = dict(zip(target.instrument_ids, target.weights.tolist(), strict=True))
    for order in orders:
        if order.side == "sell":
            continue
        item, weight = order.instrument_id, weights.get(order.instrument_id, 0.0)
        price = max(order.decision_price, float(account.prices.get(item, Decimal(0))))
        most = weight * float(account.value) / price
        wanted = account.books.positions.get(item, 0) + order.quantity
        if weight == 0 or wanted > math.floor(most) + 1:
            raise OrderRefused(
                f"buying {order.quantity} shares of instrument {item} would lead to {wanted}, but "
                f"the accepted weight of {weight:.2%} allows about {most:,.0f}"
            )


def _check_sales(orders: Sequence[Order], desk: _Desk, measure: MeasureExposure) -> tuple[str, ...]:
    """What was found about each sale. The ones before it count as open."""

    positions = desk.broker.books.positions
    prices = {item: float(price) for item, price in desk.last.prices.items()}
    offered, reasons = _open_sales(desk.open_orders), []
    for order in orders:
        findings = check_reduction(
            order.instrument_id,
            order.quantity,
            positions=positions,
            open_sales=offered,
            prices=prices,
            measure=measure,
        )
        failed = [finding.reason for finding in findings if not finding.passed]
        if failed:
            raise OrderRefused("; ".join(failed))
        reasons += [finding.reason for finding in findings]
        offered[order.instrument_id] = offered.get(order.instrument_id, 0) + order.quantity
    return tuple(reasons)


def _open_sales(orders: Iterable[OrderState]) -> dict[int, int]:
    """Shares by instrument that open sales can still sell."""

    offered: dict[int, int] = {}
    for item in orders:
        if item.order.side == "sell":
            instrument_id = item.order.instrument_id
            offered[instrument_id] = offered.get(instrument_id, 0) + item.remaining
    return offered


def _described(order: Order) -> str:
    return (
        f"order={order.order_key} purpose={order.purpose} side={order.side} "
        f"instrument={order.instrument_id} quantity={order.quantity}"
    )


def _state_text(state: StateEvent) -> str:
    text = f"session={_day(state.session)} cause={state.cause} person={state.person}"
    return f"execution.{state.state} {text} reason={state.reason}"


def _listed(differences: tuple[Difference, ...]) -> str:
    return "; ".join(map(str, differences))


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
