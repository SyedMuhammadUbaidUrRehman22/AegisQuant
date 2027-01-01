"""Follow the simulated account through one strategy, session by session, without a database.

The engine's own code sizes, plans, fills, compares and judges. Sessions are rows of the returns in
``MarketHistory``. The order within a session is that of the engine: dividends, fills, the value,
the kill switch, a running liquidation, and then the next portfolio if it is a decision date.
Orders decided at one close trade from the next session on.

A fixed rule stands in for the person who decides after a trip, see ``protocol.AfterTrip``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Protocol

import numpy as np

from config.settings import ExecutionEngineSettings
from execution_engine.broker import Dividend, SimulatedBroker
from execution_engine.contracts import (
    AccountValue,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    content_key,
    to_money,
)
from execution_engine.evaluation import protocol
from execution_engine.evaluation.history import MarketHistory
from execution_engine.liquidation import (
    Liquidation,
    LiquidationResult,
    judge_progress,
    liquidation_orders,
)
from execution_engine.reconciliation import reconcile
from execution_engine.sizing import rebalance_orders
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from risk_engine.account import Exposure
from risk_engine.contracts import LimitCheck, Outcome
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.trading_state import Authorization, Cause, StateEvent, next_event

PERSON = "evaluation rule"

# Weights to buy, given the session of the decision and the share of each instrument in the account
# at its close, None if nothing is held. The shares sum to less than one, the rest is cash.
Propose = Callable[[int, FloatArray | None], FloatArray]
# How the open orders are worked through one session; the last argument is ``max_participation``.
Trade = Callable[
    [SimulatedBroker, Mapping[int, MarketBar], Mapping[int, Liquidity], float | None],
    tuple[Fill, ...],
]


class Rules(Protocol):
    """What the risk engine says at the close of a session, see ``rules.py``."""

    def judge(
        self, session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
    ) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        """The decision on the weights ``target``."""

    def exposure(self, session: int, positions: Mapping[int, float]) -> Exposure | None:
        """The risk of ``positions`` in dollars, None if it cannot be measured."""

    def may_recover(
        self, session: int, held: FloatArray | None, trip: Trip, drawdown: float
    ) -> bool:
        """Whether every condition of a recovery is met. ``drawdown`` is that of ``session``."""


class BooksDiffer(Exception):
    """Our books do not match the broker's, so nothing that was measured can be trusted."""


@dataclass(frozen=True)
class Judgement:
    """The engine's answer to the portfolio of one date, with every check that did not pass."""

    day: date
    outcome: Outcome
    failed: tuple[LimitCheck, ...]


@dataclass(frozen=True)
class TradedOrder:
    """An order as it ended, what was known when it was decided, and all its fills."""

    state: OrderState
    known: Liquidity
    fills: tuple[Fill, ...]


@dataclass(frozen=True)
class Recovery:
    """``rebought`` is the key of the first portfolio that was bought afterwards, None if none."""

    day: date
    drawdown: float
    rebought: str | None = None


@dataclass(frozen=True, eq=False)
class AccountRun:
    """What happened to the account.

    ``values`` are dollars at each close, one per session of the history and 0 outside of the run,
    which begins at the close ``first``. ``sessions`` are those that the evaluation measures, as in
    Stage 6: from the one after the first trades to the end of the last holding period.
    ``targets`` are the weights that were bought, by session of the decision. ``halted`` are the
    sessions that began without permission to trade a portfolio. Each of ``liquidations`` has its
    result at the same place in ``results``, unless the run ended before.
    """

    first: int
    sessions: range
    values: FloatArray
    targets: Mapping[int, FloatArray]
    orders: tuple[TradedOrder, ...]
    dividends: tuple[tuple[int, Dividend], ...]
    judgements: tuple[Judgement, ...]
    trips: tuple[Trip, ...]
    liquidations: tuple[Liquidation, ...]
    results: tuple[LiquidationResult, ...]
    recoveries: tuple[Recovery, ...]
    halted: tuple[int, ...]


def trade_session(
    broker: SimulatedBroker,
    bars: Mapping[int, MarketBar],
    liquidity: Mapping[int, Liquidity],
    max_participation: float | None,
) -> tuple[Fill, ...]:
    """What the engine does: the volume of the session follows the broker's curve."""

    return broker.trade(bars, liquidity, max_participation=max_participation)


def trade_with_even_volume(curve: Sequence[float]) -> Trade:
    """As ``trade_session``, but the same volume trades in every interval.

    ``curve`` is the broker's, and orders are still planned with it although it is now wrong. The
    broker multiplies the volume of the session by a share of the curve, so the volume is divided by
    that share first. The permanent impact is distorted by this, because it is measured against the
    volume of the whole session. It is a small part of the cost.
    """

    def trade(
        broker: SimulatedBroker,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        max_participation: float | None,
    ) -> tuple[Fill, ...]:
        fills: list[Fill] = []
        for interval, share in enumerate(curve):
            even = {
                item: replace(bar, volume=round(bar.volume / (len(curve) * share)))
                for item, bar in bars.items()
            }
            fills += broker.trade(
                even,
                liquidity,
                first=interval,
                stop=interval + 1,
                max_participation=max_participation,
            )
        return tuple(fills)

    return trade


def follow(
    market: MarketHistory,
    decisions: Sequence[int],
    propose: Propose,
    *,
    settings: ExecutionEngineSettings,
    rules: Rules | None = None,
    after_trip: protocol.AfterTrip = "no switch",
    trade: Trade = trade_session,
) -> AccountRun:
    """Open the account at the first of ``decisions`` and follow it to the end of the last holding
    period. Without ``rules`` every portfolio is bought, as in Stage 6."""

    if rules is None and after_trip != "no switch":
        raise ValueError("a run with a kill switch needs the rules of the risk engine")
    first, delay = decisions[0], stage_6.EXECUTION_DELAY_SESSIONS
    stop = decisions[-1] + delay + 1 + stage_6.HOLDING_SESSIONS
    account = Account(market, settings, rules, after_trip, trade, first)
    for session in range(first, stop):
        if session > first:
            account.settle(session)
        if session in decisions:
            account.decide(session, propose)
    return account.finish(range(first + delay + 1, stop))


@dataclass
class Account:
    """The account while it is being followed. Stage 9 builds on it, with a rule of its own.

    ``ours`` and ``open_orders`` are the books that we keep ourselves, from what the broker reports.
    ``open_orders`` also holds orders that were just filled or cancelled, until nothing is open.
    """

    market: MarketHistory
    settings: ExecutionEngineSettings
    rules: Rules | None
    after_trip: protocol.AfterTrip
    trade: Trade
    first: int
    max_drawdown: float = protocol.RISK.max_drawdown
    recovery_after_sessions: int = protocol.RECOVERY_AFTER_SESSIONS

    broker: SimulatedBroker = field(init=False)
    ours: Books = field(init=False)
    state: StateEvent = field(init=False)
    values: FloatArray = field(init=False)
    open_orders: dict[str, OrderState] = field(default_factory=dict)
    switch: KillSwitch = field(default_factory=KillSwitch)
    tripped_at: int = 0
    liquidated_at: int = 0
    # Only for the report.
    closed_orders: dict[str, OrderState] = field(default_factory=dict)
    known: dict[str, Liquidity] = field(default_factory=dict)
    fills: dict[str, list[Fill]] = field(default_factory=dict)
    dividends: list[tuple[int, Dividend]] = field(default_factory=list)
    targets: dict[int, FloatArray] = field(default_factory=dict)
    judgements: list[Judgement] = field(default_factory=list)
    trips: list[Trip] = field(default_factory=list)
    liquidations: list[Liquidation] = field(default_factory=list)
    results: list[LiquidationResult] = field(default_factory=list)
    recoveries: list[Recovery] = field(default_factory=list)
    halted: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ours = Books(to_money(self.settings.starting_cash), {})
        self.broker = SimulatedBroker(self.settings, self.ours)
        self.values = np.zeros(len(self.market.panel.sessions))
        self.values[self.first] = float(self.ours.cash)
        opened = self.market.panel.sessions[self.first]
        self.state = next_event(None, "opened", opened, "the evaluation begins")

    def settle(self, session: int) -> None:
        """One session: dividends, fills, the value, the kill switch and a running liquidation."""

        bars = self.market.bars_of(session)
        liquidating = self.state.state == "liquidating"
        if self.state.state != "active":
            self.halted.append(session)
        for dividend in self.broker.pay_dividends(bars):
            self.dividends.append((session, dividend))
            self.ours = replace(self.ours, cash=self.ours.cash + dividend.amount)
        if self.open_orders:
            limit = self.settings.liquidation.max_participation if liquidating else None
            known = self.market.liquidity(session - 1, self.settings.liquidity_sessions)
            for fill in self.trade(self.broker, bars, known, limit):
                self._book(fill)
        self._compare()
        self.values[session] = float(self._value(session).value)
        if self.after_trip != "no switch":
            self._watch(session)
        if liquidating:
            self._judge_liquidation(session)
        self._archive()

    def decide(self, session: int, propose: Propose) -> None:
        """Recover if possible, judge the next portfolio, and send its orders if it is accepted."""

        self._recover(session)
        held = self._held(session)
        target = propose(session, held)
        if self.rules is not None:
            outcome, checks = self.rules.judge(session, target, held, self.switch)
            failed = tuple(check for check in checks if check.result != "passed")
            self.judgements.append(Judgement(self.market.day(session), outcome, failed))
            if outcome == "vetoed":
                return
        if self.state.state != "active":
            raise RuntimeError("a portfolio was accepted although trading is halted")
        self._rebalance(session, target)

    def finish(self, sessions: range) -> AccountRun:
        """What happened. An order that is still open is reported as open."""

        return AccountRun(
            first=self.first,
            sessions=sessions,
            values=self.values,
            targets=self.targets,
            orders=tuple(
                TradedOrder(state, self.known[key], tuple(self.fills.get(key, ())))
                for key, state in (self.closed_orders | self.open_orders).items()
            ),
            dividends=tuple(self.dividends),
            judgements=tuple(self.judgements),
            trips=tuple(self.trips),
            liquidations=tuple(self.liquidations),
            results=tuple(self.results),
            recoveries=tuple(self.recoveries),
            halted=tuple(self.halted),
        )

    # Books and value.

    def _book(self, fill: Fill) -> None:
        """Add a fill that the broker reported to our own books."""

        key, item = fill.order_key, fill.instrument_id
        self.fills.setdefault(key, []).append(fill)
        self.open_orders[key] = self.open_orders[key].after_fill(fill.quantity)
        positions = dict(self.ours.positions)
        held = positions.pop(item, 0) + fill.signed_quantity
        if held:
            positions[item] = held
        self.ours = Books(self.ours.cash + fill.cash_change, positions)

    def _compare(self) -> None:
        orders = tuple(self.open_orders.values())
        differences = reconcile(self.ours, self.broker.books, orders, self.broker.orders)
        if differences:
            raise BooksDiffer("; ".join(map(str, differences)))

    def _value(self, session: int) -> AccountValue:
        bars, books = self.market.bars_of(session), self.broker.books
        prices = {item: to_money(bars[item].close) for item in books.positions}
        return AccountValue(self.market.panel.sessions[session], books, prices)

    def _positions(self, session: int) -> dict[int, float]:
        """Dollars held in each instrument at the close."""

        account = self._value(session)
        held = account.books.positions.items()
        return {item: float(count * account.prices[item]) for item, count in held}

    def _held(self, session: int) -> FloatArray | None:
        """The share of each instrument in the whole account, None if nothing is held."""

        positions = self._positions(session)
        if not positions:
            return None
        dollars = [positions.get(item, 0.0) for item in self.market.panel.instrument_ids]
        return np.asarray(np.array(dollars) / self.values[session], dtype=np.float64)

    # Orders.

    def _rebalance(self, session: int, target: FloatArray) -> None:
        stamp, items = self.market.panel.sessions[session], self.market.panel.instrument_ids
        weights = dict(zip(items, target.tolist(), strict=True))
        written = {str(item): weight for item, weight in weights.items()}
        key = content_key({"session": stamp.isoformat(), "weights": written})
        known = self.market.liquidity(session, self.settings.liquidity_sessions)
        orders = rebalance_orders(
            weights,
            self._value(session),
            known,
            self.settings,
            portfolio_key=key,
            decided_at=stamp,
        )
        self._submit(orders, known)
        self.targets[session] = target
        if self.recoveries and self.recoveries[-1].rebought is None:
            self.recoveries[-1] = replace(self.recoveries[-1], rebought=key)

    def _submit(self, orders: Sequence[Order], known: Mapping[int, Liquidity]) -> None:
        """Send new orders. What is left of earlier ones is cancelled first, as by the gate."""

        self._cancel_all()
        self._archive()
        for order in orders:
            self.broker.submit(order)
            self.open_orders[order.order_key] = OrderState(order)
            self.known[order.order_key] = known[order.instrument_id]

    def _cancel_all(self) -> None:
        for key, state in self.open_orders.items():
            if state.status == "open":
                self.open_orders[key] = self.broker.cancel(key)

    def _archive(self) -> None:
        """Once nothing is open, put the orders away and go on with a broker that has only the
        books, because comparing thousands of old orders after every session would take hours."""

        if self.open_orders and all(item.status != "open" for item in self.open_orders.values()):
            self.closed_orders |= self.open_orders
            self.open_orders = {}
            self.broker = SimulatedBroker(self.settings, self.broker.books)

    # The kill switch, and what the rule does in place of a person.

    def _watch(self, session: int) -> None:
        """Move the kill switch on. A new trip halts trading and cancels every open order."""

        stamp, blocked = self.market.panel.sessions[session], self.switch.trip is not None
        daily = float(self.values[session] / self.values[session - 1]) - 1.0
        self.switch = self.switch.after_close(stamp, daily, self.max_drawdown)
        trip = self.switch.trip
        if trip is None or blocked:
            return
        key = content_key({"session": stamp.isoformat(), "drawdown": trip.drawdown})
        reason = f"the drawdown is {trip.drawdown:.2%}"
        self.state = next_event(self.state, "kill_switch", stamp, reason, trip_key=key)
        self.trips.append(trip)
        self.tripped_at = session
        self._cancel_all()
        self._compare()
        if self.after_trip == "liquidate" and self.broker.books.positions:
            self._liquidate(session)

    def _liquidate(self, session: int) -> None:
        """Start an emergency liquidation. All orders are cancelled and the books compared."""

        assert self.rules is not None
        stamp, positions = self.market.panel.sessions[session], self._positions(session)
        who = Authorization(PERSON, "the kill switch tripped")
        liquidation = Liquidation(
            session=stamp,
            authorization=who,
            policy=self.settings.liquidation,
            positions=self.broker.books.positions,
            gross=float(sum(positions.values())),
            before=self.rules.exposure(session, positions),
        )
        known = self.market.liquidity(session, self.settings.liquidity_sessions)
        self._submit(liquidation_orders(liquidation, known, self.settings), known)
        self.state = next_event(
            self.state, "liquidation_started", stamp, who.reason, person=who.person
        )
        self.liquidations.append(liquidation)
        self.liquidated_at = session

    def _judge_liquidation(self, session: int) -> None:
        assert self.rules is not None
        stamp, positions = self.market.panel.sessions[session], self._positions(session)
        result = judge_progress(
            self.liquidations[-1],
            session=stamp,
            sessions_since_start=session - self.liquidated_at,
            books=self.broker.books,
            orders=tuple(self.open_orders.values()),
            gross=float(sum(positions.values())),
            after=self.rules.exposure(session, positions),
        )
        if result is None:
            return
        self._cancel_all()
        completed = result.outcome == "completed"
        cause: Cause = "liquidation_completed" if completed else "liquidation_failed"
        self.state = next_event(self.state, cause, stamp, result.reason)
        self.results.append(result)

    def _recover(self, session: int) -> None:
        """Trading goes on if enough time has passed since the trip and the engine allows it."""

        trip = self.switch.trip
        waited = session - self.tripped_at >= self.recovery_after_sessions
        if self.rules is None or trip is None or self.state.state != "halted" or not waited:
            return
        drawdown = trip.drawdown_since(self.values[self.tripped_at : session + 1])
        if not self.rules.may_recover(session, self._held(session), trip, drawdown):
            return
        self.state = next_event(
            self.state,
            "recovery",
            self.market.panel.sessions[session],
            "every condition of a recovery is met",
            person=PERSON,
        )
        self.switch = self.switch.reset()
        self.recoveries.append(Recovery(self.market.day(session), drawdown))
