"""A simulated broker: one account that fills orders from daily bars. It has no database access.

Only ``gate.py`` may use it. Its record of cash, positions and orders is the truth that our own
books are compared with.

An order that is submitted while a session is being worked waits for the next one, because the plan
for a session is made at its first interval. If a session is never finished, a later one may still
start: nothing traded in the intervals that are missing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from config.settings import ExecutionEngineSettings
from execution_engine.contracts import (
    PRICE_STEP,
    Books,
    Fill,
    Liquidity,
    MarketBar,
    Order,
    OrderState,
    Split,
    to_money,
    utc_text,
)
from execution_engine.scheduling.schedules import plan
from execution_engine.slippage_models.square_root import SquareRootImpact


class BrokerError(Exception):
    """The broker refused an instruction and changed nothing."""


@dataclass(frozen=True)
class Dividend:
    """Cash that the account received because it held ``quantity`` shares at the close before."""

    instrument_id: int
    quantity: int
    amount: Decimal


@dataclass
class _Progress:
    """How far a session was worked. ``plans`` and ``traded`` are by order key."""

    session: datetime
    next_interval: int = 0
    plans: dict[str, tuple[int, ...]] = field(default_factory=dict)
    traded: dict[str, int] = field(default_factory=dict)

    def due(self, order_key: str, interval: int) -> int:
        """What the order should have traded by the end of ``interval`` and has not yet."""

        planned = self.plans.get(order_key, ())
        return sum(planned[: interval + 1]) - self.traded.get(order_key, 0)


class SimulatedBroker:
    """``orders`` are all orders it ever received; filled and cancelled ones stay as they are."""

    def __init__(
        self,
        settings: ExecutionEngineSettings,
        books: Books,
        orders: Sequence[OrderState] = (),
    ) -> None:
        if books.cash < 0 or any(quantity < 0 for quantity in books.positions.values()):
            raise ValueError("the account cannot start with borrowed cash or short positions")
        self._settings = settings
        self._impact = SquareRootImpact(
            settings.half_spread, settings.temporary_impact, settings.permanent_impact
        )
        self._cash = books.cash
        # Plain integers, because numpy's cannot be written as JSON.
        self._positions = {int(item): int(count) for item, count in books.positions.items()}
        self._orders = {state.order.order_key: state for state in orders}
        if len(self._orders) != len(orders):
            raise ValueError("the same order is given twice")
        self._progress: _Progress | None = None
        self._dividends_paid: datetime | None = None

    @property
    def books(self) -> Books:
        """Cash and positions now."""

        return Books(self._cash, dict(self._positions))

    @property
    def orders(self) -> tuple[OrderState, ...]:
        """In the order in which they were submitted."""

        return tuple(self._orders.values())

    def submit(self, order: Order) -> None:
        """Accept a new order. Raises ``BrokerError`` for one it already has, and for a sale of more
        shares than are held and not yet offered by other open orders."""

        if order.order_key in self._orders:
            raise BrokerError(f"order {order.order_key} was already submitted")
        if order.side == "sell":
            item = order.instrument_id
            offered = sum(
                state.remaining
                for state in self._orders.values()
                if state.order.side == "sell" and state.order.instrument_id == item
            )
            free = self._positions.get(item, 0) - offered
            if order.quantity > free:
                raise BrokerError(
                    f"cannot sell {order.quantity} shares of instrument {item}: "
                    f"only {free} are held and not offered yet"
                )
        self._orders[order.order_key] = OrderState(order)

    def cancel(self, order_key: str) -> OrderState:
        """Cancel what is left of an open order and return it. Shares already filled stay filled.
        Raises ``BrokerError`` if there is no such open order."""

        state = self._orders.get(order_key)
        if state is None or state.status != "open":
            found = "unknown" if state is None else state.status
            raise BrokerError(f"order {order_key} cannot be cancelled: it is {found}")
        self._orders[order_key] = state.after_cancellation()
        return self._orders[order_key]

    def convert_split(self, split: Split) -> None:
        """Count a position in new shares, and pay cash for the fraction of a share that is left.

        Raises ``BrokerError`` while an order in the instrument is open, because its quantity is in
        old shares and cannot change.
        """

        item = split.instrument_id
        if any(state.remaining and state.order.instrument_id == item for state in self.orders):
            raise BrokerError(f"an order in instrument {item} is open, so it cannot be split")
        shares, cash = split.convert(self._positions.pop(item, 0))
        if shares:
            self._positions[item] = shares
        self._cash += cash

    def pay_dividends(self, bars: Mapping[int, MarketBar]) -> tuple[Dividend, ...]:
        """Credit the dividends of a session. Call it once per session, before any trade.

        ``bars`` must cover every position, so that no dividend is lost unnoticed.
        """

        _require_all("bar", self._positions, bars)
        if not bars:
            return ()
        session = _common_session(bars)
        if self._dividends_paid is not None and session <= self._dividends_paid:
            raise BrokerError(f"dividends were already paid up to {self._dividends_paid}")
        if self._progress is not None and session <= self._progress.session:
            raise BrokerError(f"trading of {self._progress.session} began: too late for dividends")
        paid = []
        for item, quantity in sorted(self._positions.items()):
            amount = to_money(quantity * bars[item].dividend)
            if amount > 0:
                paid.append(Dividend(item, quantity, amount))
        self._cash += sum((dividend.amount for dividend in paid), Decimal(0))
        self._dividends_paid = session
        return tuple(paid)

    def trade(
        self,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        *,
        first: int = 0,
        stop: int | None = None,
        max_participation: float | None = None,
    ) -> tuple[Fill, ...]:
        """Work every open order through the intervals ``first`` to ``stop - 1`` of one session.

        ``bars`` are of that session and ``liquidity`` was known before it; both must cover every
        instrument with an open order. ``max_participation`` replaces the configured share of the
        volume. Never sells more than is held and never spends more than the cash. Without an open
        order ``bars`` may be empty, and then nothing happens.
        """

        intervals = len(self._settings.volume_curve)
        stop = intervals if stop is None else stop
        share = self._settings.max_participation if max_participation is None else max_participation
        if not 0 <= first < stop <= intervals:
            raise BrokerError(f"cannot trade intervals {first} to {stop - 1} of {intervals}")
        if not 0 < share <= 1:
            raise BrokerError("max_participation must be above 0 and at most 1")
        open_items = {state.order.instrument_id for state in self.orders if state.remaining}
        _require_all("bar", open_items, bars)
        _require_all("liquidity", open_items, liquidity)
        if not bars:
            return ()
        progress = self._progress_at(_common_session(bars), first, liquidity)
        fills = []
        for interval in range(first, stop):
            fills += self._trade_interval(progress, interval, bars, liquidity, share)
            progress.next_interval = interval + 1
        self._progress = progress
        return tuple(fills)

    def _progress_at(
        self, session: datetime, first: int, liquidity: Mapping[int, Liquidity]
    ) -> _Progress:
        """The session so far, or a new one with a plan for every open order."""

        last = self._progress
        if self._dividends_paid is not None and session < self._dividends_paid:
            raise BrokerError(f"{session} is before the last dividends, {self._dividends_paid}")
        if last is not None and session < last.session:
            raise BrokerError(f"{session} is before the last session, {last.session}")
        continued = last is not None and session == last.session
        expected = last.next_interval if last is not None and continued else 0
        if first != expected:
            raise BrokerError(
                f"interval {first} of {session} is out of turn: {expected} intervals were worked"
            )
        if last is not None and continued:
            return last
        waiting = [state for state in self.orders if state.remaining]
        for state in waiting:
            if state.order.decided_at >= session:
                raise BrokerError(f"order {state.order.order_key} was not decided before {session}")
        plans = {
            state.order.order_key: plan(
                state.remaining,
                state.order.algorithm,
                liquidity[state.order.instrument_id],
                self._settings,
            )
            for state in waiting
        }
        return _Progress(session, plans=plans)

    def _trade_interval(
        self,
        progress: _Progress,
        interval: int,
        bars: Mapping[int, MarketBar],
        liquidity: Mapping[int, Liquidity],
        share: float,
    ) -> list[Fill]:
        """Sales first, so that their cash can pay for purchases, each in the order submitted."""

        fills: list[Fill] = []
        taken: dict[int, int] = {}
        waiting = [state for state in self.orders if state.remaining]
        for state in sorted(waiting, key=lambda state: state.order.side == "buy"):
            order = state.order
            due = min(progress.due(order.order_key, interval), state.remaining)
            if due < 1:
                continue
            item = order.instrument_id
            volume = bars[item].volume * self._settings.volume_curve[interval]
            due = min(due, math.floor(share * volume) - taken.get(item, 0))
            fill = self._fill(progress, interval, order, due, bars[item], liquidity[item])
            if fill is not None:
                self._book(progress, fill)
                taken[item] = taken.get(item, 0) + fill.quantity
                fills.append(fill)
        return fills

    def _fill(
        self,
        progress: _Progress,
        interval: int,
        order: Order,
        quantity: int,
        bar: MarketBar,
        known: Liquidity,
    ) -> Fill | None:
        """Up to ``quantity`` shares, as many as the position or the cash allows; None for none."""

        market = bar.market_price(interval, len(self._settings.volume_curve))

        def price(shares: int) -> Decimal:
            cost = self._impact.cost(
                shares,
                interval_volume=bar.volume * self._settings.volume_curve[interval],
                traded_before=progress.traded.get(order.order_key, 0),
                session_volume=bar.volume,
                volatility=known.volatility,
            )
            worse = 1 + cost if order.side == "buy" else 1 - cost
            return max(to_money(market * worse), PRICE_STEP)

        if order.side == "sell":
            quantity = min(quantity, self._positions.get(order.instrument_id, 0))
        else:
            # Fewer shares have a lower price, so this ends at a purchase that the cash can pay.
            while quantity > 0 and quantity * price(quantity) > self._cash:
                quantity = int(self._cash // price(quantity))
        if quantity < 1:
            return None
        return Fill(
            order_key=order.order_key,
            instrument_id=order.instrument_id,
            side=order.side,
            session=bar.session,
            interval=interval,
            quantity=int(quantity),
            price=price(quantity),
            market_price=market,
        )

    def _book(self, progress: _Progress, fill: Fill) -> None:
        """Change cash, position and order by one fill."""

        key, item = fill.order_key, fill.instrument_id
        self._orders[key] = self._orders[key].after_fill(fill.quantity)
        self._cash += fill.cash_change
        self._positions[item] = self._positions.get(item, 0) + fill.signed_quantity
        if self._positions[item] == 0:
            del self._positions[item]
        progress.traded[key] = progress.traded.get(key, 0) + fill.quantity

    def to_json(self) -> dict[str, Any]:
        """Everything it knows as plain JSON types; ``from_json`` gives back an equal broker."""

        progress, paid = self._progress, self._dividends_paid
        return {
            "cash": str(self._cash),
            "positions": {str(item): count for item, count in sorted(self._positions.items())},
            "orders": [
                {"order": state.order.to_json(), "filled": state.filled, "status": state.status}
                for state in self.orders
            ],
            "progress": None
            if progress is None
            else {
                "session": utc_text(progress.session),
                "next_interval": progress.next_interval,
                "plans": {key: list(shares) for key, shares in progress.plans.items()},
                "traded": dict(progress.traded),
            },
            "dividends_paid": None if paid is None else utc_text(paid),
        }

    @classmethod
    def from_json(
        cls, settings: ExecutionEngineSettings, payload: Mapping[str, Any]
    ) -> SimulatedBroker:
        """The broker that ``to_json`` described. ``settings`` are not part of the record."""

        positions = {int(item): int(count) for item, count in payload["positions"].items()}
        orders = [
            OrderState(_order_from_json(entry["order"]), int(entry["filled"]), entry["status"])
            for entry in payload["orders"]
        ]
        broker = cls(settings, Books(Decimal(payload["cash"]), positions), orders)
        progress, paid = payload["progress"], payload["dividends_paid"]
        if progress is not None:
            broker._progress = _Progress(
                session=datetime.fromisoformat(progress["session"]),
                next_interval=int(progress["next_interval"]),
                plans={key: tuple(shares) for key, shares in progress["plans"].items()},
                traded=dict(progress["traded"]),
            )
        broker._dividends_paid = None if paid is None else datetime.fromisoformat(paid)
        return broker


def _order_from_json(payload: Mapping[str, Any]) -> Order:
    decided_at = datetime.fromisoformat(payload["decided_at"])
    # A database may give back 100 for 100.0, which would change the key of the order.
    price = float(payload["decision_price"])
    return Order(**{**payload, "decided_at": decided_at, "decision_price": price})


def _require_all(name: str, needed: Iterable[int], given: Mapping[int, object]) -> None:
    missing = sorted(set(needed) - given.keys())
    if missing:
        raise BrokerError(f"no {name} for instruments {missing}; nothing was traded or paid")


def _common_session(bars: Mapping[int, MarketBar]) -> datetime:
    sessions = {bar.session for bar in bars.values()}
    if len(sessions) != 1:
        raise BrokerError("all bars must be of the same session")
    return sessions.pop()
