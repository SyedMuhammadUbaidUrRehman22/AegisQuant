"""Shared Stage 8 contract: units, timing, orders, fills, costs and who may trade.

Units. Quantities are whole shares and money is in US dollars. What the account pays, receives and
holds is a ``Decimal`` in steps of ``PRICE_STEP``, so its books add up exactly. Prices and volumes
that only describe the market are floats. Volatility and costs are decimals: 0.0002 is 0.02%.

Timing. An order is decided at the close of session ``d`` with data up to that close, and it trades
from session ``d + 1`` on. A session has as many equal intervals as the configured volume curve has
entries. There are no intraday prices, so the market price is assumed to move in a straight line
from the open to the close. What is left of an order at a close stays open for the next session,
until it is filled or cancelled.

Costs. A fill is worse than the market price of its interval by half the spread, by a temporary
impact that grows with the square root of the share of the interval's volume, and by a permanent one
that grows with what the order has already traded. Slippage is measured against ``decision_price``,
the close at which the order was decided. It has two parts: the cost above, and the move of the
market until the fill, which can also be a gain.

Books. The broker's own record of cash, positions and orders is the truth. Ours is built from the
fills that it reported. If the two ever differ, trading stops.

Who may trade. Only ``gate.py`` reaches the broker, and every order needs a stored approval. It
locks the trading state (``risk_engine/trading_state.py``) from the check until the broker has
answered, so no halt can fall in between. The purpose of an order decides when it is allowed:

- ``rebalance``: from an accepted portfolio, only while trading is active.
- ``risk_reduction``: a sale that a named person authorized. It must not be able to oversell a
  position or to raise VaR or CVaR in dollars, however much of it and of the open orders is filled.
- ``liquidation``: a sale of an emergency liquidation, only while the state is ``liquidating``.

Nothing is ever sold because the kill switch tripped. There are no short positions and no borrowed
cash.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import cached_property
from typing import Any, Literal, get_args

from data_pipeline.schema.hashing import sha256_bytes
from risk_engine.trading_state import Authorization

Side = Literal["buy", "sell"]
Purpose = Literal["rebalance", "risk_reduction", "liquidation"]
Algorithm = Literal["vwap", "twap", "almgren_chriss"]
OrderStatus = Literal["open", "filled", "cancelled"]

PRICE_STEP = Decimal("0.0001")

_HASH = re.compile(r"[0-9a-f]{64}")


def to_money(value: float | Decimal) -> Decimal:
    """``value`` in dollars, rounded to ``PRICE_STEP``; half a step goes to the even neighbour."""

    amount = Decimal(str(value))
    if not amount.is_finite():
        raise ValueError(f"{value} is not an amount of money")
    return amount.quantize(PRICE_STEP)


def content_key(payload: Mapping[str, Any]) -> str:
    """SHA-256 of canonical JSON without NaN or Infinity, as in the earlier stages."""

    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(text.encode())


def utc_text(stamp: datetime) -> str:
    """The same text for the same moment in any time zone."""

    _require_aware("a stored time", stamp)
    return stamp.astimezone(UTC).isoformat()


def require_key(name: str, value: str) -> None:
    if _HASH.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _require_aware(name: str, stamp: datetime) -> None:
    if stamp.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _require_choice(name: str, value: str, choices: Any) -> None:
    """Refuse a misspelled value, which Python would accept in spite of the ``Literal``."""

    allowed = get_args(choices)
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {value!r}")


@dataclass(frozen=True)
class MarketBar:
    """One completed session of one instrument, as the simulated broker sees it.

    ``session`` is the end of the bar. ``dividend`` is paid per share to whoever held the share at
    the close before.
    """

    instrument_id: int
    session: datetime
    open: float
    close: float
    volume: int
    dividend: float = 0.0

    def __post_init__(self) -> None:
        _require_aware("session", self.session)
        if not (0 < self.open < math.inf and 0 < self.close < math.inf):
            raise ValueError("open and close must be positive")
        if self.volume < 0 or not 0 <= self.dividend < math.inf:
            raise ValueError("volume and dividend must not be negative")

    def market_price(self, interval: int, intervals: int) -> float:
        """The assumed price in the middle of ``interval``, counted from 0 to ``intervals - 1``."""

        if not 0 <= interval < intervals:
            raise ValueError(f"interval must be between 0 and {intervals - 1}")
        return self.open + (self.close - self.open) * (interval + 0.5) / intervals


@dataclass(frozen=True)
class Liquidity:
    """What is known about an instrument when an order is decided, from data up to that close.

    ``price`` is the close, ``volatility`` the standard deviation of daily returns, and ``volume``
    the average number of shares traded per session. The last two are 0 if they are unknown.
    """

    instrument_id: int
    price: float
    volatility: float
    volume: float

    def __post_init__(self) -> None:
        if not 0 < self.price < math.inf:
            raise ValueError("price must be positive")
        if not 0 <= self.volatility < 1:
            raise ValueError("volatility must be a daily decimal below 1, not percent")
        if not 0 <= self.volume < math.inf:
            raise ValueError("volume must not be negative")


@dataclass(frozen=True)
class Split:
    """A change of the unit in which an instrument is counted.

    ``ratio`` is the number of new shares for each old one: 2 for a split of 2:1, and 0.125 for a
    reverse split of 1:8. ``price`` is the last close of the account, per new share.
    """

    instrument_id: int
    ratio: Decimal
    price: Decimal

    def __post_init__(self) -> None:
        for name, value in (("ratio", self.ratio), ("price", self.price)):
            if not value.is_finite() or value <= 0:
                raise ValueError(f"{name} of a split must be positive")

    def convert(self, quantity: int) -> tuple[int, Decimal]:
        """Whole new shares for ``quantity`` old ones, and the cash for the fraction that is left.

        A ratio such as 1/3 is stored with ten decimals, so 300 shares would become 99.99999999.
        Rounding to a ten-thousandth of a share first makes them 100.
        """

        exact = (quantity * self.ratio).quantize(Decimal("0.0001"))
        shares = int(exact)
        return shares, to_money((exact - shares) * self.price)


@dataclass(frozen=True)
class Order:
    """An instruction to buy or sell, decided at the close ``decided_at``.

    ``source_key`` says where it comes from: the portfolio of a rebalance, the authorization of a
    risk reduction, or the liquidation. One source can have only one order per instrument.
    """

    instrument_id: int
    side: Side
    quantity: int
    purpose: Purpose
    algorithm: Algorithm
    decided_at: datetime
    decision_price: float
    source_key: str

    def __post_init__(self) -> None:
        _require_aware("decided_at", self.decided_at)
        require_key("source_key", self.source_key)
        _require_choice("side", self.side, Side)
        _require_choice("purpose", self.purpose, Purpose)
        _require_choice("algorithm", self.algorithm, Algorithm)
        if self.quantity < 1 or self.quantity % 1 != 0:
            raise ValueError("quantity must be a positive number of whole shares")
        if not 0 < self.decision_price < math.inf:
            raise ValueError("decision_price must be positive")
        if self.purpose != "rebalance" and self.side != "sell":
            raise ValueError(f"a {self.purpose} order can only sell")

    @cached_property
    def order_key(self) -> str:
        return content_key(self.to_json())

    def to_json(self) -> dict[str, Any]:
        """The order exactly as it is hashed and stored."""

        return {
            "instrument_id": int(self.instrument_id),
            "side": self.side,
            "quantity": int(self.quantity),
            "purpose": self.purpose,
            "algorithm": self.algorithm,
            "decided_at": utc_text(self.decided_at),
            "decision_price": float(self.decision_price),
            "source_key": self.source_key,
        }


@dataclass(frozen=True)
class OrderState:
    """An order and what became of it. A partly filled order is still ``open``."""

    order: Order
    filled: int = 0
    status: OrderStatus = "open"

    def __post_init__(self) -> None:
        _require_choice("status", self.status, OrderStatus)
        if self.filled % 1 != 0:
            raise ValueError("filled must be a number of whole shares")
        if not 0 <= self.filled <= self.order.quantity:
            raise ValueError("an order cannot be filled beyond its quantity")
        if (self.status == "filled") != (self.filled == self.order.quantity):
            raise ValueError("an order is filled exactly when its whole quantity is")

    @property
    def remaining(self) -> int:
        """Shares that can still trade: nothing once the order is filled or cancelled."""

        return self.order.quantity - self.filled if self.status == "open" else 0

    def after_fill(self, quantity: int) -> OrderState:
        if not 0 < quantity <= self.remaining:
            raise ValueError("a fill must be positive and at most what is still open")
        filled = self.filled + quantity
        status: OrderStatus = "filled" if filled == self.order.quantity else "open"
        return replace(self, filled=filled, status=status)

    def after_cancellation(self) -> OrderState:
        if self.status != "open":
            raise ValueError(f"a {self.status} order cannot be cancelled")
        return replace(self, status="cancelled")


@dataclass(frozen=True)
class Fill:
    """Shares that traded in one interval of a session.

    ``price`` is what the account paid or received per share. ``market_price`` is the price of the
    interval without this order's cost.
    """

    order_key: str
    instrument_id: int
    side: Side
    session: datetime
    interval: int
    quantity: int
    price: Decimal
    market_price: float

    def __post_init__(self) -> None:
        require_key("order_key", self.order_key)
        _require_aware("session", self.session)
        _require_choice("side", self.side, Side)
        if self.interval < 0:
            raise ValueError("interval must not be negative")
        if self.quantity < 1 or self.quantity % 1 != 0:
            raise ValueError("quantity must be a positive number of whole shares")
        if (
            not self.price.is_finite()
            or self.price <= 0
            or self.price != self.price.quantize(PRICE_STEP)
        ):
            raise ValueError(f"price must be positive and in steps of {PRICE_STEP}")
        if not 0 < self.market_price < math.inf:
            raise ValueError("market_price must be positive")

    @property
    def signed_quantity(self) -> int:
        """Change of the position: positive for a purchase, negative for a sale."""

        return self.quantity if self.side == "buy" else -self.quantity

    @property
    def cash_change(self) -> Decimal:
        """Exact, because the price has four decimals and the quantity none."""

        return -self.signed_quantity * self.price


@dataclass(frozen=True)
class Slippage:
    """How much worse than ``decision_price`` an order traded, as a share of the filled quantity's
    value at that price.

    ``cost`` is due to the spread and the impact, ``market_move`` to prices that moved before the
    fill. Positive is a loss, for purchases and sales alike.
    """

    cost: float
    market_move: float

    @property
    def total(self) -> float:
        return self.cost + self.market_move


def measure_slippage(order: Order, fills: tuple[Fill, ...]) -> Slippage:
    """The slippage of the filled part of ``order``, relative to its value at the decision.

    What was never filled is not counted, so a low slippage does not mean that the order was done.
    """

    expected = (order.order_key, order.instrument_id, order.side)
    if not fills or any(
        (fill.order_key, fill.instrument_id, fill.side) != expected for fill in fills
    ):
        raise ValueError("slippage needs the fills of this order, and at least one")
    quantity = sum(fill.quantity for fill in fills)
    if quantity > order.quantity:
        raise ValueError("the fills are more than the order, so one of them is counted twice")
    sign = 1.0 if order.side == "buy" else -1.0
    decided = quantity * order.decision_price
    market = math.fsum(fill.quantity * fill.market_price for fill in fills)
    paid = float(sum((fill.quantity * fill.price for fill in fills), Decimal(0)))
    return Slippage(
        cost=sign * (paid - market) / decided, market_move=sign * (market / decided - 1)
    )


@dataclass(frozen=True)
class Books:
    """Cash and whole shares by ``instrument_id``, without entries of zero shares.

    Negative cash or shares are wrong here, but a broker could report them, and then comparing the
    books has to show it. ``AccountValue`` refuses them.
    """

    cash: Decimal
    positions: Mapping[int, int]

    def __post_init__(self) -> None:
        if not self.cash.is_finite():
            raise ValueError("cash must be a finite amount")
        if any(quantity == 0 for quantity in self.positions.values()):
            raise ValueError("a position of zero shares must be left out")
        if any(quantity % 1 != 0 for quantity in self.positions.values()):
            raise ValueError("positions must be whole shares")


@dataclass(frozen=True)
class AccountValue:
    """The account after the close of ``session``. ``prices`` are the closes of what is held."""

    session: datetime
    books: Books
    prices: Mapping[int, Decimal]

    def __post_init__(self) -> None:
        _require_aware("session", self.session)
        if self.prices.keys() != self.books.positions.keys():
            raise ValueError("every position needs a price, and nothing else does")
        if any(not price.is_finite() or price <= 0 for price in self.prices.values()):
            raise ValueError("prices must be positive")
        if self.books.cash < 0 or any(count < 0 for count in self.books.positions.values()):
            raise ValueError("the account must not owe cash or shares; compare it with the broker")

    @property
    def value(self) -> Decimal:
        """Cash plus the value of every position."""

        held = (count * self.prices[item] for item, count in self.books.positions.items())
        return self.books.cash + sum(held, Decimal(0))


@dataclass(frozen=True)
class Approval:
    """The stored permission for the orders of one source, given at the close ``session``.

    ``state_position`` is the entry of the trading state's log under which it was given.
    ``findings`` says in words what was checked. ``authorization`` names the person behind a sale
    for ``risk_reduction`` or ``liquidation``. It is None for a rebalance, which the risk engine
    accepted.
    """

    purpose: Purpose
    source_key: str
    session: datetime
    state_position: int
    findings: tuple[str, ...]
    authorization: Authorization | None = None

    def __post_init__(self) -> None:
        _require_aware("session", self.session)
        require_key("source_key", self.source_key)
        _require_choice("purpose", self.purpose, Purpose)
        if self.state_position < 0:
            raise ValueError("state_position must not be negative")
        if self.purpose == "rebalance" and self.authorization is not None:
            raise ValueError("a rebalance is approved by the risk engine, not by a person")
        if self.purpose != "rebalance" and self.authorization is None:
            raise ValueError(f"a {self.purpose} needs the authorization of a person")

    @property
    def approval_key(self) -> str:
        return content_key(self.to_json())

    def to_json(self) -> dict[str, Any]:
        """Exactly as it is hashed and stored."""

        who = self.authorization
        return {
            "purpose": self.purpose,
            "source_key": self.source_key,
            "session": utc_text(self.session),
            "state_position": int(self.state_position),
            "findings": list(self.findings),
            "person": None if who is None else who.person,
            "reason": None if who is None else who.reason,
        }
