"""Emergency liquidation: a person starts it, it sells by a fixed policy, and it checks itself.

It is separate from the kill switch, which never sells. The steps are: cancel all orders, compare
our books with the broker's, sell, and verify that the exposure really fell. If a step fails, it
stops, and trading stays halted.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from config.settings import ExecutionEngineSettings, LiquidationSettings
from execution_engine.contracts import (
    Books,
    Liquidity,
    Order,
    OrderState,
    content_key,
    utc_text,
)
from execution_engine.scheduling.schedules import choose_algorithm
from risk_engine.account import Exposure
from risk_engine.trading_state import Authorization

Outcome = Literal["completed", "failed"]


@dataclass(frozen=True)
class Liquidation:
    """What was started: when, by whom, by which policy, and what was held.

    ``gross`` is the value of all positions in dollars. ``before`` is None if VaR could not be
    measured, which must not stop an emergency.
    """

    session: datetime
    authorization: Authorization
    policy: LiquidationSettings
    positions: Mapping[int, int]
    gross: float
    before: Exposure | None

    def __post_init__(self) -> None:
        if self.session.utcoffset() is None:
            raise ValueError("session must be timezone-aware")
        if not self.positions:
            raise ValueError("nothing is held, so there is nothing to liquidate")
        if any(quantity < 1 for quantity in self.positions.values()):
            raise ValueError("every position must be a positive number of whole shares")
        if not 0 < self.gross < math.inf:
            raise ValueError("gross must be positive")

    @property
    def liquidation_key(self) -> str:
        return content_key(self.to_json())

    def shares_to_sell(self) -> dict[int, int]:
        """The policy's fraction of every position, rounded up to whole shares.

        This is at least one share of each and never more than is held. The decimal arithmetic
        matters: as floats, 0.07 * 100 is a little above 7 and would sell 8 shares.
        """

        fraction = Decimal(str(self.policy.fraction))
        return {item: math.ceil(fraction * held) for item, held in sorted(self.positions.items())}

    def to_json(self) -> dict[str, Any]:
        """Exactly as it is hashed and stored. JSON only has text as keys, so the instruments are
        written as text."""

        return {
            "session": utc_text(self.session),
            "person": self.authorization.person,
            "reason": self.authorization.reason,
            "policy": self.policy.model_dump(),
            "positions": {str(item): int(held) for item, held in self.positions.items()},
            "gross": float(self.gross),
            "before": None if self.before is None else asdict(self.before),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> Liquidation:
        """The liquidation that ``to_json`` wrote, with the same key."""

        before = payload["before"]
        return cls(
            session=datetime.fromisoformat(payload["session"]),
            authorization=Authorization(payload["person"], payload["reason"]),
            policy=LiquidationSettings(**payload["policy"]),
            positions={int(item): held for item, held in payload["positions"].items()},
            gross=payload["gross"],
            before=None if before is None else Exposure(**before),
        )


@dataclass(frozen=True)
class LiquidationResult:
    """How it ended, with what is still held in dollars. ``after`` is None if VaR is unknown."""

    liquidation_key: str
    session: datetime
    outcome: Outcome
    reason: str
    gross: float
    after: Exposure | None


def liquidation_orders(
    liquidation: Liquidation,
    liquidity: Mapping[int, Liquidity],
    settings: ExecutionEngineSettings,
    *,
    prices: Mapping[int, float] | None = None,
) -> tuple[Order, ...]:
    """The sales that the policy asks for, one per position.

    ``prices`` are the last known closes. They are used for a position without ``liquidity``: an
    emergency must not wait for a volume, so such a position is sold in equal parts. Only the lack
    of any price raises ``ValueError``, because an order cannot be written without one.
    """

    known = dict(liquidity)
    for item, price in (prices or {}).items():
        known.setdefault(item, Liquidity(item, price, volatility=0.0, volume=0.0))
    missing = sorted(liquidation.positions.keys() - known.keys())
    if missing:
        raise ValueError(
            f"no price is known for the instruments {missing}, so no sale was prepared; "
            "store their latest prices and start the liquidation again"
        )
    return tuple(
        Order(
            instrument_id=item,
            side="sell",
            quantity=quantity,
            purpose="liquidation",
            algorithm=choose_algorithm(settings.algorithm, known[item]),
            decided_at=liquidation.session,
            decision_price=known[item].price,
            source_key=liquidation.liquidation_key,
        )
        for item, quantity in liquidation.shares_to_sell().items()
    )


def judge_progress(
    liquidation: Liquidation,
    *,
    session: datetime,
    sessions_since_start: int,
    books: Books,
    orders: tuple[OrderState, ...],
    gross: float,
    after: Exposure | None,
    split: Collection[int] = (),
) -> LiquidationResult | None:
    """The result after the close ``session``, or None while it is still selling.

    ``books`` and ``orders`` are the broker's. ``orders`` are those of this liquidation. ``split``
    are the instruments that were split since the start. Their shares cannot be compared any more,
    and what was left of their orders is cancelled, so the liquidation has failed. A new one can
    start at the same close, from the new number of shares.

    It is completed only if every order is filled, the shares at the broker are exactly those of the
    start minus the ones sold, and the exposure in dollars fell. Counting shares proves that the
    sales happened. Dollars alone do not, because prices move too. If VaR is not known on both
    sides, the reason says that it was not compared.

    A completed liquidation still leaves trading halted. It only shows that the risk fell, not that
    its cause is gone. If trading went on by itself, the next accepted portfolio would buy
    everything back, so a person has to authorize a recovery first.
    """

    if session <= liquidation.session or sessions_since_start < 1:
        raise ValueError("a liquidation can only be judged at a close after its start")
    if any(state.order.source_key != liquidation.liquidation_key for state in orders):
        raise ValueError("only the orders of this liquidation can be judged")
    if not 0 <= gross < math.inf or (gross > 0) != bool(books.positions):
        raise ValueError("gross must be the value of the positions in the books")

    selling = any(state.status == "open" for state in orders)
    problems = [
        f"instrument {item} was split, which cancels any open order and changes the number of "
        "its shares; start another liquidation for what is still held"
        for item in sorted(split)
    ]
    problems += _wrong_orders(liquidation, orders) + _wrong_shares(liquidation, books, orders)
    if not problems and selling:
        if sessions_since_start < liquidation.policy.max_sessions:
            return None
        problems = [f"it is not finished after {sessions_since_start} sessions"]
    elif not problems:
        problems = _risk_not_lower(liquidation, gross, after)

    findings = "; ".join(problems) or "every order is filled and the exposure fell"
    if not problems and (liquidation.before is None or after is None):
        findings += "; VaR and CVaR could not be compared"
    return LiquidationResult(
        liquidation_key=liquidation.liquidation_key,
        session=session,
        outcome="failed" if problems else "completed",
        reason=f"{findings}. {_still_held(books)}",
        gross=gross,
        after=after,
    )


def _wrong_orders(liquidation: Liquidation, orders: tuple[OrderState, ...]) -> list[str]:
    """Orders that were cancelled, or that are not the ones the policy asks for."""

    problems = [
        f"the order for instrument {state.order.instrument_id} was cancelled after "
        f"{state.filled} of {state.order.quantity} shares"
        for state in orders
        if state.status == "cancelled"
    ]
    asked = sorted(liquidation.shares_to_sell().items())
    if sorted((state.order.instrument_id, state.order.quantity) for state in orders) != asked:
        problems.append("the orders at the broker are not the ones that the policy asks for")
    return problems


def _wrong_shares(
    liquidation: Liquidation, books: Books, orders: tuple[OrderState, ...]
) -> list[str]:
    """Positions that are not exactly what was held at the start minus what these orders sold."""

    sold: dict[int, int] = {}
    for state in orders:
        item = state.order.instrument_id
        sold[item] = sold.get(item, 0) + state.filled
    problems = []
    for item in sorted(liquidation.positions.keys() | books.positions.keys()):
        start, held = liquidation.positions.get(item, 0), books.positions.get(item, 0)
        expected = start - sold.get(item, 0)
        if held > start:
            problems.append(f"instrument {item} grew from {start} to {held} shares")
        elif held < expected:
            problems.append(
                f"{expected - held} shares of instrument {item} are missing "
                "that this liquidation did not sell"
            )
        elif held > expected:
            problems.append(
                f"{held - expected} shares of instrument {item} are still held "
                "although they were reported as sold"
            )
    return problems


def _risk_not_lower(liquidation: Liquidation, gross: float, after: Exposure | None) -> list[str]:
    """What did not fall although everything was sold, for example because prices rose."""

    problems = []
    if gross >= liquidation.gross:
        problems.append(
            f"everything was sold as planned, but the positions are worth ${gross:,.2f}, "
            f"not less than the ${liquidation.gross:,.2f} at the start"
        )
    before = liquidation.before
    if before is None or after is None:
        return problems
    for name, old, new in (("VaR", before.var, after.var), ("CVaR", before.cvar, after.cvar)):
        if new > old:
            problems.append(f"the one-day {name} went from ${old:,.2f} to ${new:,.2f}")
    return problems


def _still_held(books: Books) -> str:
    if not books.positions:
        return "Nothing is held any more"
    held = ", ".join(
        f"{count} shares of instrument {item}" for item, count in sorted(books.positions.items())
    )
    return f"Still held: {held}"
