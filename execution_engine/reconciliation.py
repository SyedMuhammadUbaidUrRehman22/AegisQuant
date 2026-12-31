"""Compare our books with the broker's. A single difference is enough to stop trading."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from execution_engine.contracts import Books, OrderState


@dataclass(frozen=True)
class Difference:
    """One entry that does not match. ``subject`` is ``cash``, ``position 7`` or ``order <key>``."""

    subject: str
    ours: Decimal | int | str | None
    broker: Decimal | int | str | None

    def __str__(self) -> str:
        return f"{self.subject}: {self.ours} in our books, {self.broker} at the broker"


def reconcile(
    ours: Books,
    broker: Books,
    our_orders: Sequence[OrderState],
    broker_orders: Sequence[OrderState],
) -> tuple[Difference, ...]:
    """Every difference in cash, positions and orders; empty if the books match.

    Nothing is rounded and nothing is tolerated: cash is exact on both sides. An order has one entry
    that shows its status and quantities on both sides. Cash comes first, then positions and orders
    by their key, so the same books always give the same result.
    """

    differences = []
    if ours.cash != broker.cash:
        differences.append(Difference("cash", ours.cash, broker.cash))
    for item in sorted(ours.positions.keys() | broker.positions.keys()):
        held, there = ours.positions.get(item, 0), broker.positions.get(item, 0)
        if held != there:
            differences.append(Difference(f"position {item}", held, there))
    our_texts, broker_texts = _describe(our_orders), _describe(broker_orders)
    for key in sorted(our_texts.keys() | broker_texts.keys()):
        text, other = our_texts.get(key, "missing"), broker_texts.get(key, "missing")
        if text != other:
            differences.append(Difference(f"order {key}", text, other))
    return tuple(differences)


def _describe(orders: Sequence[OrderState]) -> dict[str, str]:
    """Everything that is compared about each order. One that is listed twice shows up twice."""

    texts = defaultdict(list)
    for state in orders:
        texts[state.order.order_key].append(
            f"{state.status} with {state.filled} of {state.order.quantity} shares filled"
        )
    return {key: " and ".join(sorted(found)) for key, found in texts.items()}
