"""What the orders cost: the protocol's one test, and descriptions of the same orders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from execution_engine.contracts import Fill, Liquidity, measure_slippage
from execution_engine.evaluation import protocol
from execution_engine.evaluation.account import AccountRun, TradedOrder
from execution_engine.evaluation.history import MarketHistory


@dataclass(frozen=True)
class CostTest:
    """The average cost of the tested orders between its bounds, as shares of the dollars traded."""

    cost: float
    lowest: float
    highest: float

    @property
    def conclusion(self) -> str:
        if self.cost < self.lowest:
            return "The simulation is too optimistic"
        if self.cost > self.highest:
            return "Stage 6's returns after costs were too high"
        return "Plausible, and Stage 6's assumption was cautious enough at this size"


@dataclass(frozen=True)
class CostSummary:
    """Some orders together.

    ``cost``, ``market_move`` and ``published_cost`` are shares of ``dollars_traded``. The last is
    None if a volume was not known. ``slippage_deviation`` is the standard deviation of the total
    slippage from order to order, None for fewer than two. ``unfinished_first_day`` counts orders
    that were not filled in their first session and ``never_finished`` those of them that were not
    filled at all or only in part. ``longest_sessions`` is the longest time to finish an order.
    ``unfilled_shares`` were ordered and never traded, ``unfilled_dollars`` is their value when they
    were ordered.
    """

    orders: int
    dollars_traded: float
    cost: float
    market_move: float
    published_cost: float | None
    slippage_deviation: float | None
    unfinished_first_day: int
    never_finished: int
    longest_sessions: int
    unfilled_shares: int
    unfilled_dollars: float


@dataclass(frozen=True)
class LargeOrder:
    """An order with a large ``share`` of the volume of a session, the largest one if there were
    several. ``cost`` and ``market_move`` are shares of its value at the decision."""

    day: date
    symbol: str
    side: str
    quantity: int
    filled: int
    share: float
    volatility: float
    cost: float
    market_move: float


def published_cost(quantity: float, known: Liquidity) -> float:
    """What Almgren et al. (2005) estimate for an order that takes one session, without spread."""

    if known.volume <= 0:
        raise ValueError("the published formula needs a known volume")
    share = quantity / known.volume
    temporary = protocol.PUBLISHED_TEMPORARY * math.pow(share, protocol.PUBLISHED_EXPONENT)
    return known.volatility * (temporary + protocol.PUBLISHED_PERMANENT / 2 * share)


def dollars_traded(fills: Sequence[Fill]) -> float:
    return math.fsum(fill.quantity * float(fill.price) for fill in fills)


def cost_in_dollars(fills: Sequence[Fill]) -> float:
    """What spread and impact took: the difference to the market price of each interval."""

    return math.fsum(
        fill.signed_quantity * (float(fill.price) - fill.market_price) for fill in fills
    )


def after_first_purchase(run: AccountRun) -> tuple[TradedOrder, ...]:
    """The orders of the second rebalance and all later ones, which the protocol measures."""

    first = min(item.state.order.decided_at for item in run.orders)
    return tuple(item for item in run.orders if item.state.order.decided_at > first)


def summarize_costs(orders: Sequence[TradedOrder], market: MarketHistory) -> CostSummary:
    """The averages are weighted by the dollars traded."""

    traded = [item for item in orders if item.fills]
    dollars = [dollars_traded(item.fills) for item in traded]
    total = math.fsum(dollars)
    if total <= 0:
        raise ValueError("nothing was traded, so there is no cost to measure")
    published = None
    if all(item.known.volume > 0 for item in traded):
        estimates = (published_cost(item.state.filled, item.known) for item in traded)
        published = math.fsum(map(math.prod, zip(estimates, dollars, strict=True))) / total
    moves = math.fsum(
        fill.signed_quantity * (fill.market_price - item.state.order.decision_price)
        for item in traded
        for fill in item.fills
    )
    slippage = [measure_slippage(item.state.order, item.fills).total for item in traded]
    row = {stamp: number for number, stamp in enumerate(market.panel.sessions)}
    # Sessions until the last share, None if there never was one.
    needed = [
        row[item.fills[-1].session] - row[item.state.order.decided_at]
        if item.state.status == "filled"
        else None
        for item in orders
    ]
    unfilled = [item.state.order.quantity - item.state.filled for item in orders]
    return CostSummary(
        orders=len(orders),
        dollars_traded=total,
        cost=math.fsum(cost_in_dollars(item.fills) for item in traded) / total,
        market_move=moves / total,
        published_cost=published,
        slippage_deviation=float(np.std(slippage, ddof=1)) if len(slippage) > 1 else None,
        unfinished_first_day=sum(sessions != 1 for sessions in needed),
        never_finished=sum(sessions is None for sessions in needed),
        longest_sessions=max((item for item in needed if item is not None), default=0),
        unfilled_shares=sum(unfilled),
        unfilled_dollars=math.fsum(
            shares * item.state.order.decision_price
            for shares, item in zip(unfilled, orders, strict=True)
        ),
    )


def check_costs(summary: CostSummary) -> CostTest:
    """The protocol's test."""

    if summary.published_cost is None:
        raise ValueError("the test needs the volume of every order")
    return CostTest(summary.cost, summary.published_cost, protocol.HIGHEST_COST)


def largest_orders(
    orders: Sequence[TradedOrder], market: MarketHistory, count: int
) -> tuple[LargeOrder, ...]:
    """The ``count`` orders that took the largest share of the volume of a session."""

    row = {stamp: number for number, stamp in enumerate(market.panel.sessions)}
    symbol = dict(zip(market.panel.instrument_ids, market.symbols, strict=True))
    found = []
    for item in orders:
        order, by_session = item.state.order, dict[int, int]()
        for fill in item.fills:
            session = row[fill.session]
            by_session[session] = by_session.get(session, 0) + fill.quantity
        shares = {
            session: quantity / market.bars_of(session)[order.instrument_id].volume
            for session, quantity in by_session.items()
        }
        if not shares:
            continue
        session = max(shares, key=lambda number: shares[number])
        slippage = measure_slippage(order, item.fills)
        found.append(
            LargeOrder(
                day=market.day(session),
                symbol=symbol[order.instrument_id],
                side=order.side,
                quantity=order.quantity,
                filled=item.state.filled,
                share=shares[session],
                volatility=item.known.volatility,
                cost=slippage.cost,
                market_move=slippage.market_move,
            )
        )
    return tuple(sorted(found, key=lambda item: item.share, reverse=True)[:count])
