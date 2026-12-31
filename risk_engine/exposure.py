"""What is at risk in dollars, and whether a sale can only lower it. Pure functions."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import product

import numpy as np

from config.settings import RiskEngineSettings
from monte_carlo.calibration import ReturnPanel
from risk_engine.account import Exposure
from risk_engine.metrics import portfolio_returns, rescaled_returns, var_and_cvar

# Every instrument with open sales triples the number of combinations: 5 give 243.
MAX_INSTRUMENTS_ON_SALE = 5
# Relative: how much larger a risk may be before it counts as higher and not as rounding.
_ROUNDING = 1e-9


@dataclass(frozen=True)
class ReductionFinding:
    """One thing that was checked about a sale. ``passed`` is False if it forbids the sale."""

    passed: bool
    reason: str


def dollar_exposure(
    positions: Mapping[int, float], panel: ReturnPanel, settings: RiskEngineSettings
) -> Exposure:
    """Gross value, VaR and CVaR of ``positions``, dollars by instrument, by the deciding method.

    After a crash, old losses are rescaled so much that they can exceed 100%. Without borrowing,
    positions cannot lose more than they are worth, so each loss is limited to that. Raises
    ``ValueError`` for an instrument outside of ``panel``, because its risk would go unseen.
    """

    unknown = sorted(positions.keys() - set(panel.instrument_ids))
    if unknown:
        raise ValueError(f"there are no returns to measure the risk of instruments {unknown}")
    if any(not 0 <= value < math.inf for value in positions.values()):
        raise ValueError("positions must be finite dollars and not negative")
    dollars = np.array([positions.get(item, 0.0) for item in panel.instrument_ids])
    gross = math.fsum(dollars)
    if gross == 0:
        return Exposure(gross=0.0, var=0.0, cvar=0.0)
    scaled = rescaled_returns(
        portfolio_returns(dollars / gross, panel.values),
        decay=settings.volatility_decay,
        start_sessions=settings.volatility_start_sessions,
    )
    var, cvar = var_and_cvar(np.maximum(scaled, -1.0), settings.confidence)
    return Exposure(gross=gross, var=gross * var, cvar=gross * cvar)


def check_reduction(
    instrument_id: int,
    quantity: int,
    *,
    positions: Mapping[int, int],
    open_sales: Mapping[int, int],
    prices: Mapping[int, float],
    measure: Callable[[Mapping[int, float]], Exposure],
) -> tuple[ReductionFinding, ...]:
    """Whether selling ``quantity`` shares can oversell the position or raise the dollar risk.

    ``open_sales`` are the shares by instrument that open sales can still sell. Any part of them and
    any part of the new sale may be filled in the end. VaR can be highest in between, so the parts
    are none, half and all of the open sales of each instrument, combined with one to four quarters
    of the new sale. The sale is allowed only if every finding has passed.
    """

    if quantity < 1:
        raise ValueError("quantity must be a positive number of whole shares")
    if any(count < 0 for count in open_sales.values()):
        raise ValueError("open sales must not be negative")
    waiting = {item: count for item, count in open_sales.items() if count}
    shares = _check_shares(instrument_id, quantity, positions, waiting)
    if not shares.passed:
        return (shares,)
    if len(waiting) > MAX_INSTRUMENTS_ON_SALE:
        reason = (
            f"sales are open in {len(waiting)} instruments, and their combinations can be checked "
            f"for at most {MAX_INSTRUMENTS_ON_SALE}; wait until some are filled or cancelled"
        )
        return shares, ReductionFinding(False, reason)
    unpriced = sorted(item for item, count in positions.items() if count and item not in prices)
    if unpriced:
        raise ValueError(f"there is no price for the held instruments {unpriced}")
    outcomes = _outcomes(instrument_id, quantity, positions, waiting, prices, measure)
    return (
        shares,
        _check_risk("VaR", outcomes, lambda exposure: exposure.var),
        _check_risk("CVaR", outcomes, lambda exposure: exposure.cvar),
        _check_gross(outcomes),
    )


@dataclass(frozen=True)
class _Outcome:
    """What is at risk without and with a part of the new sale, for one way the orders may fill."""

    description: str
    without: Exposure
    with_sale: Exposure


def _check_shares(
    instrument_id: int, quantity: int, positions: Mapping[int, int], open_sales: Mapping[int, int]
) -> ReductionFinding:
    for item, count in open_sales.items():
        if count > positions.get(item, 0):
            reason = (
                f"open sales already offer {count} shares of instrument {item}, "
                f"but only {positions.get(item, 0)} are held"
            )
            return ReductionFinding(False, reason)
    held, offered = positions.get(instrument_id, 0), open_sales.get(instrument_id, 0)
    reason = (
        f"{quantity} shares of instrument {instrument_id} are to be sold, {held} are held and "
        f"open sales already offer {offered} of these"
    )
    return ReductionFinding(quantity <= held - offered, reason)


def _outcomes(
    instrument_id: int,
    quantity: int,
    positions: Mapping[int, int],
    open_sales: Mapping[int, int],
    prices: Mapping[int, float],
    measure: Callable[[Mapping[int, float]], Exposure],
) -> list[_Outcome]:
    def exposure(sold: Mapping[int, int]) -> Exposure:
        left = {item: count - sold.get(item, 0) for item, count in positions.items()}
        return measure({item: count * prices[item] for item, count in left.items() if count})

    items = sorted(open_sales)
    parts = [sorted({0, open_sales[item] // 2, open_sales[item]}) for item in items]
    new_sales = sorted({quantity * quarters // 4 for quarters in range(1, 5)} - {0})
    outcomes = []
    for filled in product(*parts):
        sold = dict(zip(items, filled, strict=True))
        without = exposure(sold)
        for count in new_sales:
            both = sold | {instrument_id: sold.get(instrument_id, 0) + count}
            description = _describe(instrument_id, count, sold)
            outcomes.append(_Outcome(description, without, exposure(both)))
    return outcomes


def _describe(instrument_id: int, count: int, sold: Mapping[int, int]) -> str:
    text = f"if {count} shares of instrument {instrument_id} are sold"
    others = [f"{part} of instrument {item}" for item, part in sold.items() if part]
    if others:
        return f"{text} after the open sales sold {' and '.join(others)}"
    return f"{text} and no open sale is filled" if sold else text


def _check_risk(
    name: str, outcomes: list[_Outcome], risk: Callable[[Exposure], float]
) -> ReductionFinding:
    higher = [
        item
        for item in outcomes
        if risk(item.with_sale) > risk(item.without) + _ROUNDING * abs(risk(item.without))
    ]
    if not higher:
        reason = f"the one-day {name} rises in none of {len(outcomes)} ways the orders may fill"
        return ReductionFinding(True, reason)
    worst = max(higher, key=lambda item: risk(item.with_sale) - risk(item.without))
    reason = (
        f"the one-day {name} would rise from ${risk(worst.without):,.2f} to "
        f"${risk(worst.with_sale):,.2f} {worst.description}"
    )
    return ReductionFinding(False, reason)


def _check_gross(outcomes: list[_Outcome]) -> ReductionFinding:
    for item in outcomes:
        if not item.with_sale.gross < item.without.gross:
            reason = f"the value of all positions would not fall {item.description}"
            return ReductionFinding(False, reason)
    return ReductionFinding(True, "every part of the sale lowers the value of all positions")
