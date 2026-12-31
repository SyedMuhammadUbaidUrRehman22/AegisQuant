"""Split an order over the intervals of a session: VWAP, TWAP and Almgren-Chriss.

VWAP and TWAP are the baselines: they follow the volume curve or the clock. The model of Almgren and
Chriss, "Optimal execution of portfolio transactions" (2001), trades faster at first. That costs
more impact, but leaves fewer shares exposed to price moves. It minimizes

    expected cost + risk_aversion * variance of the cost        (dollars, squared dollars)

Its units, for ``quantity`` shares in ``n`` intervals and with the interval as the unit of time:

- Volatility of an interval, in dollars per share: price * daily volatility / sqrt(n).
- Temporary impact, in dollars per share: ``slope`` * shares traded in the interval. The real one in
  ``slippage_models`` is price * temporary_impact * daily volatility * sqrt(shares / volume of the
  interval). ``slope`` makes both equal at the average speed of the order, quantity / n shares per
  interval, in an interval with the average volume, volume / n.
- Spread and permanent impact cost the same for every schedule, so they do not change the best one.

The volatility is that of a whole day, including the night, so it overstates the risk a little.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from config.settings import ExecutionEngineSettings
from execution_engine.contracts import Algorithm, Liquidity


@dataclass(frozen=True)
class ScheduleRisk:
    """What a schedule is expected to cost, and how uncertain that is because prices move.

    Both are in dollars and compared with trading everything at the first interval's market price.
    """

    expected_cost: float
    standard_deviation: float


def split(quantity: int, shares: Sequence[float]) -> tuple[int, ...]:
    """Whole numbers in proportion to ``shares`` that sum to exactly ``quantity``.

    Every number is rounded down first. What is missing then goes, one each, to those that lost the
    most, and to the earlier one of two that lost the same.
    """

    if quantity < 0:
        raise ValueError("quantity must not be negative")
    if not shares or not all(0 <= share < math.inf for share in shares) or not any(shares):
        raise ValueError("shares must be finite and not negative, and at least one positive")
    # Exact arithmetic on the decimals as they are written, so that equal remainders are equal.
    weights = [Fraction(str(float(share))) for share in shares]
    total = sum(weights)
    exact = [quantity * weight / total for weight in weights]
    rounded = [math.floor(number) for number in exact]
    by_loss = sorted(range(len(exact)), key=lambda index: rounded[index] - exact[index])
    for index in by_loss[: quantity - sum(rounded)]:
        rounded[index] += 1
    return tuple(rounded)


def choose_algorithm(preferred: Algorithm, liquidity: Liquidity) -> Algorithm:
    """``preferred``, or ``twap`` if it needs a volume or a volatility that is not known."""

    if preferred == "vwap" and liquidity.volume > 0:
        return "vwap"
    if preferred == "almgren_chriss" and liquidity.volume > 0 and liquidity.volatility > 0:
        return "almgren_chriss"
    return "twap"


def plan(
    quantity: int,
    algorithm: Algorithm,
    liquidity: Liquidity,
    settings: ExecutionEngineSettings,
) -> tuple[int, ...]:
    """Shares to trade in each interval of one session; they sum to ``quantity``.

    An order can stay open for days, so the fallback of ``choose_algorithm`` is applied again.
    """

    if quantity < 1:
        raise ValueError("quantity must be a positive number of whole shares")
    usable = choose_algorithm(algorithm, liquidity)
    if usable == "vwap":
        return split(quantity, settings.volume_curve)
    if usable == "almgren_chriss":
        return split(quantity, almgren_chriss_shares(quantity, liquidity, settings))
    return split(quantity, [1.0] * len(settings.volume_curve))


def almgren_chriss_shares(
    quantity: float, liquidity: Liquidity, settings: ExecutionEngineSettings
) -> tuple[float, ...]:
    """The part of ``quantity`` to trade in each interval before rounding; the parts sum to 1."""

    intervals = len(settings.volume_curve)
    slope = _impact_slope(quantity, intervals, liquidity, settings)
    if liquidity.volatility == 0:
        raise ValueError("Almgren-Chriss needs a known volatility")
    if slope == 0:
        # Without impact nothing speaks against trading at once.
        return (1.0,) + (0.0,) * (intervals - 1)
    risk = settings.risk_aversion * _interval_volatility(intervals, liquidity) ** 2
    # The paper's 2 * (cosh(kappa) - 1) = risk / slope, in a form that is exact for small numbers.
    kappa = 2 * math.asinh(math.sqrt(risk / slope) / 2)
    # Its trades are proportional to cosh(kappa * (time left)), time left measured from the middle
    # of the interval. Divided by the first one, no number can overflow.
    left = [kappa * (intervals - index - 0.5) for index in range(intervals)]
    sizes = [math.exp(time - left[0]) * (1 + math.exp(-2 * time)) for time in left]
    total = math.fsum(sizes)
    return tuple(size / total for size in sizes)


def measure_schedule(
    schedule: Sequence[float], liquidity: Liquidity, settings: ExecutionEngineSettings
) -> ScheduleRisk:
    """Cost and risk of trading ``schedule[k]`` shares in interval ``k``, with linear impact.

    This is the model that Almgren-Chriss minimizes, not the costs that the broker charges. Compare
    only schedules of the same quantity and number of intervals: the impact is fitted to those.
    """

    if not schedule or not all(0 <= traded < math.inf for traded in schedule):
        raise ValueError("a schedule must have finite numbers of shares that are not negative")
    quantity, intervals = math.fsum(schedule), len(schedule)
    slope = _impact_slope(quantity, intervals, liquidity, settings)
    temporary = slope * math.fsum(traded**2 for traded in schedule)
    permanent = settings.permanent_impact * liquidity.volatility * quantity / liquidity.volume / 2
    fixed = liquidity.price * quantity * (settings.half_spread + permanent)
    # The price moves between two intervals and hits the shares that are left by then.
    left = [math.fsum(schedule[index:]) for index in range(1, intervals)]
    exposure = math.sqrt(math.fsum(shares**2 for shares in left))
    return ScheduleRisk(
        expected_cost=fixed + temporary,
        standard_deviation=_interval_volatility(intervals, liquidity) * exposure,
    )


def _interval_volatility(intervals: int, liquidity: Liquidity) -> float:
    """Dollars per share."""

    return liquidity.price * liquidity.volatility / math.sqrt(intervals)


def _impact_slope(
    quantity: float, intervals: int, liquidity: Liquidity, settings: ExecutionEngineSettings
) -> float:
    """Dollars per share, for each share traded in an interval. See the top of this file."""

    if not 0 < quantity < math.inf:
        raise ValueError("quantity must be positive")
    if liquidity.volume == 0:
        raise ValueError("the impact cannot be estimated without a known volume")
    speed = quantity / intervals
    participation = quantity / liquidity.volume
    impact = settings.temporary_impact * liquidity.volatility * math.sqrt(participation)
    return liquidity.price * impact / speed
