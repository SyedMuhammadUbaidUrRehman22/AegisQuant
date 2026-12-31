"""Predeclared Stage 9 evaluation numbers, fixed before any walk-forward run on real prices.

``docs/stage_9_evaluation_protocol.md`` explains them. The data, the decision dates, the measured
returns and the bootstrap are those of Stages 6 and 7, and are locked in their protocols.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from backtesting.contracts import Step
from risk_engine.evaluation import protocol as stage_7

DATA_HASH_PREFIX = stage_7.DATA_HASH_PREFIX
# The run uses the shipped settings of every stage. This is their ``contracts.settings_hash``.
SETTINGS_SHA256 = "fffa43487506f12600133e560892acd339414f169f0d3aac906fe1e85e915be0"

# The first is the default strategy, which makes the run on the database. The second is new. The
# others are those of Stage 6, for comparison.
STRATEGIES = (
    "regime",
    "forecast",
    "ewma",
    "regime_risk_aversion",
    "minimum_variance",
    "historical_returns",
    "equal_weight",
    "inverse_volatility",
)
# Before this decision date, no forecast model has a finished test year behind it.
FIRST_FORECAST_DECISION = date(2016, 5, 5)

# The leakage tests: all prices after this decision date are changed, and one leak at a time is
# built into each of these steps.
CHANGED_AFTER = date(2020, 3, 9)
PLANTED_LEAKS: tuple[Step, ...] = ("features", "regimes", "forecasts", "portfolio")

# The shuffle test. The signal is the probability of the volatile regime on every session from the
# first decision date to the last.
SIGNAL_SESSIONS = 3466
SHIFTS = 1000
CLOSEST_SHIFT = 252
SIGNIFICANCE = 0.05
# If more shifted runs than this do at least as well as the real one, nothing was found.
MOST_AS_GOOD = 49


@dataclass(frozen=True)
class MadeUpRegime:
    """One regime of the made-up markets. Volatilities and returns are per year."""

    average_sessions: int
    stock_return: float
    bond_return: float
    stock_volatility: float
    bond_volatility: float
    correlation_of_stocks: float
    correlation_of_bonds: float
    correlation_between: float


# The check of the shuffle test itself, on made-up markets with the dates of the real one.
CALM = MadeUpRegime(
    average_sessions=125,
    stock_return=0.22,
    bond_return=0.03,
    stock_volatility=0.14,
    bond_volatility=0.06,
    correlation_of_stocks=0.70,
    correlation_of_bonds=0.70,
    correlation_between=-0.15,
)
VOLATILE = MadeUpRegime(
    average_sessions=40,
    stock_return=-0.40,
    bond_return=0.03,
    stock_volatility=0.34,
    bond_volatility=0.08,
    correlation_of_stocks=0.85,
    correlation_of_bonds=0.70,
    correlation_between=-0.25,
)
STOCKS, BONDS = 12, 8
# So many markets with their own signal, and as many with the signal of another market.
MARKETS = 20
SHIFTS_PER_MARKET = 19
FEWEST_FOUND = 12
MOST_FOUND_BY_CHANCE = 4


def signal_shifts(count: int) -> tuple[int, ...]:
    """``count`` different shifts in sessions, spread evenly over all that are allowed.

    The signal is a circle: after its last session comes the first one. A shift is allowed if it is
    at least ``CLOSEST_SHIFT`` sessions long in both directions, so that no shifted signal is nearly
    the real one.
    """

    longest = SIGNAL_SESSIONS - CLOSEST_SHIFT
    if not 2 <= count <= longest - CLOSEST_SHIFT + 1:
        raise ValueError(f"there are no {count} different shifts to spread")
    return tuple(
        CLOSEST_SHIFT + (longest - CLOSEST_SHIFT) * item // (count - 1) for item in range(count)
    )
