"""The protocol's measures of one strategy, and how far to trust them.

``excess`` is always the daily return after costs minus that of cash. Ratios are per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import SESSIONS_PER_YEAR, measure, sharpe_ratio

_NORMAL = NormalDist()
# The constant of Euler and Mascheroni, for the expected best of several tries.
_EULER = 0.5772156649015329

Interval = tuple[float, float]


@dataclass(frozen=True)
class Performance:
    """One strategy over some consecutive sessions, after costs. Everything is a decimal.

    ``total_return`` covers the whole time. All else but ``worst_drawdown`` is per year, and the
    annual return is compounded. Turnover and cost are one-way shares of the account.
    """

    sessions: int
    total_return: float
    annual_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    worst_drawdown: float
    annual_turnover: float
    annual_cost: float


@dataclass(frozen=True)
class Confidence:
    """How far to trust two ratios: their 95% intervals, and the deflated Sharpe ratio.

    The latter is the confidence that the true Sharpe ratio is above ``best_by_luck``.
    """

    sharpe_ratio: Interval
    sortino_ratio: Interval
    deflated_sharpe_ratio: float


def perform(
    returns: FloatArray, cash: FloatArray, turnover: FloatArray, cost: FloatArray
) -> Performance:
    """Measures from daily figures; ``cash`` holds the returns of the cash stand-in."""

    found = measure(returns, cash, turnover, cost)
    years = found.sessions / SESSIONS_PER_YEAR
    return Performance(
        sessions=found.sessions,
        total_return=found.total_return,
        annual_return=found.annual_return,
        volatility=found.volatility,
        sharpe_ratio=found.sharpe_ratio,
        sortino_ratio=sortino_ratio(returns - cash),
        worst_drawdown=found.worst_drawdown,
        annual_turnover=found.turnover / years,
        annual_cost=found.cost / years,
    )


def sortino_ratio(excess: FloatArray) -> float:
    """As the Sharpe ratio, but only days below cash count as risk."""

    shortfall = math.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    return float(excess.mean() / shortfall * math.sqrt(SESSIONS_PER_YEAR))


def judge_ratios(excess: FloatArray, strategies: int) -> Confidence:
    """The intervals, and the correction for the best of ``strategies`` that were compared."""

    sharpe, sortino = resampled_ratios(excess)
    return Confidence(
        _interval(sharpe), _interval(sortino), deflated_sharpe_ratio(excess, strategies)
    )


def resampled_ratios(excess: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Sharpe and Sortino ratios from the same draws as in Stage 6's circular block bootstrap."""

    count, block = len(excess), stage_6.BOOTSTRAP_BLOCK_SESSIONS
    starts = np.random.default_rng(stage_6.BOOTSTRAP_SEED).integers(
        count, size=(stage_6.BOOTSTRAP_REPLICATIONS, -(-count // block))
    )
    mean = _resampled_means(excess, starts)
    square = _resampled_means(excess**2, starts)
    below = _resampled_means(np.minimum(excess, 0.0) ** 2, starts)
    size = block * starts.shape[1]
    deviation = np.sqrt((square - mean**2) * size / (size - 1))
    year = math.sqrt(SESSIONS_PER_YEAR)
    return mean / deviation * year, mean / np.sqrt(below) * year


def _resampled_means(daily: FloatArray, starts: NDArray[np.int64]) -> FloatArray:
    """The mean of ``daily`` in each row of ``starts``, from the sums over each block."""

    block = stage_6.BOOTSTRAP_BLOCK_SESSIONS
    members = (np.arange(len(daily))[:, None] + np.arange(block)) % len(daily)
    sums = daily[members].sum(axis=1)[starts].sum(axis=1)
    return np.asarray(sums / (block * starts.shape[1]), dtype=np.float64)


def _interval(draws: FloatArray) -> Interval:
    tail = (1.0 - stage_6.BOOTSTRAP_CONFIDENCE) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return float(low), float(high)


def best_by_luck(strategies: int, sessions: int) -> float:
    """The Sharpe ratio that the best of several strategies without any skill is expected to have.

    Equation 1 of Bailey and Lopez de Prado (2014). They take the spread of the ratios from the
    strategies that were tried. Here it is what chance alone gives over ``sessions`` days, for
    strategies that are independent of each other. Ours are similar, so this is stricter.
    """

    most = (1.0 - _EULER) * _NORMAL.inv_cdf(1.0 - 1.0 / strategies)
    most += _EULER * _NORMAL.inv_cdf(1.0 - 1.0 / (strategies * math.e))
    return most * math.sqrt(SESSIONS_PER_YEAR / sessions)


def deflated_sharpe_ratio(excess: FloatArray, strategies: int) -> float:
    """The confidence that the true Sharpe ratio is above ``best_by_luck``."""

    spread = excess - excess.mean()
    deviation = math.sqrt(np.mean(spread**2))
    return confidence_above(
        best_by_luck(strategies, len(excess)),
        found=sharpe_ratio(excess),
        sessions=len(excess),
        skewness=float(np.mean(spread**3)) / deviation**3,
        kurtosis=float(np.mean(spread**4)) / deviation**4,
        sessions_per_year=SESSIONS_PER_YEAR,
    )


def confidence_above(
    threshold: float,
    *,
    found: float,
    sessions: int,
    skewness: float,
    kurtosis: float,
    sessions_per_year: int,
) -> float:
    """Equation 2 of the same paper. ``kurtosis`` is 3 for a normal distribution.

    Losses that are larger and more frequent than normal make the same ratio less certain.
    """

    year = math.sqrt(sessions_per_year)
    daily = found / year
    error = math.sqrt(1.0 - skewness * daily + (kurtosis - 1.0) / 4.0 * daily**2)
    return _NORMAL.cdf((daily - threshold / year) * math.sqrt(sessions - 1) / error)
