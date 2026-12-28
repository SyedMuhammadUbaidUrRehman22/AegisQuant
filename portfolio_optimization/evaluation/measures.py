"""The protocol's measures, and its one test: the difference between two Sharpe ratios."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol

SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class Measures:
    """One strategy over some consecutive sessions, after costs. Everything is a decimal.

    ``total_return``, ``turnover`` and ``cost`` cover the whole time. ``annual_return`` is
    compounded, and ``volatility`` and ``sharpe_ratio`` are annualized. ``worst_drawdown`` is the
    largest fall from an earlier peak: -0.2 is a loss of 20%.
    """

    sessions: int
    total_return: float
    annual_return: float
    volatility: float
    sharpe_ratio: float
    worst_drawdown: float
    turnover: float
    cost: float


def measure(
    returns: FloatArray, cash: FloatArray, turnover: FloatArray, cost: FloatArray
) -> Measures:
    """Measures of one strategy; ``cash`` holds the daily returns of the cash stand-in."""

    count = len(returns)
    value = np.append(1.0, np.cumprod(1.0 + returns))
    return Measures(
        sessions=count,
        total_return=float(value[-1] - 1.0),
        annual_return=float(value[-1] ** (SESSIONS_PER_YEAR / count) - 1.0),
        volatility=float(returns.std(ddof=1) * math.sqrt(SESSIONS_PER_YEAR)),
        sharpe_ratio=sharpe_ratio(returns - cash),
        worst_drawdown=float((value / np.maximum.accumulate(value) - 1.0).min()),
        turnover=float(turnover.sum()),
        cost=float(cost.sum()),
    )


def sharpe_ratio(excess: FloatArray) -> float:
    """Annualized Sharpe ratio of daily returns above cash."""

    return float(excess.mean() / excess.std(ddof=1) * math.sqrt(SESSIONS_PER_YEAR))


@dataclass(frozen=True)
class SharpeTest:
    """Sharpe ratio of ``regime`` minus that of ``ewma``, with its interval."""

    difference: float
    low: float
    high: float

    @property
    def conclusion(self) -> str:
        if self.low > 0:
            return "Regimes helped"
        if self.high < 0:
            return "Regimes hurt"
        return "No clear difference"


def compare_sharpe_ratios(regime: FloatArray, ewma: FloatArray) -> SharpeTest:
    """The protocol's circular block bootstrap, on daily returns above cash.

    Each resample draws the same blocks of consecutive sessions for both strategies, so what they
    have in common cancels out. A block that reaches the end continues at the beginning.
    """

    count = len(regime)
    blocks = -(-count // protocol.BOOTSTRAP_BLOCK_SESSIONS)
    starts = np.random.default_rng(protocol.BOOTSTRAP_SEED).integers(
        count, size=(protocol.BOOTSTRAP_REPLICATIONS, blocks)
    )
    draws = _resampled_sharpe_ratios(regime, starts) - _resampled_sharpe_ratios(ewma, starts)
    tail = (1.0 - protocol.BOOTSTRAP_CONFIDENCE) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return SharpeTest(sharpe_ratio(regime) - sharpe_ratio(ewma), float(low), float(high))


def _resampled_sharpe_ratios(excess: FloatArray, starts: NDArray[np.int64]) -> FloatArray:
    """One Sharpe ratio per row of ``starts``, from the sums over each block."""

    block = protocol.BOOTSTRAP_BLOCK_SESSIONS
    members = (np.arange(len(excess))[:, None] + np.arange(block)) % len(excess)
    size = block * starts.shape[1]
    mean = excess[members].sum(axis=1)[starts].sum(axis=1) / size
    square = (excess**2)[members].sum(axis=1)[starts].sum(axis=1) / size
    deviation = np.sqrt((square - mean**2) * size / (size - 1))
    return np.asarray(mean / deviation * math.sqrt(SESSIONS_PER_YEAR), dtype=np.float64)
