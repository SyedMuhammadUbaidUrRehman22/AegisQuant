"""VaR and CVaR of given weights by the four methods of ``risk_engine.contracts``.

The two historical methods start from ``portfolio_returns``: what the weights would have returned on
each past session. They cover the next session only. The other two also cover longer horizons, for
information. All expect weights, returns and covariance in the same instrument order.
"""

from __future__ import annotations

import math
from itertools import accumulate
from statistics import NormalDist

import numpy as np

from monte_carlo.contracts import FloatArray, ScenarioSet
from risk_engine.contracts import RiskMeasure

# In floating point, 1 - 0.9 is a little less than 0.1. config/settings.py allows for the same.
_ROUNDING = 1e-9


def portfolio_returns(weights: FloatArray, log_returns: FloatArray) -> FloatArray:
    """Simple return of the portfolio for each row of ``log_returns``, one column per instrument."""

    return np.asarray(np.expm1(log_returns) @ weights, dtype=np.float64)


def rescaled_returns(returns: FloatArray, *, decay: float, start_sessions: int) -> FloatArray:
    """Past returns, rescaled to the volatility expected for the next session.

    The expected variance starts as the average of the first ``start_sessions`` squared returns.
    After each later session it keeps ``decay`` of its value and takes the rest from the squared
    return of that session. Every later return is divided by the volatility that was expected for
    its own session and multiplied by the one expected for the next session. The first
    ``start_sessions`` returns are not used otherwise.
    """

    squares = (returns**2).tolist()
    start = sum(squares[:start_sessions]) / start_sessions
    if not start > 0:
        raise ValueError(
            f"the portfolio did not move in the first {start_sessions} sessions, so its volatility "
            "is unknown"
        )
    expected = np.array(
        list(
            accumulate(
                squares[start_sessions:],
                lambda variance, square: decay * variance + (1.0 - decay) * square,
                initial=start,
            )
        )
    )
    # One entry per later session, made before that session, and a last one for the next session.
    scaled = returns[start_sessions:] * np.sqrt(expected[-1] / expected[:-1])
    return np.asarray(scaled, dtype=np.float64)


def scaled_historical_measure(
    returns: FloatArray, confidence: float, *, decay: float, start_sessions: int
) -> RiskMeasure:
    """The deciding measure: the tail of ``rescaled_returns``."""

    scaled = rescaled_returns(returns, decay=decay, start_sessions=start_sessions)
    return RiskMeasure("scaled_historical", 1, *var_and_cvar(scaled, confidence))


def historical_measure(returns: FloatArray, confidence: float) -> RiskMeasure:
    """Past returns as they were. Slow to react, because every session counts the same."""

    return RiskMeasure("historical", 1, *var_and_cvar(returns, confidence))


def parametric_measure(
    weights: FloatArray, covariance: FloatArray, confidence: float, *, horizon_sessions: int
) -> RiskMeasure:
    """Gaussian returns with a mean of zero.

    ``covariance`` is that of simple returns over the whole ``horizon_sessions``, as in Stage 6's
    problem.
    """

    deviation = math.sqrt(float(weights @ covariance @ weights))
    quantile = NormalDist().inv_cdf(confidence)
    # The mean of a standard normal variable beyond its quantile is density / probability.
    beyond = NormalDist().pdf(quantile) / (1.0 - confidence)
    return RiskMeasure(
        "parametric", horizon_sessions, var=quantile * deviation, cvar=beyond * deviation
    )


def monte_carlo_measure(
    weights: FloatArray, scenarios: ScenarioSet, confidence: float, *, horizon_sessions: int
) -> RiskMeasure:
    """Stage 5's scenarios. The weights are bought at the start and then move with prices."""

    if not 1 <= horizon_sessions <= scenarios.config.n_steps:
        raise ValueError(
            f"the scenarios cover 1 to {scenarios.config.n_steps} sessions, not {horizon_sessions}"
        )
    total = scenarios.log_returns[:, :horizon_sessions].sum(axis=1)
    returns = portfolio_returns(weights, total)
    return RiskMeasure("monte_carlo", horizon_sessions, *var_and_cvar(returns, confidence))


def tail_size(count: int, confidence: float) -> int:
    """``k`` of the contract: VaR is the ``k``-th largest of ``count`` equally likely losses."""

    size = math.floor((1.0 - confidence) * (count + 1) + _ROUNDING)
    if size < 1:
        raise ValueError(f"{count} returns are too few for a VaR at {confidence:g}")
    return size


def var_and_cvar(returns: FloatArray, confidence: float) -> tuple[float, float]:
    """Both losses among equally likely ``returns``, see ``risk_engine.contracts``."""

    worst = np.sort(returns)[: tail_size(len(returns), confidence)]
    return -float(worst[-1]), -float(worst.mean())
