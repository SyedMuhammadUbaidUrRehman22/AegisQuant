"""Shared Stage 6 contract: units, objective, trading cost, leftover cash and solver scaling.

Units. One problem covers one holding period, 21 sessions by default. ``expected_returns`` are
simple returns over that period, ``covariance`` is their covariance, and both are decimals: 0.01 is
1%. Nothing is annualized: returns and variance both grow with the length of the period, so
``risk_aversion`` means the same for any length.

Objective, maximized over the weights ``w`` given the weights ``p`` held before trading:

    expected_returns' w - risk_aversion / 2 * w' covariance w - trading cost from p to w

subject to ``sum(w) = 1`` and ``0 <= w <= max_weight``.

Trading cost. Turnover is one-way, ``sum(|w - p|) / 2``: the share of the portfolio that is
replaced. That share is sold once and bought once, so the cost is ``2 * cost_per_side * turnover``.
The part of ``p`` missing to one is cash. What is bought from it is not sold first, so it counts
half in the turnover and costs one side. If nothing is held there is no ``p``, no turnover and no
cost: everything has to be bought whatever the weights are, so the cost could not change them.

Solver scaling. The solver receives the whole objective multiplied by ``OBJECTIVE_SCALE``: returns,
covariance and costs alike. One common factor cannot change the best weights; scaling only some of
the terms would. Weights and limits are never scaled.

Leftover cash. A solver meets ``sum(w) = 1`` only up to rounding. ``to_target_portfolio`` removes
the rounding and records what is left as ``cash_weight``, which is never traded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
RiskEstimate = Literal["normal", "regime"]

OBJECTIVE_SCALE = 10_000.0  # The solver works in basis points per holding period.
# The solver stops at a duality gap of ``SOLVER_TOLERANCE * max(1, |scaled objective|)``. A solve
# leaves traces near 1e-10 in assets it does not want. At a tolerance of that size, Clarabel 0.11.1
# often gave up on the next rebalance; at 1e-9 it solved all of 49,000 trials on real prices.
SOLVER_TOLERANCE = 1e-9
MAX_CASH_WEIGHT = 1e-6

# An expected return further from zero than this many standard deviations, or than ``risk_aversion``
# if that is higher, means mixed units. Returns implied by a portfolio grow with risk aversion.
_MAX_RETURN_TO_VOLATILITY = 5.0
_SUM_TOLERANCE = 1e-12


class OptimizationError(RuntimeError):
    """There is no acceptable answer. Nothing may be stored, so the last portfolio stays current."""


@dataclass(frozen=True, eq=False)
class PortfolioProblem:
    """One optimization, with arrays in ``instrument_ids`` order.

    ``previous_weights`` are the holdings before trading, or None if nothing is held. They may
    exceed ``max_weight``, because prices move between rebalances, and they sum to less than one if
    there is cash.
    """

    instrument_ids: tuple[int, ...]
    expected_returns: FloatArray
    covariance: FloatArray
    risk_aversion: float
    max_weight: float
    cost_per_side: float
    previous_weights: FloatArray | None = None

    def __post_init__(self) -> None:
        count = len(self.instrument_ids)
        if count == 0 or len(set(self.instrument_ids)) != count:
            raise ValueError("instrument_ids must be nonempty and unique")
        if self.expected_returns.shape != (count,) or self.covariance.shape != (count, count):
            raise ValueError("expected_returns and covariance must match instrument_ids")
        if not (
            np.all(np.isfinite(self.expected_returns)) and np.all(np.isfinite(self.covariance))
        ):
            raise ValueError("expected_returns and covariance must be finite")
        if not np.allclose(self.covariance, self.covariance.T, rtol=1e-10, atol=0.0):
            raise ValueError("covariance must be symmetric")
        variance = np.diag(self.covariance)
        smallest = float(np.linalg.eigvalsh(self.covariance)[0])
        if np.any(variance <= 0) or smallest < -1e-10 * float(variance.max()):
            raise ValueError("covariance must be positive semidefinite with positive variances")
        volatility = np.sqrt(variance)
        largest_return = max(_MAX_RETURN_TO_VOLATILITY, self.risk_aversion) * volatility
        # The first test catches percent in both inputs, the second percent in the returns only.
        if np.median(volatility) >= 1 or np.any(np.abs(self.expected_returns) > largest_return):
            raise ValueError("expected_returns and covariance must both be decimals, not percent")
        if not (math.isfinite(self.risk_aversion) and self.risk_aversion > 0):
            raise ValueError("risk_aversion must be finite and positive")
        if not 0 <= self.cost_per_side < 1:
            raise ValueError("cost_per_side must be a decimal between 0 and 1")
        if not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must be above 0 and at most 1")
        if self.max_weight * count < 1 - _SUM_TOLERANCE:
            raise ValueError(
                f"max_weight {self.max_weight:g} cannot reach 100% with {count} assets"
            )
        if self.previous_weights is not None:
            previous = self.previous_weights
            if previous.shape != (count,) or not np.all(np.isfinite(previous)):
                raise ValueError("previous_weights must be finite and match instrument_ids")
            if np.any(previous < 0) or math.fsum(previous) > 1 + MAX_CASH_WEIGHT:
                raise ValueError("previous_weights must be nonnegative and sum to at most one")


@dataclass(frozen=True, eq=False)
class TargetPortfolio:
    """Weights to hold for the next period, in ``instrument_ids`` order.

    ``weights`` and ``cash_weight`` sum to one. ``turnover`` is one-way, and None if nothing was
    held before.
    """

    instrument_ids: tuple[int, ...]
    weights: FloatArray
    cash_weight: float
    turnover: float | None

    def __post_init__(self) -> None:
        if self.weights.shape != (len(self.instrument_ids),) or not np.all(self.weights >= 0):
            raise ValueError("weights must be nonnegative and match instrument_ids")
        if not 0 <= self.cash_weight <= MAX_CASH_WEIGHT:
            raise ValueError(f"cash_weight must be between 0 and {MAX_CASH_WEIGHT:g}")
        if abs(math.fsum((*self.weights, self.cash_weight)) - 1) > _SUM_TOLERANCE:
            raise ValueError("weights and cash_weight must sum to one")
        if self.turnover is not None and not 0 <= self.turnover <= 1:
            raise ValueError("turnover must be between 0 and 1")


@dataclass(frozen=True)
class RegimeStatus:
    """How regimes entered the risk estimate, so that Stage 7 can judge a run.

    - Regimes used: no ``fallback_reason`` and ``signal_age_sessions`` is 0.
    - Regimes requested but unusable: ``fallback_reason`` says why.
    - Regimes switched off: reason and ages are None.

    ``signal_age_sessions`` counts the sessions since the latest regime probability.
    ``model_age_sessions`` counts the sessions since the model behind it was trained, 1 to 63 with
    Stage 3's quarterly refits. A higher model age with a current signal means that a refit failed
    and the old model still serves. Both ages are None when there is no regime history.

    ``risk_estimate`` names the covariance that was optimized: ``regime`` if usable regimes showed
    more risk than normal, otherwise ``normal``.
    """

    fallback_reason: str | None = None
    signal_age_sessions: int | None = None
    model_age_sessions: int | None = None
    risk_estimate: RiskEstimate = "normal"

    def __post_init__(self) -> None:
        if self.fallback_reason is not None and not self.fallback_reason.strip():
            raise ValueError("fallback_reason must not be blank")
        if self.risk_estimate == "regime" and not self.used:
            raise ValueError("only usable regimes can supply the risk estimate")
        signal, model = self.signal_age_sessions, self.model_age_sessions
        if (signal is None) != (model is None):
            raise ValueError("regime ages must be given together")
        if signal is None or model is None:
            return
        if signal < 0 or model <= signal:
            raise ValueError("a regime model must be trained before its latest probability")
        if self.fallback_reason is None and signal != 0:
            raise ValueError("an old regime signal needs a fallback_reason")

    @property
    def used(self) -> bool:
        return self.fallback_reason is None and self.signal_age_sessions is not None


def drift_weights(weights: FloatArray, log_returns: FloatArray) -> FloatArray:
    """Shares after prices moved and nothing was traded, for ``(sessions, instruments)`` returns.

    The result sums to one. Leftover cash is rounding, so it is spread over the holdings.
    """

    value = weights * np.exp(log_returns.sum(axis=0))
    return np.asarray(value / value.sum(), dtype=np.float64)


def one_way_turnover(weights: FloatArray, previous: FloatArray) -> float:
    """Share of the portfolio that is replaced: half the sum of absolute weight changes.

    What is bought from cash counts half, because nothing is sold for it.
    """

    return float(np.abs(weights - previous).sum() / 2.0)


def trading_cost(turnover: float, cost_per_side: float) -> float:
    """Cost of a one-way turnover as a share of portfolio value: one sale plus one purchase.

    It is ``cost_per_side`` for every dollar that is bought or sold, also if ``turnover`` includes
    purchases from cash.
    """

    return 2.0 * cost_per_side * turnover


def to_target_portfolio(problem: PortfolioProblem, solver_weights: FloatArray) -> TargetPortfolio:
    """Remove rounding from the solver's weights and record the remainder as cash.

    Weights are clipped to ``[0, max_weight]``. If they then sum to more than one they are divided
    by their sum, which cannot push any of them above the limit. Anything further off than
    ``MAX_CASH_WEIGHT`` is not rounding and raises ``OptimizationError``.
    """

    if solver_weights.shape != (len(problem.instrument_ids),):
        raise ValueError("solver_weights must match instrument_ids")
    if not np.all(np.isfinite(solver_weights)):
        raise OptimizationError("the solver returned weights that are not finite")
    violation = max(
        -float(solver_weights.min()),
        float(solver_weights.max()) - problem.max_weight,
        abs(math.fsum(solver_weights) - 1),
    )
    weights = np.clip(solver_weights, 0.0, problem.max_weight)
    total = math.fsum(weights)
    if total > 1:
        weights = weights / total
    cash_weight = max(0.0, 1.0 - math.fsum(weights))
    if max(violation, cash_weight) > MAX_CASH_WEIGHT:
        raise OptimizationError(
            f"the solver's weights break a limit by {max(violation, cash_weight):.3g}, "
            f"more than the {MAX_CASH_WEIGHT:g} allowed for rounding"
        )
    previous = problem.previous_weights
    return TargetPortfolio(
        instrument_ids=problem.instrument_ids,
        weights=weights,
        cash_weight=cash_weight,
        turnover=None if previous is None else one_way_turnover(weights, previous),
    )
