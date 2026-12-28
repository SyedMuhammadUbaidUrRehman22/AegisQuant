"""Compare the VaR of each close with the loss of the next session.

Only the deciding VaR at the engine's own confidence level is tested. The other methods, the 95%
level, the periods, the clusters and CVaR are described, as the protocol says.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from monte_carlo.calibration import CalibratedMarket
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from risk_engine.contracts import Method
from risk_engine.evaluation import protocol
from risk_engine.metrics import kupiec_p_value
from risk_engine.service import measure_by_every_method, optimized_risk

# For each confidence level and method one row per close: VaR and CVaR for the next session.
Forecasts = dict[tuple[float, Method], FloatArray]


@dataclass(frozen=True)
class CoverageTest:
    """Kupiec's test: was the VaR exceeded as often as ``confidence`` says?"""

    confidence: float
    forecasts: int
    breaches: int
    expected: float
    p_value: float

    @property
    def conclusion(self) -> str:
        if self.p_value >= protocol.SIGNIFICANCE:
            return f"Consistent with {1 - self.confidence:.0%}"
        if self.breaches > self.expected:
            return "The VaR understates risk"
        return "The VaR overstates risk"


@dataclass(frozen=True)
class Coverage:
    """How one method's VaR compares with the losses. This is description, not a test.

    ``most_in_cluster`` is the largest number of breaches in ``protocol.CLUSTER_SESSIONS``
    consecutive sessions. ``breach_loss`` averages the losses of the days with a breach and
    ``breach_cvar`` the CVaR of the same days. Both are None without a breach.
    """

    breaches: int
    expected: float
    breaches_in: dict[str, int]
    most_in_cluster: int
    breach_loss: float | None
    breach_cvar: float | None


def next_losses(closes: Sequence[int], weights: FloatArray, log_returns: FloatArray) -> FloatArray:
    """What the holdings of each close lost in the next session, before costs. Gains are negative.

    ``weights`` and ``log_returns`` have one row per session, and ``closes`` are rows of both.
    """

    rows = np.asarray(closes)
    gains = (np.expm1(log_returns[rows + 1]) * weights[rows]).sum(axis=1)
    return np.asarray(-gains, dtype=np.float64)


def forecast_risk(
    closes: Sequence[int],
    weights: FloatArray,
    calibrate_on: Callable[[int], CalibratedMarket],
) -> Forecasts:
    """The risk of the weights held at each close, by every method and at both levels.

    ``calibrate_on`` gives the risk estimate at a close. The parametric and the Monte Carlo VaR use
    the one that the ``regime`` strategy would optimize with at that close.
    """

    found = defaultdict[tuple[float, Method], list[tuple[float, float]]](list)
    for session in closes:
        calibrated = calibrate_on(session)
        _, status = build_problem(calibrated, OPTIMIZED["regime"], None)
        parameters, scenarios = optimized_risk(calibrated, status.risk_estimate, protocol.SCENARIOS)
        for level in (protocol.LIMITS.confidence, protocol.SECOND_CONFIDENCE):
            settings = protocol.LIMITS.model_copy(update={"confidence": level})
            for item in measure_by_every_method(
                weights[session], calibrated.panel, parameters, scenarios, settings
            ):
                found[level, item.method].append((item.var, item.cvar))
    return {key: np.array(rows) for key, rows in found.items()}


def check_coverage(losses: FloatArray, var: FloatArray, confidence: float) -> CoverageTest:
    """Kupiec's test of one VaR per loss."""

    count, breaches = len(losses), int((losses > var).sum())
    return CoverageTest(
        confidence=confidence,
        forecasts=count,
        breaches=breaches,
        expected=count * (1.0 - confidence),
        p_value=kupiec_p_value(breaches, count, confidence),
    )


def describe_coverage(
    losses: FloatArray,
    forecast: FloatArray,
    confidence: float,
    days: Sequence[date],
    periods: Mapping[str, tuple[date, date]],
) -> Coverage:
    """The protocol's description of one method. ``days`` are the sessions of the ``losses``."""

    breached = losses > forecast[:, 0]
    count = int(breached.sum())
    so_far = np.append(0, breached.cumsum())
    cluster = min(protocol.CLUSTER_SESSIONS, len(losses))
    return Coverage(
        breaches=count,
        expected=len(losses) * (1.0 - confidence),
        breaches_in={
            name: sum(first <= day <= last for day, hit in zip(days, breached, strict=True) if hit)
            for name, (first, last) in periods.items()
        },
        most_in_cluster=int((so_far[cluster:] - so_far[:-cluster]).max()),
        breach_loss=float(losses[breached].mean()) if count else None,
        breach_cvar=float(forecast[breached, 1].mean()) if count else None,
    )
