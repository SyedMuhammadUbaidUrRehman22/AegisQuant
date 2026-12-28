"""Turn Stage 5's risk estimate into the optimization problem for the next holding period.

Risk. Stage 5 describes daily log returns; the contract needs simple returns over the whole period.
With zero expected simple returns, ``exp(C) - 1`` is the covariance of simple returns when ``C`` is
that of the summed log returns. It is exact for a single regime and a close approximation for
several.

Expected returns. ``equal_weight`` uses the returns under which equal weight is the best portfolio
at normal risk: the regime-free covariance and the normal risk aversion. Regimes never change the
expected returns.

Regimes. They can only raise risk, see ``at_least_normal``. By default the portfolio therefore moves
away from equal weight when regimes show more risk than normal. When they no longer do, it moves
back as far as that is worth the trading cost.
"""

from __future__ import annotations

import numpy as np

from config.settings import PortfolioOptimizationSettings
from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeCalibration,
    RegimeUnavailable,
    horizon_covariance,
)
from monte_carlo.contracts import MarketParameters, RegimeParameters
from portfolio_optimization.contracts import (
    FloatArray,
    PortfolioProblem,
    RegimeStatus,
    RiskEstimate,
)


def build_problem(
    calibrated: CalibratedMarket,
    settings: PortfolioOptimizationSettings,
    previous_weights: FloatArray | None,
) -> tuple[PortfolioProblem, RegimeStatus]:
    """The problem to solve at ``calibrated.panel.as_of``, and how regimes entered it.

    ``previous_weights`` are the current holdings in the calibration's instrument order. Unusable
    regimes leave normal risk in place, and the status says why.
    """

    if calibrated.config["drift_policy"] != "zero":
        raise ValueError("portfolio risk needs a calibration with zero drift")
    effect, regimes = settings.regime_effect, calibrated.regimes
    if effect == "none":
        regimes = None
    elif regimes is None:
        raise ValueError(f"regime_effect {effect!r} needs a calibration with regimes")

    normal = simple_covariance(calibrated.market.parameters, settings.holding_sessions)
    covariance, risk_aversion = normal, settings.risk_aversion
    if isinstance(regimes, RegimeCalibration):
        if effect in ("covariance", "both"):
            current = simple_covariance(regimes.parameters, settings.holding_sessions)
            covariance = at_least_normal(current, normal)
        if effect in ("risk_aversion", "both"):
            stressed = _stressed_probability(regimes.parameters)
            risk_aversion *= 1.0 + (settings.stressed_risk_multiplier - 1.0) * stressed
    problem = PortfolioProblem(
        instrument_ids=calibrated.panel.instrument_ids,
        expected_returns=_expected_returns(calibrated, settings, normal),
        covariance=covariance,
        risk_aversion=risk_aversion,
        max_weight=settings.max_weight,
        cost_per_side=settings.cost_per_side,
        previous_weights=previous_weights,
    )
    if regimes is None:
        return problem, RegimeStatus()
    estimate: RiskEstimate = "normal" if covariance is normal else "regime"
    return problem, _regime_status(calibrated, regimes, estimate)


def at_least_normal(current: FloatArray, normal: FloatArray) -> FloatArray:
    """The covariance ``current``, or ``normal`` if equal weight is less volatile under ``current``.

    Expected returns stay the same when risk falls. A calm estimate would therefore make riskier
    assets look like a bargain, and the portfolio would take more risk than equal weight.
    """

    # The sum of all entries is proportional to the variance of equal weight.
    return current if current.sum() > normal.sum() else normal


def simple_covariance(parameters: MarketParameters | RegimeParameters, sessions: int) -> FloatArray:
    """Covariance of simple returns over the next ``sessions``, see "Risk" above."""

    return np.asarray(np.expm1(horizon_covariance(parameters, sessions)), dtype=np.float64)


def _expected_returns(
    calibrated: CalibratedMarket, settings: PortfolioOptimizationSettings, normal: FloatArray
) -> FloatArray:
    count = len(normal)
    if settings.expected_returns == "zero":
        return np.zeros(count)
    if settings.expected_returns == "equal_weight":
        implied = settings.risk_aversion * normal @ np.full(count, 1.0 / count)
        return np.asarray(implied, dtype=np.float64)
    market = calibrated.market
    daily = market.sample_log_mean + np.diag(market.parameters.covariance) / 2.0
    return np.asarray(np.expm1(settings.holding_sessions * daily), dtype=np.float64)


def _stressed_probability(parameters: RegimeParameters) -> float:
    """Probability, on the last session, of the regime in which equal weight is most volatile."""

    variances = [item.covariance.sum() for item in parameters.regimes]
    return float(parameters.initial[int(np.argmax(variances))])


def _regime_status(
    calibrated: CalibratedMarket,
    regimes: RegimeCalibration | RegimeUnavailable,
    risk_estimate: RiskEstimate,
) -> RegimeStatus:
    """Ages count sessions of the calibration window, so they cannot exceed its length."""

    sessions, trained = calibrated.panel.sessions, regimes.trained_through
    latest = sessions[-1] if isinstance(regimes, RegimeCalibration) else regimes.latest_probability
    if latest is None or trained is None:
        return RegimeStatus(calibrated.fallback_reason)
    return RegimeStatus(
        calibrated.fallback_reason,
        signal_age_sessions=sum(session > latest for session in sessions),
        model_age_sessions=sum(session > trained for session in sessions),
        risk_estimate=risk_estimate,
    )
