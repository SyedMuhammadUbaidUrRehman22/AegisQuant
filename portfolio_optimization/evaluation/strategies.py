"""The seven strategies of the evaluation protocol, with its locked numbers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from config.settings import PortfolioOptimizationSettings
from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeCalibration,
    estimate_ewma_parameters,
)
from portfolio_optimization.contracts import FloatArray, PortfolioProblem
from portfolio_optimization.estimates import at_least_normal, build_problem, simple_covariance
from portfolio_optimization.evaluation import protocol

_REGIME = PortfolioOptimizationSettings(
    expected_returns="equal_weight",
    regime_effect="covariance",
    stressed_risk_multiplier=protocol.STRESSED_RISK_MULTIPLIER,
    risk_aversion=protocol.RISK_AVERSION,
    max_weight=protocol.MAX_WEIGHT,
    cost_per_side=protocol.COST_PER_SIDE,
    holding_sessions=protocol.HOLDING_SESSIONS,
)
_REGIME_FREE = _REGIME.model_copy(update={"regime_effect": "none"})

# The strategies that the optimizer solves. ``strategy_inputs`` gives ``ewma`` its own covariance.
OPTIMIZED = {
    "regime": _REGIME,
    "ewma": _REGIME_FREE,
    "regime_risk_aversion": _REGIME.model_copy(update={"regime_effect": "risk_aversion"}),
    "minimum_variance": _REGIME_FREE.model_copy(update={"expected_returns": "zero"}),
    "historical_returns": _REGIME_FREE.model_copy(update={"expected_returns": "historical"}),
}


@dataclass(frozen=True, eq=False)
class StrategyInputs:
    """What the strategies know on one date.

    ``problems`` are those of the optimized strategies, still without current holdings. ``targets``
    are the weights of the other two strategies. ``normal_covariance`` is the regime-free one.
    """

    problems: dict[str, PortfolioProblem]
    targets: dict[str, FloatArray]
    normal_covariance: FloatArray
    regimes_used: bool

    def at_normal_risk(self, name: str) -> bool:
        """Whether an optimized strategy uses the regime-free covariance on this date."""

        return np.array_equal(self.problems[name].covariance, self.normal_covariance)


def strategy_inputs(calibrated: CalibratedMarket) -> StrategyInputs:
    """Turn the risk estimate for one date into every strategy's problem or weights."""

    problems = {
        name: build_problem(calibrated, settings, None)[0] for name, settings in OPTIMIZED.items()
    }
    normal = problems["ewma"].covariance
    recent = estimate_ewma_parameters(calibrated.panel, protocol.EWMA_DECAY).parameters
    problems["ewma"] = replace(
        problems["ewma"],
        covariance=at_least_normal(simple_covariance(recent, protocol.HOLDING_SESSIONS), normal),
    )
    count = len(normal)
    return StrategyInputs(
        problems=problems,
        targets={
            "equal_weight": np.full(count, 1.0 / count),
            "inverse_volatility": inverse_volatility_weights(
                np.sqrt(np.diag(normal)), protocol.MAX_WEIGHT
            ),
        },
        normal_covariance=normal,
        regimes_used=isinstance(calibrated.regimes, RegimeCalibration),
    )


def inverse_volatility_weights(volatility: FloatArray, max_weight: float) -> FloatArray:
    """Weights proportional to 1 / volatility, none above ``max_weight``.

    What the limit takes away is shared among the other assets in proportion, until all fit.
    """

    share = 1.0 / volatility
    limited = np.zeros(len(share), dtype=bool)
    while True:
        rest = 1.0 - max_weight * limited.sum()
        weights = np.where(limited, max_weight, rest * share / share[~limited].sum())
        above = weights > max_weight
        if not above.any():
            return weights
        limited |= above
