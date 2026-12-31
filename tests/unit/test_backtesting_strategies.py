"""``forecast``: the strategy ``ewma`` with forecast volatilities."""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import pytest

from backtesting.evaluation import protocol
from backtesting.harness.strategies import strategy_inputs
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.evaluation import strategies as stage_6
from tests.unit.test_portfolio_estimates import _calibrate

CALIBRATED = _calibrate()
NORMAL = CALIBRATED.market.parameters.covariance


def _variances(*factors: float) -> dict[int, float]:
    """Forecasts for the five assets, as multiples of their regime-free variances."""

    ids = CALIBRATED.panel.instrument_ids
    pairs = zip(ids, np.diag(NORMAL) * np.array(factors), strict=True)
    # The order must not matter.
    return dict(sorted(((item, float(value)) for item, value in pairs), reverse=True))


def _expected(variances: dict[int, float]) -> FloatArray:
    """The covariance of simple returns over 21 sessions, entry by entry."""

    ids = CALIBRATED.panel.instrument_ids
    result = np.empty((5, 5))
    for row, one in enumerate(ids):
        for column, other in enumerate(ids):
            correlation = NORMAL[row, column] / math.sqrt(NORMAL[row, row] * NORMAL[column, column])
            daily = correlation * math.sqrt(variances[one] * variances[other])
            result[row, column] = math.exp(21 * daily) - 1
    return result


def test_the_covariance_has_forecast_variances_and_regime_free_correlations() -> None:
    variances = _variances(4.0, 3.0, 2.0, 1.5, 0.5)
    inputs = strategy_inputs(CALIBRATED, variances)
    problem, ewma = inputs.problems["forecast"], inputs.problems["ewma"]
    np.testing.assert_allclose(problem.covariance, _expected(variances), rtol=1e-10)
    assert not inputs.at_normal_risk("forecast")
    for field in fields(problem):
        if field.name != "covariance":
            np.testing.assert_array_equal(getattr(problem, field.name), getattr(ewma, field.name))


@pytest.mark.parametrize("factors", [None, (1.0,) * 5, (0.9,) * 5, (4.0, 4.0, 0.5, 0.5, 0.5)])
def test_risk_is_at_least_normal(factors: tuple[float, ...] | None) -> None:
    """Without a forecast, and when equal weight would be no more volatile than normal.

    In the last case only the two calmest assets have a higher forecast.
    """

    variances = None if factors is None else _variances(*factors)
    inputs = strategy_inputs(CALIBRATED, variances)
    assert inputs.at_normal_risk("forecast")
    np.testing.assert_array_equal(
        inputs.problems["forecast"].covariance, inputs.problems["minimum_variance"].covariance
    )


def test_the_strategies_of_stage_6_stay_the_same() -> None:
    before = stage_6.strategy_inputs(CALIBRATED)
    after = strategy_inputs(CALIBRATED, _variances(9.0, 9.0, 9.0, 9.0, 9.0))
    assert {*after.problems, *after.targets} == set(protocol.STRATEGIES)
    for name, problem in before.problems.items():
        for field in fields(problem):
            np.testing.assert_array_equal(
                getattr(after.problems[name], field.name), getattr(problem, field.name)
            )
    for name, weights in before.targets.items():
        np.testing.assert_array_equal(after.targets[name], weights)
    np.testing.assert_array_equal(after.normal_covariance, before.normal_covariance)
    assert after.regimes_used == before.regimes_used


def test_an_asset_with_a_higher_forecast_gets_less_weight() -> None:
    def weights(*factors: float) -> FloatArray:
        problem = strategy_inputs(CALIBRATED, _variances(*factors)).problems["forecast"]
        return optimize_mean_variance(problem).weights

    calm, volatile = weights(1.1, 1.1, 1.1, 1.1, 1.1), weights(1.1, 1.1, 1.1, 1.1, 9.0)
    assert volatile[4] < calm[4] - 0.05


def test_every_instrument_needs_a_forecast() -> None:
    variances = _variances(2.0, 2.0, 2.0, 2.0, 2.0)
    del variances[3]
    with pytest.raises(KeyError):
        strategy_inputs(CALIBRATED, variances)
