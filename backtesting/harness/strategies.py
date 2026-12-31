"""The strategies of Stage 6, and ``forecast``, which Stage 9 adds to them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from monte_carlo.calibration import CalibratedMarket
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.estimates import at_least_normal, simple_covariance
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation import strategies
from portfolio_optimization.evaluation.strategies import StrategyInputs


def strategy_inputs(
    calibrated: CalibratedMarket, daily_variances: Mapping[int, float] | None
) -> StrategyInputs:
    """Stage 6's inputs for one date, with the problem of ``forecast`` added.

    ``forecast`` is ``ewma`` with another covariance. ``daily_variances`` are the forecast variances
    of a daily return by instrument id. If they are None, it uses normal risk.
    """

    inputs = strategies.strategy_inputs(calibrated)
    covariance = inputs.normal_covariance
    if daily_variances is not None:
        covariance = at_least_normal(_with_variances(calibrated, daily_variances), covariance)
    problem = replace(inputs.problems["ewma"], covariance=covariance)
    return replace(inputs, problems={**inputs.problems, "forecast": problem})


def _with_variances(
    calibrated: CalibratedMarket, daily_variances: Mapping[int, float]
) -> FloatArray:
    """The regime-free covariance over the holding period, with other variances."""

    market = calibrated.market.parameters
    variances = np.array([daily_variances[item] for item in market.instrument_ids])
    scale = np.sqrt(variances / np.diag(market.covariance))
    current = replace(
        market,
        log_mean=-variances / 2.0,
        covariance=market.covariance * np.outer(scale, scale),
    )
    return simple_covariance(current, stage_6.HOLDING_SESSIONS)
