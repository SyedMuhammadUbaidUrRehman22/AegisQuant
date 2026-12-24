"""Correlated multi-asset geometric Brownian motion."""

from __future__ import annotations

import numpy as np

from monte_carlo.contracts import MarketParameters, ScenarioSet, SimulationConfig
from monte_carlo.simulators._engine import (
    SHOCK_STREAM,
    covariance_factor,
    drawn_paths,
    path_chunks,
    random_stream,
)


def simulate_gbm(parameters: MarketParameters, config: SimulationConfig) -> ScenarioSet:
    """Simulate independent sessions of ``N(log_mean, covariance)`` log returns.

    The discretization is exact: GBM log increments are Gaussian, so there is no time-step error.
    An antithetic partner uses the negated shocks, ``log_mean - F z`` instead of ``log_mean + F z``.
    Because ``-z`` has the same law as ``z``, every path keeps the exact GBM law.
    """

    assets = len(parameters.instrument_ids)
    drawn = drawn_paths(config)
    factor = covariance_factor(parameters.covariance)
    shocks = random_stream(config.seed, SHOCK_STREAM)
    log_returns = np.empty((config.n_paths, config.n_steps, assets), dtype=np.float64)

    for chunk in path_chunks(drawn, config.n_steps * assets):
        normals = shocks.standard_normal(((chunk.stop - chunk.start) * config.n_steps, assets))
        block = log_returns[chunk]
        np.matmul(normals, factor.T, out=block.reshape(-1, assets))
        if config.antithetic:
            partner = log_returns[chunk.start + drawn : chunk.stop + drawn]
            np.subtract(parameters.log_mean, block, out=partner)
        block += parameters.log_mean

    return ScenarioSet(parameters.instrument_ids, log_returns, config)
