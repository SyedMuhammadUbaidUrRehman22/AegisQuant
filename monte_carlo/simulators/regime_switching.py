"""Markov regime-switching Gaussian log returns."""

from __future__ import annotations

import numpy as np

from monte_carlo.contracts import (
    FloatArray,
    IntArray,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.simulators._engine import (
    SHOCK_STREAM,
    STATE_STREAM,
    covariance_factor,
    drawn_paths,
    path_chunks,
    random_stream,
)


def chain_probabilities(parameters: RegimeParameters) -> tuple[FloatArray, FloatArray]:
    """Return the first simulated session's state distribution and the transition matrix.

    The contract accepts sums within floating-point tolerance of one; both results are normalized
    so that the simulator and the analytic moments use the same chain.
    """

    transition = parameters.transition / parameters.transition.sum(axis=1, keepdims=True)
    first = (parameters.initial / parameters.initial.sum()) @ transition
    return first / first.sum(), transition


def _cumulative(probabilities: FloatArray) -> FloatArray:
    cumulative = np.cumsum(probabilities, axis=-1)
    return np.asarray(cumulative / cumulative[..., -1:], dtype=np.float64)


def _draw_states(uniforms: FloatArray, first: FloatArray, transition: FloatArray) -> IntArray:
    """Inverse-CDF state paths, shape ``(paths, steps)``. Zero-probability moves never occur."""

    first_cumulative = _cumulative(first)
    move_cumulative = _cumulative(transition)
    states = np.empty(uniforms.shape, dtype=np.int64)
    states[:, 0] = np.searchsorted(first_cumulative, uniforms[:, 0], side="right")
    for step in range(1, uniforms.shape[1]):
        thresholds = move_cumulative[states[:, step - 1]]
        states[:, step] = np.count_nonzero(thresholds <= uniforms[:, step, None], axis=1)
    return states


def simulate_regime_switching(
    parameters: RegimeParameters, config: SimulationConfig
) -> ScenarioSet:
    """Simulate state paths from the Markov chain, then returns from each session's state.

    The first session's state is drawn from ``initial @ transition``, later ones from the previous
    state's transition row.

    Antithetic partners share one state path and negate the Gaussian shocks. Each partner's states
    come from the chain, and given the states ``-z`` has the law of ``z``, so both marginal laws are
    exact. Reflecting the state uniforms (``1 - u``) would also be valid, but partners would then
    sit in regimes with different volatility, so their shocks would no longer cancel. The
    consequence of sharing is that uncertainty about which regimes occur is not reduced:
    ``n_paths`` antithetic paths contain only ``n_paths / 2`` independent state paths.
    """

    assets = len(parameters.instrument_ids)
    drawn = drawn_paths(config)
    first, transition = chain_probabilities(parameters)
    means = np.stack([regime.log_mean for regime in parameters.regimes])
    factors = [covariance_factor(regime.covariance) for regime in parameters.regimes]
    shocks = random_stream(config.seed, SHOCK_STREAM)
    uniforms = random_stream(config.seed, STATE_STREAM)
    log_returns = np.empty((config.n_paths, config.n_steps, assets), dtype=np.float64)
    regimes = np.empty((config.n_paths, config.n_steps), dtype=np.int64)

    for chunk in path_chunks(drawn, config.n_steps * assets):
        paths = chunk.stop - chunk.start
        states = _draw_states(uniforms.random((paths, config.n_steps)), first, transition)
        normals = shocks.standard_normal((paths * config.n_steps, assets))
        block = log_returns[chunk]
        flat_block = block.reshape(-1, assets)
        flat_states = states.reshape(-1)
        for state, factor in enumerate(factors):
            sessions = np.flatnonzero(flat_states == state)
            flat_block[sessions] = normals[sessions] @ factor.T
        session_means = means[states]
        regimes[chunk] = states
        if config.antithetic:
            partner = slice(chunk.start + drawn, chunk.stop + drawn)
            np.subtract(session_means, block, out=log_returns[partner])
            regimes[partner] = states
        block += session_means

    return ScenarioSet(parameters.instrument_ids, log_returns, config, regimes)
