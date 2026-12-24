"""Convergence diagnostics for simulated scenarios.

All moments refer to the cumulative log return of each asset over the whole horizon. Standard errors
treat an antithetic pair as one observation, because partners are dependent. They measure sampling
error only: more paths never correct wrong input parameters.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from monte_carlo.contracts import FloatArray, MarketParameters, RegimeParameters, ScenarioSet
from monte_carlo.simulators.regime_switching import chain_probabilities

Payoff = Callable[[ScenarioSet], FloatArray]

# Variances below this fraction of the reference variance are rounding noise, i.e. zero.
_ZERO_VARIANCE = 1e-20


@dataclass(frozen=True)
class HorizonMoments:
    """Exact mean ``(assets,)`` and covariance ``(assets, assets)`` over the horizon."""

    mean: FloatArray
    covariance: FloatArray


@dataclass(frozen=True)
class SimulatedMoments:
    """Unbiased sample moments over the horizon with their standard errors."""

    mean: FloatArray
    mean_standard_error: FloatArray
    covariance: FloatArray
    covariance_standard_error: FloatArray


@dataclass(frozen=True)
class CorrelationError:
    """Simulated minus expected horizon correlation.

    Entries involving a zero-variance asset are NaN, since their correlation is undefined, and are
    left out of ``max_absolute_error``.
    """

    error: FloatArray
    standard_error: FloatArray
    max_absolute_error: float


def gbm_horizon_moments(parameters: MarketParameters, n_steps: int) -> HorizonMoments:
    """Exact GBM moments: both grow linearly because sessions are independent."""

    _require_steps(n_steps)
    return HorizonMoments(n_steps * parameters.log_mean, n_steps * parameters.covariance)


def regime_horizon_moments(parameters: RegimeParameters, n_steps: int) -> HorizonMoments:
    """Exact regime-switching moments, including the autocovariance induced by the chain.

    With ``p_t`` the state distribution at session ``t`` and ``m_t(k) = mu_k - p_t mu``::

        mean = sum_t p_t mu
        cov  = sum_t sum_k p_t(k) (Sigma_k + m_t(k) m_t(k)')
             + sum_{s<t} (C_st + C_st'),   C_st = E[m_s(state_s) m_t(state_t)']

    The last term is nonzero when regime means differ and regimes persist. It is accumulated with
    ``carried[j] = E[sum_{s<t} m_s(state_s) ; state_t = j]``, which needs one matrix product per
    session instead of a double sum over sessions.
    """

    _require_steps(n_steps)
    probabilities, transition = chain_probabilities(parameters)
    means = np.stack([regime.log_mean for regime in parameters.regimes])
    covariances = np.stack([regime.covariance for regime in parameters.regimes])
    mean = np.zeros(means.shape[1])
    covariance = np.zeros(covariances.shape[1:])
    carried = np.zeros_like(means)
    for _ in range(n_steps):
        session_mean = probabilities @ means
        centered = means - session_mean
        weighted = probabilities[:, None] * centered
        cross = carried.T @ centered
        mean += session_mean
        covariance += np.tensordot(probabilities, covariances, axes=1)
        covariance += weighted.T @ centered + cross + cross.T
        carried = transition.T @ (carried + weighted)
        probabilities = probabilities @ transition
    return HorizonMoments(mean, (covariance + covariance.T) / 2)


def simulated_moments(scenarios: ScenarioSet) -> SimulatedMoments:
    """Sample mean and covariance over the horizon, with standard errors.

    The covariance adds back the estimated variance of the sample mean. Without pairing that is the
    usual ``n - 1`` divisor; with antithetic pairs it accounts for their dependence.
    """

    totals = scenarios.log_returns.sum(axis=1)
    mean = totals.mean(axis=0)
    centered = totals - mean
    units = _independent_units(scenarios, centered)
    count = units.shape[0]
    mean_covariance = units.T @ units / (count * (count - 1))
    covariance = centered.T @ centered / totals.shape[0] + mean_covariance
    covariance_error = np.empty_like(covariance)
    for asset in range(totals.shape[1]):
        products = centered[:, asset, None] * centered
        covariance_error[asset] = _standard_error(_independent_units(scenarios, products))
    return SimulatedMoments(mean, _standard_error(units), covariance, covariance_error)


def correlation_error(scenarios: ScenarioSet, expected: HorizonMoments) -> CorrelationError:
    """Compare simulated and expected horizon correlations.

    Standard errors use the delta method: a correlation's influence value is
    ``z_i z_j - rho (z_i^2 + z_j^2) / 2`` for standardized returns ``z``.
    """

    simulated = simulated_moments(scenarios)
    variance = np.diag(expected.covariance)
    sampled_variance = np.diag(simulated.covariance)
    defined = (variance > _ZERO_VARIANCE * variance.max()) & (
        sampled_variance > _ZERO_VARIANCE * variance.max()
    )
    volatility = np.sqrt(np.where(defined, variance, np.nan))
    sampled_volatility = np.sqrt(np.where(defined, sampled_variance, np.nan))
    sampled = simulated.covariance / np.outer(sampled_volatility, sampled_volatility)
    error = sampled - expected.covariance / np.outer(volatility, volatility)

    scores = (scenarios.log_returns.sum(axis=1) - simulated.mean) / sampled_volatility
    squares = scores**2
    standard_error = np.empty_like(error)
    for asset in range(error.shape[0]):
        influence = scores[:, asset, None] * scores
        influence -= sampled[asset] * (squares[:, asset, None] + squares) / 2
        standard_error[asset] = _standard_error(_independent_units(scenarios, influence))
    largest = float(np.max(np.abs(error[np.ix_(defined, defined)]), initial=0.0))
    return CorrelationError(error, standard_error, largest)


def antithetic_variance_ratios(
    scenarios: ScenarioSet, payoffs: Mapping[str, Payoff]
) -> dict[str, float]:
    """Measure what antithetic pairing does to the variance of each payoff's sample mean.

    The ratio is the variance with ``n_paths`` independent paths divided by the variance with
    ``n_paths`` antithetic paths, ``1 / (1 + rho)`` for pair correlation ``rho``. Every path has the
    correct marginal law, so one antithetic run is enough to estimate both.

    - Above 1, pairing helps. It is infinite for payoffs linear in the shocks, such as the mean GBM
      log return, whose pair average is constant.
    - Below 1, pairing hurts. Payoffs symmetric in the shocks, such as a squared deviation from the
      mean (hence variance), give identical partner values and a ratio of 0.5: half the paths are
      wasted. Do not use antithetic paths to estimate volatility.

    Each payoff maps the scenarios to one value per path.
    """

    if not scenarios.config.antithetic:
        raise ValueError("variance ratios need antithetic scenarios")
    ratios: dict[str, float] = {}
    for name, payoff in payoffs.items():
        values = np.asarray(payoff(scenarios), dtype=np.float64)
        if values.shape != (scenarios.config.n_paths,) or not np.all(np.isfinite(values)):
            raise ValueError(f"payoff {name!r} must return one finite value per path")
        centered = values - values.mean()
        variance = float(np.mean(centered**2))
        if variance <= _ZERO_VARIANCE * float(np.mean(values**2)):
            raise ValueError(f"payoff {name!r} is constant, so its variance ratio is undefined")
        pair_variance = float(np.mean(_independent_units(scenarios, centered) ** 2))
        negligible = pair_variance <= _ZERO_VARIANCE * variance
        ratios[name] = float("inf") if negligible else variance / (2 * pair_variance)
    return ratios


def _require_steps(n_steps: int) -> None:
    if n_steps < 1:
        raise ValueError("n_steps must be positive")


def _independent_units(scenarios: ScenarioSet, values: FloatArray) -> FloatArray:
    """Average antithetic partners, leaving independent rows."""

    if scenarios.config.antithetic:
        half = scenarios.config.n_paths // 2
        values = (values[:half] + values[half:]) / 2
    if values.shape[0] < 2:
        raise ValueError("standard errors need at least two independent paths or pairs")
    return values


def _standard_error(units: FloatArray) -> FloatArray:
    return np.asarray(units.std(axis=0, ddof=1) / np.sqrt(units.shape[0]), dtype=np.float64)
