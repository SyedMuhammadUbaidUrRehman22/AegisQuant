from itertools import pairwise, product

import numpy as np
import pytest

from monte_carlo.contracts import (
    FloatArray,
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.diagnostics import (
    antithetic_variance_ratios,
    correlation_error,
    gbm_horizon_moments,
    regime_horizon_moments,
    simulated_moments,
)
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching

MARKET = MarketParameters((1, 2), np.array([0.001, -0.002]), np.array([[4e-4, 3e-4], [3e-4, 9e-4]]))


def _three_regimes() -> RegimeParameters:
    rng = np.random.default_rng(2)
    regimes = []
    for _ in range(3):
        root = rng.standard_normal((2, 2))
        covariance = root @ root.T
        regimes.append(MarketParameters((1, 2), rng.standard_normal(2), covariance))
    transition = np.array([[0.8, 0.15, 0.05], [0.2, 0.7, 0.1], [0.0, 0.4, 0.6]])
    return RegimeParameters(np.array([0.5, 0.2, 0.3]), transition, tuple(regimes))


def _long(scenarios: ScenarioSet) -> FloatArray:
    return np.asarray(scenarios.log_returns.sum(axis=(1, 2)))


def _call(scenarios: ScenarioSet) -> FloatArray:
    return np.maximum(scenarios.terminal_returns()[:, 0], 0.0)


def _squared(scenarios: ScenarioSet) -> FloatArray:
    totals = scenarios.log_returns.sum(axis=1)[:, 0]
    return np.asarray((totals - totals.mean()) ** 2)


def test_regime_moments_match_enumeration_of_every_state_path() -> None:
    parameters = _three_regimes()
    mean = np.zeros(2)
    second = np.zeros((2, 2))
    first = parameters.initial @ parameters.transition
    for path in product(range(3), repeat=4):
        probability = first[path[0]]
        for previous, state in pairwise(path):
            probability *= parameters.transition[previous, state]
        path_mean = sum(parameters.regimes[state].log_mean for state in path)
        path_covariance = sum(parameters.regimes[state].covariance for state in path)
        mean += probability * path_mean
        second += probability * (path_covariance + np.outer(path_mean, path_mean))
    moments = regime_horizon_moments(parameters, 4)
    assert np.allclose(moments.mean, mean, rtol=1e-12)
    assert np.allclose(moments.covariance, second - np.outer(mean, mean), rtol=1e-12)


def test_persistent_regimes_add_autocovariance() -> None:
    regimes = tuple(MarketParameters((1,), np.array([m]), np.array([[1.0]])) for m in (-1.0, 1.0))
    half = np.array([0.5, 0.5])

    def variance(stay: float) -> float:
        transition = np.array([[stay, 1 - stay], [1 - stay, stay]])
        moments = regime_horizon_moments(RegimeParameters(half, transition, regimes), 10)
        return float(moments.covariance[0, 0])

    # Unit shock variance plus unit variance of the regime mean, over ten sessions.
    assert variance(0.5) == pytest.approx(20.0)
    lag_sum = sum((10 - lag) * 0.8**lag for lag in range(1, 10))
    assert variance(0.9) == pytest.approx(20.0 + 2 * lag_sum)


def test_one_regime_moments_equal_gbm_moments() -> None:
    single = RegimeParameters(np.array([1.0]), np.array([[1.0]]), (MARKET,))
    gbm, switching = gbm_horizon_moments(MARKET, 7), regime_horizon_moments(single, 7)
    assert np.allclose(gbm.mean, switching.mean, rtol=1e-12)
    assert np.allclose(gbm.covariance, switching.covariance, rtol=1e-12)
    with pytest.raises(ValueError, match="n_steps"):
        gbm_horizon_moments(MARKET, 0)
    with pytest.raises(ValueError, match="n_steps"):
        regime_horizon_moments(single, 0)


@pytest.mark.parametrize("antithetic", [False, True])
def test_standard_errors_match_the_spread_across_seeds(antithetic: bool) -> None:
    # Regimes with different means keep the antithetic mean error away from zero.
    parameters = _three_regimes()
    expected = regime_horizon_moments(parameters, 3)
    means, covariances, correlations = [], [], []
    for seed in range(400):
        scenarios = simulate_regime_switching(
            parameters, SimulationConfig(600, 3, seed, antithetic)
        )
        moments = simulated_moments(scenarios)
        correlation = correlation_error(scenarios, expected)
        means.append((moments.mean - expected.mean) / moments.mean_standard_error)
        covariances.append(
            (moments.covariance - expected.covariance) / moments.covariance_standard_error
        )
        correlations.append(correlation.error[0, 1] / correlation.standard_error[0, 1])
    for scores in (means, covariances, correlations):
        # Root mean square z-score; its own sampling error is about 0.035 for 400 seeds.
        assert 0.86 < np.sqrt(np.mean(np.square(scores))) < 1.14


def test_unpaired_covariance_is_the_usual_sample_covariance() -> None:
    scenarios = simulate_gbm(MARKET, SimulationConfig(50, 3, 0, antithetic=False))
    totals = scenarios.log_returns.sum(axis=1)
    assert np.allclose(simulated_moments(scenarios).covariance, np.cov(totals.T), rtol=1e-12)


def test_correlation_ignores_zero_variance_assets() -> None:
    covariance = np.array([[1e-4, 1e-4, 0.0], [1e-4, 1e-4, 0.0], [0.0, 0.0, 0.0]])
    market = MarketParameters((1, 2, 3), np.array([0.0, 0.0, 0.1]), covariance)
    scenarios = simulate_gbm(market, SimulationConfig(1_001, 7, 0, antithetic=False))
    result = correlation_error(scenarios, gbm_horizon_moments(market, 7))
    assert np.all(np.isnan(result.error[2])) and np.all(np.isnan(result.error[:, 2]))
    assert result.max_absolute_error < 1e-12


def test_antithetic_ratio_depends_on_the_payoff() -> None:
    def call(scenarios: ScenarioSet) -> FloatArray:
        """Upside of the log return over its exact mean."""
        excess = scenarios.log_returns.sum(axis=1)[:, 0] - 20 * MARKET.log_mean[0]
        return np.asarray(np.maximum(excess, 0.0))

    scenarios = simulate_gbm(MARKET, SimulationConfig(20_000, 20, 1))
    ratios = antithetic_variance_ratios(
        scenarios, {"long": _long, "call": call, "squared": _squared}
    )
    assert ratios["long"] == float("inf")
    # For max(x, 0) with x centered Gaussian, the pair correlation is -1 / (pi - 1).
    assert ratios["call"] == pytest.approx(1 / (1 - 1 / (np.pi - 1)), rel=0.05)
    # A symmetric payoff repeats itself in the partner path and wastes half of the paths.
    assert ratios["squared"] == pytest.approx(0.5, rel=1e-6)


@pytest.mark.parametrize("payoff", [_call, _squared])
def test_ratio_matches_independent_replications(payoff) -> None:  # type: ignore[no-untyped-def]
    variances = {
        antithetic: np.var(
            [
                payoff(simulate_gbm(MARKET, SimulationConfig(200, 2, seed, antithetic))).mean()
                for seed in range(1_500)
            ]
        )
        for antithetic in (False, True)
    }
    scenarios = simulate_gbm(MARKET, SimulationConfig(40_000, 2, 0))
    measured = antithetic_variance_ratios(scenarios, {"payoff": payoff})["payoff"]
    # The replicated ratio has a relative standard error of about 5 percent.
    assert variances[False] / variances[True] == pytest.approx(measured, rel=0.2)


def test_shared_states_leave_regime_uncertainty_unreduced() -> None:
    # With negligible shocks only the regime path varies, and partners share it.
    regimes = tuple(MarketParameters((1,), np.array([m]), np.array([[1e-12]])) for m in (-1.0, 1.0))
    parameters = RegimeParameters(np.array([0.5, 0.5]), np.full((2, 2), 0.5), regimes)
    scenarios = simulate_regime_switching(parameters, SimulationConfig(2_000, 5, 0))
    assert antithetic_variance_ratios(scenarios, {"long": _long})["long"] == pytest.approx(0.5)


def test_invalid_diagnostics_inputs_are_rejected() -> None:
    paired = simulate_gbm(MARKET, SimulationConfig(4, 2, 0))
    unpaired = simulate_gbm(MARKET, SimulationConfig(4, 2, 0, antithetic=False))
    with pytest.raises(ValueError, match="antithetic scenarios"):
        antithetic_variance_ratios(unpaired, {"long": _long})
    with pytest.raises(ValueError, match="one finite value per path"):
        antithetic_variance_ratios(paired, {"bad": lambda s: s.terminal_returns()})
    with pytest.raises(ValueError, match="constant"):
        antithetic_variance_ratios(paired, {"flat": lambda s: np.ones(4)})
    with pytest.raises(ValueError, match="at least two"):
        simulated_moments(simulate_gbm(MARKET, SimulationConfig(2, 2, 0)))
