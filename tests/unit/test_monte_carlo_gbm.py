import time
import tracemalloc

import numpy as np
import pytest

from monte_carlo.contracts import MarketParameters, SimulationConfig
from monte_carlo.diagnostics import correlation_error, gbm_horizon_moments, simulated_moments
from monte_carlo.simulators import simulate_gbm
from monte_carlo.simulators._engine import covariance_factor

VOLATILITY = np.array([0.01, 0.02, 0.03])
CORRELATION = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])


def _market(
    volatility: np.ndarray = VOLATILITY, correlation: np.ndarray = CORRELATION
) -> MarketParameters:
    count = len(volatility)
    return MarketParameters(
        tuple(range(1, count + 1)),
        np.linspace(-0.001, 0.002, count),
        correlation * np.outer(volatility, volatility),
    )


@pytest.mark.parametrize("antithetic", [False, True])
def test_moments_converge_at_the_square_root_rate(antithetic: bool) -> None:
    market = _market()
    expected = gbm_horizon_moments(market, 5)
    seeds = 60
    errors: dict[int, dict[str, list[np.ndarray]]] = {}
    for paths in (500, 8000):
        found: dict[str, list[np.ndarray]] = {"mean": [], "volatility": [], "correlation": []}
        for seed in range(seeds):
            scenarios = simulate_gbm(market, SimulationConfig(paths, 5, seed, antithetic))
            moments = simulated_moments(scenarios)
            found["mean"].append(moments.mean - expected.mean)
            found["volatility"].append(
                np.sqrt(np.diag(moments.covariance)) - np.sqrt(np.diag(expected.covariance))
            )
            error = correlation_error(scenarios, expected).error
            found["correlation"].append(error[np.triu_indices(3, 1)])
        errors[paths] = found
    for name in ("mean", "volatility", "correlation"):
        small, large = (np.sqrt(np.mean(np.square(errors[n][name]))) for n in (500, 8000))
        if antithetic and name == "mean":
            assert large < 1e-15  # negated shocks cancel, so only rounding is left
        else:
            # Sixteen times the paths must cut the error by about four.
            assert 3.0 < small / large < 5.2, name


@pytest.mark.parametrize("antithetic", [False, True])
def test_large_sample_matches_inputs_within_standard_errors(antithetic: bool) -> None:
    market = _market()
    scenarios = simulate_gbm(market, SimulationConfig(40_000, 10, 11, antithetic))
    expected = gbm_horizon_moments(market, 10)
    moments = simulated_moments(scenarios)
    assert np.all(np.abs(moments.mean - expected.mean) <= 4 * moments.mean_standard_error + 1e-15)
    assert np.all(
        np.abs(moments.covariance - expected.covariance) < 4 * moments.covariance_standard_error
    )
    correlation = correlation_error(scenarios, expected)
    pairs = np.triu_indices(3, 1)
    assert np.all(np.abs(correlation.error[pairs]) < 4 * correlation.standard_error[pairs])
    assert correlation.max_absolute_error < 0.02


def test_expected_price_follows_the_contract_drift() -> None:
    market = _market()
    scenarios = simulate_gbm(market, SimulationConfig(40_000, 10, 3, antithetic=False))
    growth = 1 + scenarios.terminal_returns()
    expected = np.exp(10 * (market.log_mean + np.diag(market.covariance) / 2))
    error = growth.std(axis=0, ddof=1) / np.sqrt(len(growth))
    assert np.all(np.abs(growth.mean(axis=0) - expected) < 4 * error)


def test_sessions_are_independent() -> None:
    returns = simulate_gbm(_market(), SimulationConfig(20_000, 2, 5, False)).log_returns
    lagged = np.corrcoef(returns[:, 0].T, returns[:, 1].T)[:3, 3:]
    assert np.max(np.abs(lagged)) < 4 / np.sqrt(20_000)


def test_antithetic_partners_mirror_around_the_mean() -> None:
    market = _market()
    # More paths than one chunk holds, so the layout is also checked across chunk boundaries.
    returns = simulate_gbm(market, SimulationConfig(8_000, 100, 2)).log_returns
    assert np.allclose(returns[:4_000] + returns[4_000:], 2 * market.log_mean, atol=1e-16)
    assert len(np.unique(returns[:, 0, 0])) == 8_000


def test_seed_determines_bytes_without_global_state() -> None:
    config = SimulationConfig(3_000, 200, 42)
    np.random.seed(1)
    first = simulate_gbm(_market(), config).log_returns
    after_first = np.random.random()
    np.random.seed(1)
    assert np.random.random() == after_first  # the simulator did not consume global randomness
    assert simulate_gbm(_market(), config).log_returns.tobytes() == first.tobytes()
    other = simulate_gbm(_market(), SimulationConfig(3_000, 200, 43)).log_returns
    assert not np.array_equal(other, first)


def test_perfect_correlation_is_exact() -> None:
    correlation = np.array([[1.0, 1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])
    market = _market(correlation=correlation)
    shocks = simulate_gbm(market, SimulationConfig(1_000, 5, 9)).log_returns - market.log_mean
    scaled = shocks / VOLATILITY
    assert np.allclose(scaled[..., 0], scaled[..., 1], rtol=0, atol=1e-12)
    assert np.allclose(scaled[..., 0], -scaled[..., 2], rtol=0, atol=1e-12)
    assert abs(scaled.std() - 1) < 0.05


def test_zero_variance_asset_earns_its_mean_every_session() -> None:
    market = _market(volatility=np.array([0.01, 0.0, 0.03]))
    returns = simulate_gbm(market, SimulationConfig(1_000, 5, 9)).log_returns
    assert np.all(returns[..., 1] == market.log_mean[1])
    assert np.all(returns[..., [0, 2]].std(axis=(0, 1)) > 0)


def test_factor_reproduces_singular_covariances_without_jitter() -> None:
    rng = np.random.default_rng(0)
    # Ten observations of thirty assets with volatilities spread over five orders of magnitude.
    sample = rng.standard_normal((10, 30)) * np.logspace(-6, -1, 30)
    covariance = sample.T @ sample / 10
    factor = covariance_factor(covariance)
    scale = np.sqrt(np.diag(covariance))
    relative = (factor @ factor.T - covariance) / np.outer(scale, scale)
    assert np.max(np.abs(relative)) < 1e-12
    assert np.linalg.matrix_rank(factor / scale[:, None]) == 10
    regular = CORRELATION * np.outer(VOLATILITY, VOLATILITY)
    assert np.allclose(covariance_factor(regular), np.linalg.cholesky(regular), rtol=1e-12)


def test_impossible_low_variance_correlation_is_rejected() -> None:
    # The contract measures semidefiniteness against the largest variance and accepts this matrix.
    covariance = np.array([[1.0, 0.0, 0.0], [0.0, 1e-12, 5e-12], [0.0, 5e-12, 1e-12]])
    market = MarketParameters((1, 2, 3), np.zeros(3), covariance)
    with pytest.raises(ValueError, match="not positive semidefinite"):
        simulate_gbm(market, SimulationConfig(2, 1, 0))


def test_working_memory_is_bounded_beyond_the_output() -> None:
    volatility = np.full(20, 0.01)
    market = _market(volatility, np.eye(20))
    tracemalloc.start()
    try:
        scenarios = simulate_gbm(market, SimulationConfig(4_000, 100, 0, antithetic=False))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert scenarios.log_returns.nbytes == 64_000_000
    assert peak - scenarios.log_returns.nbytes < 32 * 2**20


def test_scaled_down_run_stays_in_the_time_budget() -> None:
    # The full budget is 10,000 paths x 50 assets x 252 steps in 30 s; this is a tenth of it.
    market = _market(np.full(50, 0.01), np.full((50, 50), 0.3) + 0.7 * np.eye(50))
    start = time.perf_counter()
    simulate_gbm(market, SimulationConfig(1_000, 252, 0, antithetic=False))
    assert time.perf_counter() - start < 10
