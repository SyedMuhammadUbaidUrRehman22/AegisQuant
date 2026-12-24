import time

import numpy as np
import pytest

from monte_carlo.contracts import MarketParameters, RegimeParameters, SimulationConfig
from monte_carlo.diagnostics import regime_horizon_moments, simulated_moments
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching

CALM = MarketParameters((1, 2), np.array([0.001, 0.002]), np.array([[1e-4, 5e-5], [5e-5, 1e-4]]))
STRESS = MarketParameters(
    (1, 2), np.array([-0.004, -0.003]), np.array([[9e-4, 8e-4], [8e-4, 1.6e-3]])
)
TRANSITION = np.array([[0.9, 0.1], [0.3, 0.7]])


def _switching(
    initial: tuple[float, ...] = (0.8, 0.2), transition: np.ndarray = TRANSITION
) -> RegimeParameters:
    return RegimeParameters(np.array(initial), transition, (CALM, STRESS))


@pytest.mark.parametrize("antithetic", [False, True])
def test_moments_match_the_exact_values(antithetic: bool) -> None:
    parameters = _switching()
    scenarios = simulate_regime_switching(parameters, SimulationConfig(40_000, 10, 4, antithetic))
    expected = regime_horizon_moments(parameters, 10)
    moments = simulated_moments(scenarios)
    assert np.all(np.abs(moments.mean - expected.mean) < 4 * moments.mean_standard_error)
    assert np.all(
        np.abs(moments.covariance - expected.covariance) < 4 * moments.covariance_standard_error
    )


def test_mean_error_shrinks_at_the_square_root_rate() -> None:
    parameters = _switching()
    expected = regime_horizon_moments(parameters, 5).mean
    errors = [
        np.sqrt(
            np.mean(
                [
                    np.square(
                        simulated_moments(
                            simulate_regime_switching(parameters, SimulationConfig(paths, 5, seed))
                        ).mean
                        - expected
                    )
                    for seed in range(60)
                ]
            )
        )
        for paths in (500, 8_000)
    ]
    assert 3.0 < errors[0] / errors[1] < 5.2


@pytest.mark.parametrize("half", ["first", "partner"])
def test_antithetic_halves_each_have_the_exact_marginal_laws(half: str) -> None:
    paths = 40_000
    scenarios = simulate_regime_switching(_switching(), SimulationConfig(2 * paths, 3, 8))
    rows = slice(0, paths) if half == "first" else slice(paths, None)
    assert scenarios.regimes is not None
    states, returns = scenarios.regimes[rows], scenarios.log_returns[rows]

    distribution = np.array([0.8, 0.2])
    for step in range(3):
        distribution = distribution @ TRANSITION
        share = np.mean(states[:, step] == 1)
        error = np.sqrt(distribution[0] * distribution[1] / paths)
        assert abs(share - distribution[1]) < 4 * error
    for state in (0, 1):
        moved = states[:, 1:][states[:, :-1] == state]
        error = np.sqrt(TRANSITION[state, 0] * TRANSITION[state, 1] / moved.size)
        assert abs(np.mean(moved == 1) - TRANSITION[state, 1]) < 4 * error
    for state, regime in enumerate((CALM, STRESS)):
        sample = returns[states == state]
        variance = np.diag(regime.covariance)
        count = len(sample)
        assert np.all(np.abs(sample.mean(axis=0) - regime.log_mean) < 4 * np.sqrt(variance / count))
        assert np.allclose(np.cov(sample.T), regime.covariance, rtol=4 * np.sqrt(4 / count))


def test_partners_share_states_and_mirror_shocks() -> None:
    scenarios = simulate_regime_switching(_switching(), SimulationConfig(6_000, 200, 1))
    assert scenarios.regimes is not None
    assert np.array_equal(scenarios.regimes[:3_000], scenarios.regimes[3_000:])
    means = np.stack([CALM.log_mean, STRESS.log_mean])[scenarios.regimes[:3_000]]
    pair_sum = scenarios.log_returns[:3_000] + scenarios.log_returns[3_000:]
    assert np.allclose(pair_sum, 2 * means, rtol=0, atol=1e-15)


def test_one_regime_reproduces_gbm() -> None:
    parameters = RegimeParameters(np.array([1.0]), np.array([[1.0]]), (STRESS,))
    config = SimulationConfig(5_000, 150, 6)
    switching = simulate_regime_switching(parameters, config)
    assert switching.regimes is not None and not switching.regimes.any()
    gbm = simulate_gbm(STRESS, config)
    assert np.allclose(switching.log_returns, gbm.log_returns, rtol=0, atol=1e-15)


def test_first_session_is_one_transition_after_the_last_observed_state() -> None:
    parameters = _switching((1.0, 0.0), np.array([[0.0, 1.0], [1.0, 0.0]]))
    scenarios = simulate_regime_switching(parameters, SimulationConfig(100, 4, 0))
    assert scenarios.regimes is not None
    assert np.all(scenarios.regimes == [1, 0, 1, 0])


def test_absorbing_state_is_never_left() -> None:
    parameters = _switching((1.0, 0.0), np.array([[0.5, 0.5], [0.0, 1.0]]))
    scenarios = simulate_regime_switching(parameters, SimulationConfig(4_000, 60, 3))
    assert scenarios.regimes is not None
    assert np.all(np.diff(scenarios.regimes, axis=1) >= 0)
    assert np.all(scenarios.regimes[:, -1] == 1)


def test_zero_variance_asset_follows_its_regime_mean() -> None:
    covariance = np.array([[1e-4, 0.0], [0.0, 0.0]])
    regimes = tuple(MarketParameters((1, 2), np.array([0.0, mean]), covariance) for mean in (1, 2))
    parameters = RegimeParameters(np.array([0.5, 0.5]), TRANSITION, regimes)
    scenarios = simulate_regime_switching(parameters, SimulationConfig(500, 20, 3))
    assert scenarios.regimes is not None
    assert np.array_equal(scenarios.log_returns[..., 1], scenarios.regimes + 1.0)


def test_seed_determines_bytes_without_global_state() -> None:
    config = SimulationConfig(2_000, 300, 42)
    first = simulate_regime_switching(_switching(), config)
    np.random.seed(0)
    second = simulate_regime_switching(_switching(), config)
    assert first.regimes is not None and second.regimes is not None
    assert first.log_returns.tobytes() == second.log_returns.tobytes()
    assert first.regimes.tobytes() == second.regimes.tobytes()


def test_scaled_down_run_stays_in_the_time_budget() -> None:
    # A tenth of the 10,000 x 50 x 252 budget of 30 s.
    correlation = np.full((50, 50), 0.3) + 0.7 * np.eye(50)
    regimes = tuple(
        MarketParameters(tuple(range(50)), np.zeros(50), correlation * scale**2)
        for scale in (0.01, 0.03)
    )
    parameters = RegimeParameters(np.array([0.5, 0.5]), TRANSITION, regimes)
    start = time.perf_counter()
    simulate_regime_switching(parameters, SimulationConfig(1_000, 252, 0, antithetic=False))
    assert time.perf_counter() - start < 10
