"""Stage 7 risk measures against hand-worked cases, exact probabilities and published values.

All returns here are made up. The evaluation is the first to use real ones.
"""

from __future__ import annotations

import math
from decimal import Decimal
from statistics import NormalDist

import numpy as np
import pytest

from monte_carlo.contracts import (
    FloatArray,
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching
from risk_engine.contracts import DECIDING_HORIZON_SESSIONS, DECIDING_METHOD
from risk_engine.evaluation import protocol
from risk_engine.metrics import (
    historical_measure,
    kupiec_p_value,
    monte_carlo_measure,
    parametric_measure,
    portfolio_returns,
    scaled_historical_measure,
    tail_size,
)


def test_a_portfolio_return_is_the_weighted_sum_of_simple_returns() -> None:
    """Half gains 10%, 30% stays and 20% halves: 5% - 10% = -5%."""

    log_returns = np.log([[1.1, 1.0, 0.5], [1.0, 1.0, 1.0]])
    returns = portfolio_returns(np.array([0.5, 0.3, 0.2]), log_returns)
    np.testing.assert_allclose(returns, [-0.05, 0.0], atol=1e-15)


def test_var_is_the_kth_largest_loss_and_cvar_the_average_down_to_it() -> None:
    """Nine returns at 80%: the tail is 20% of nine plus one, so two losses."""

    returns = np.array([0.01, -0.03, 0.02, -0.05, 0.0, 0.03, -0.01, 0.01, 0.02])
    measure = historical_measure(returns, 0.8)
    assert (measure.method, measure.horizon_sessions) == ("historical", 1)
    assert (measure.var, measure.cvar) == pytest.approx((0.03, 0.04))


@pytest.mark.parametrize("confidence", ["0.9", "0.95", "0.975", "0.99", "0.995"])
def test_the_tail_has_the_size_that_exact_arithmetic_gives(confidence: str) -> None:
    """In floating point, 10% of ten is a little less than one."""

    share = 1 - Decimal(confidence)
    fewest = int(1 / share) - 1
    for count in range(fewest, 12_000):
        assert tail_size(count, float(confidence)) == int(share * (count + 1))
    with pytest.raises(ValueError, match="too few for a VaR"):
        tail_size(fewest - 1, float(confidence))


def test_the_protocol_uses_the_twelve_largest_of_1200_losses() -> None:
    assert tail_size(1200, protocol.LIMITS.confidence) == 12


def test_past_returns_are_rescaled_to_the_expected_volatility() -> None:
    """In percent, with a decay of 0.8.

    The two starting returns give an expected variance of 1. After -4 it is 0.8 * 1 + 0.2 * 16 = 4,
    after +2 it is 4 again, and after +8 it is 16. So the expected volatility was 1, 2 and 2 for
    the three later sessions and is 4 for the next one: -4, +2 and +8 become -16, +4 and +16.
    """

    returns = np.array([0.01, -0.01, -0.04, 0.02, 0.08])
    one, two = (
        scaled_historical_measure(returns, confidence, decay=0.8, start_sessions=2)
        for confidence in (0.75, 0.5)
    )
    assert (one.method, one.horizon_sessions) == (DECIDING_METHOD, DECIDING_HORIZON_SESSIONS)
    assert (one.var, one.cvar) == pytest.approx((0.16, 0.16))
    assert (two.var, two.cvar) == pytest.approx((-0.04, 0.06))


def test_a_portfolio_that_never_moved_has_no_volatility_to_scale_by() -> None:
    returns = np.append(np.zeros(60), np.full(200, 0.01))
    with pytest.raises(ValueError, match="did not move in the first 60 sessions"):
        scaled_historical_measure(returns, 0.99, decay=0.94, start_sessions=60)


@pytest.mark.parametrize(
    ("confidence", "var", "cvar"), [(0.99, 2.32635, 2.66521), (0.95, 1.64485, 2.06271)]
)
def test_parametric_measure_has_the_gaussian_quantile_and_tail_average(
    confidence: float, var: float, cvar: float
) -> None:
    """60% at 2% volatility and 40% at 4%, uncorrelated: 1.44 + 2.56 = 4, so 2% volatility."""

    covariance = np.diag([0.02**2, 0.04**2])
    measure = parametric_measure(np.array([0.6, 0.4]), covariance, confidence, horizon_sessions=21)
    assert (measure.method, measure.horizon_sessions) == ("parametric", 21)
    assert (measure.var, measure.cvar) == pytest.approx((var * 0.02, cvar * 0.02), rel=1e-5)


def test_simulation_and_formula_agree_on_gaussian_returns() -> None:
    """Small volatilities, so that simple and log returns hardly differ."""

    volatility = np.array([0.001, 0.003])
    covariance = np.array([[1.0, -0.4], [-0.4, 1.0]]) * np.outer(volatility, volatility)
    weights = np.array([0.7, 0.3])
    market = MarketParameters((1, 2), -np.diag(covariance) / 2, covariance)
    scenarios = simulate_gbm(market, SimulationConfig(n_paths=100_000, n_steps=21, seed=0))
    for horizon in (1, 21):
        formula = parametric_measure(
            weights, np.expm1(horizon * covariance), 0.99, horizon_sessions=horizon
        )
        simulated = monte_carlo_measure(weights, scenarios, 0.99, horizon_sessions=horizon)
        assert (simulated.method, simulated.horizon_sessions) == ("monte_carlo", horizon)
        # The sampling error of either number is about 0.5% of it.
        assert simulated.var == pytest.approx(formula.var, rel=0.02)
        assert simulated.cvar == pytest.approx(formula.cvar, rel=0.02)


def test_simulation_covers_the_regime_that_may_come_next() -> None:
    """Calm now, but stressed next session with 10%. Exactly 1% of losses must lie beyond VaR."""

    calm, stressed = (
        MarketParameters((1,), np.zeros(1), np.array([[deviation**2]]))
        for deviation in (0.005, 0.02)
    )
    parameters = RegimeParameters(
        np.array([1.0, 0.0]), np.array([[0.9, 0.1], [0.0, 1.0]]), (calm, stressed)
    )
    scenarios = simulate_regime_switching(parameters, SimulationConfig(100_000, 1, 0))
    measure = monte_carlo_measure(np.ones(1), scenarios, 0.99, horizon_sessions=1)
    fall = math.log(1 - measure.var)
    beyond = 0.9 * NormalDist(0, 0.005).cdf(fall) + 0.1 * NormalDist(0, 0.02).cdf(fall)
    assert beyond == pytest.approx(0.01, rel=0.1)


def _scenarios(gross: list[list[list[float]]]) -> ScenarioSet:
    values = np.log(np.array(gross))
    config = SimulationConfig(len(values), values.shape[1], seed=0, antithetic=False)
    return ScenarioSet((1, 2), values, config)


def test_weights_move_with_prices_within_the_horizon() -> None:
    """Half in each asset, and the first halves twice.

    The portfolio falls to 0.25 + 0.5 = 75% and then to 0.125 + 0.5 = 62.5%. If it were rebalanced
    after the first session, it would fall to 56.25%.
    """

    flat = [[1.0, 1.0], [1.0, 1.0]]
    scenarios = _scenarios([flat, [[0.5, 1.0], [0.5, 1.0]], flat])
    weights = np.array([0.5, 0.5])
    losses = [
        monte_carlo_measure(weights, scenarios, 0.75, horizon_sessions=horizon).var
        for horizon in (1, 2)
    ]
    assert losses == pytest.approx([0.25, 0.375])
    for horizon in (0, 3):
        with pytest.raises(ValueError, match="cover 1 to 2 sessions"):
            monte_carlo_measure(weights, scenarios, 0.75, horizon_sessions=horizon)


def _simulated_returns(sessions: int) -> FloatArray:
    """Volatility that changes over time (GARCH) and extreme shocks (Student's t)."""

    generator = np.random.default_rng(0)
    shocks = generator.standard_t(5, sessions) / math.sqrt(5 / 3)
    returns, variance = np.empty(sessions), 1.0
    for session, shock in enumerate(shocks):
        returns[session] = math.sqrt(variance) * shock
        variance = 0.02 + 0.10 * returns[session] ** 2 + 0.88 * variance
    return 0.0055 * returns


def test_the_deciding_var_is_exceeded_on_one_percent_of_simulated_days() -> None:
    """On the same days, a Gaussian VaR is exceeded far too often, and Kupiec's test notices."""

    limits, lookback, forecasts = protocol.LIMITS, 1260, 3000
    returns = _simulated_returns(lookback + forecasts)
    scaled = gaussian = 0
    for session in range(forecasts):
        past, loss = returns[session : session + lookback], -returns[session + lookback]
        deciding = scaled_historical_measure(
            past,
            limits.confidence,
            decay=limits.volatility_decay,
            start_sessions=limits.volatility_start_sessions,
        )
        variance = np.array([[past.var()]])
        formula = parametric_measure(np.ones(1), variance, limits.confidence, horizon_sessions=1)
        scaled += loss > deciding.var
        gaussian += loss > formula.var
    assert kupiec_p_value(scaled, forecasts, limits.confidence) > protocol.SIGNIFICANCE
    assert gaussian > scaled
    assert kupiec_p_value(gaussian, forecasts, limits.confidence) < protocol.SIGNIFICANCE


@pytest.mark.parametrize(
    ("breaches", "confidence", "published"),
    [
        (57, 0.95, 0.49694),
        (59, 0.95, 0.34005),
        (12, 0.99, 0.63325),
        (17, 0.99, 0.060933),
        (22, 0.99, 0.0017171),
    ],
)
def test_kupiecs_test_gives_published_p_values(
    breaches: int, confidence: float, published: float
) -> None:
    """For 1,043 days, from MathWorks' documentation of ``varbacktest.pof``."""

    assert kupiec_p_value(breaches, 1043, confidence) == pytest.approx(published, rel=5e-5)


def test_kupiecs_test_accepts_the_locked_range() -> None:
    accepted = [
        breaches
        for breaches in range(200)
        if kupiec_p_value(breaches, protocol.RETURN_COUNT, 0.99) >= protocol.SIGNIFICANCE
    ]
    assert accepted == list(range(protocol.FEWEST_BREACHES, protocol.MOST_BREACHES + 1))


def test_kupiecs_test_covers_the_extremes() -> None:
    assert kupiec_p_value(10, 1000, 0.99) == pytest.approx(1.0)
    # No breach in 100 days has a probability of 0.99 ** 100, or 37%, under the right VaR.
    assert kupiec_p_value(0, 100, 0.99) == pytest.approx(0.1563, abs=5e-5)
    assert kupiec_p_value(100, 100, 0.99) < 1e-100


@pytest.mark.parametrize(("breaches", "forecasts"), [(-1, 10), (11, 10), (0, 0)])
def test_kupiecs_test_refuses_impossible_counts(breaches: int, forecasts: int) -> None:
    with pytest.raises(ValueError, match="impossible"):
        kupiec_p_value(breaches, forecasts, 0.99)
