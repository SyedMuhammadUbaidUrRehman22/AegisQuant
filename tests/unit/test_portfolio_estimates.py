"""Stage 6 inputs: units, expected returns, the effect of regimes, and no look-ahead."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any

import numpy as np
import pytest

from config import load_settings
from config.settings import PortfolioOptimizationSettings
from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeCalibration,
    RegimeSource,
    calibrate_market,
)
from monte_carlo.contracts import MarketParameters, RegimeParameters, SimulationConfig
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching
from portfolio_optimization.contracts import FloatArray, PortfolioProblem, RegimeStatus
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import at_least_normal, build_problem
from regime_detection.persistence import StoredRegimeModel
from tests.unit.test_monte_carlo_calibration import (
    CALM_FIRST,
    FAMILY,
    _Features,
    _model,
    _probability_rows,
    _Reader,
    _regime_data,
    _rows,
    _stamp,
)

EQUAL = np.full(5, 0.2)
# From a bond-like asset to a volatile one: about 0.1% to 1.4% a day.
SCALE = np.array([0.05, 0.2, 0.4, 0.6, 0.7])
# Regimes last for hundreds of sessions, so today's regime still decides next month's risk.
LASTING = np.array([[0.998, 0.002], [0.004, 0.996]])


def _settings(**changes: Any) -> PortfolioOptimizationSettings:
    shipped = load_settings("dev", environ={}).portfolio_optimization
    return shipped.model_copy(update={"max_weight": 1.0} | changes)


def _returns_and_probabilities(sessions: int) -> tuple[FloatArray, FloatArray]:
    """Calm and stressed blocks of 50 sessions; stress is three times as volatile."""

    panel, probabilities = _regime_data(sessions, assets=5)
    return panel.values * SCALE, probabilities


def _calibrate(
    sessions: int = 400,
    *,
    rows: list[dict[str, Any]] | None = None,
    models: list[StoredRegimeModel] | None = None,
    **limits: float,
) -> CalibratedMarket:
    """400 sessions end in stress (probability 90%) and 350 in calm (20%)."""

    values, probabilities = _returns_and_probabilities(sessions)
    models = models or [_model(transition=LASTING)]
    rows = _probability_rows(probabilities, models) if rows is None else rows
    return calibrate_market(
        _Features(_rows(values)),
        range(1, 6),
        as_of=_stamp(sessions - 1),
        lookback_sessions=sessions,
        drift="zero",
        calendar=None,
        regimes=RegimeSource(_Reader(rows, models), FAMILY, "SPY", **limits),
    )


def _volatility(weights: FloatArray, problem: PortfolioProblem) -> float:
    return float(np.sqrt(weights @ problem.covariance @ weights))


def test_sessions_compound_to_the_holding_period() -> None:
    """Over independent sessions, ``1 + return`` and ``1 + covariance`` both multiply."""

    def problem(sessions: int) -> PortfolioProblem:
        settings = _settings(
            regime_effect="none", expected_returns="historical", holding_sessions=sessions
        )
        return build_problem(calibrated, settings, None)[0]

    calibrated = _calibrate()
    day, month = problem(1), problem(21)
    np.testing.assert_allclose(
        1 + month.expected_returns, (1 + day.expected_returns) ** 21, rtol=1e-12
    )
    np.testing.assert_allclose(1 + month.covariance, (1 + day.covariance) ** 21, rtol=1e-12)


@pytest.mark.parametrize("effect", ["none", "covariance"])
def test_covariance_is_that_of_simple_returns_over_the_holding_period(effect: str) -> None:
    """Stage 5's simulator gets from daily log returns to period returns by a separate route."""

    calibrated = _calibrate()
    problem, _ = build_problem(calibrated, _settings(regime_effect=effect), None)
    config = SimulationConfig(n_paths=100_000, n_steps=21, seed=0, antithetic=False)
    parameters = calibrated.parameters
    assert isinstance(parameters, RegimeParameters)
    simulated = (
        simulate_regime_switching(parameters, config)
        if effect == "covariance"
        else simulate_gbm(calibrated.market.parameters, config)
    ).terminal_returns()
    volatility = np.sqrt(np.diag(problem.covariance))
    difference = np.cov(simulated, rowvar=False) - problem.covariance
    assert np.abs(difference / np.outer(volatility, volatility)).max() < 0.03


def test_historical_returns_are_simple_returns_over_the_holding_period() -> None:
    calibrated = _calibrate()
    problem, _ = build_problem(calibrated, _settings(expected_returns="historical"), None)
    market = calibrated.market
    history = MarketParameters(
        market.parameters.instrument_ids, market.sample_log_mean, market.parameters.covariance
    )
    config = SimulationConfig(n_paths=100_000, n_steps=21, seed=0, antithetic=False)
    simulated = simulate_gbm(history, config).terminal_returns()
    error = np.abs(simulated.mean(axis=0) - problem.expected_returns)
    assert np.all(error < 4.5 * simulated.std(axis=0) / np.sqrt(config.n_paths))
    # The test would prove little if the expected returns were lost in the noise.
    assert np.abs(problem.expected_returns).max() > 0.01


def test_weights_leave_equal_weight_only_when_regimes_show_more_risk() -> None:
    """Stress cuts risk. Calm, normal, unusable or unwanted regimes all give equal weight."""

    def solve(calibrated: CalibratedMarket, effect: str) -> tuple[FloatArray, PortfolioProblem]:
        problem, _ = build_problem(calibrated, _settings(regime_effect=effect), None)
        return optimize_mean_variance(problem).weights, problem

    stressed, calm = _calibrate(400), _calibrate(350)
    unusable = _calibrate(400, rows=[])
    assert isinstance(stressed.regimes, RegimeCalibration)
    normal = (stressed.market.parameters, stressed.market.parameters)
    parameters = replace(stressed.regimes.parameters, regimes=normal)
    usual = replace(stressed, regimes=replace(stressed.regimes, parameters=parameters))
    for calibrated, effect in (
        (stressed, "none"),
        (calm, "covariance"),
        (usual, "covariance"),
        (unusable, "covariance"),
    ):
        weights, _ = solve(calibrated, effect)
        np.testing.assert_allclose(weights, EQUAL, rtol=0, atol=1e-6)

    weights, problem = solve(stressed, "covariance")
    assert _volatility(weights, problem) < 0.85 * _volatility(EQUAL, problem)


def test_risk_is_compared_through_equal_weight() -> None:
    """Correlation counts too: lower variances can mean more risk, and higher ones less."""

    normal = np.diag([0.004, 0.004])
    riskier = np.array([[0.003, 0.002], [0.002, 0.003]])
    calmer = np.array([[0.005, -0.004], [-0.004, 0.005]])
    assert at_least_normal(riskier, normal) is riskier
    assert at_least_normal(calmer, normal) is normal


@pytest.mark.parametrize("reversed_labels", [False, True])
def test_each_regime_effect_changes_only_what_it_should(reversed_labels: bool) -> None:
    """At 90% stress and a multiplier of 2, risk aversion is 5 * (1 + 0.9) = 9.5."""

    calibrated = _calibrate()
    if reversed_labels:  # Stress is found by its volatility, not by its position.
        _, probabilities = _returns_and_probabilities(400)
        model = _model(means=CALM_FIRST[::-1], transition=LASTING[::-1, ::-1])
        rows = _probability_rows(probabilities[:, ::-1], [model])
        calibrated = _calibrate(rows=rows, models=[model])
    problems = {
        effect: build_problem(calibrated, _settings(regime_effect=effect), None)[0]
        for effect in ("none", "covariance", "risk_aversion", "both")
    }
    assert {name: round(item.risk_aversion, 9) for name, item in problems.items()} == {
        "none": 5.0,
        "covariance": 5.0,
        "risk_aversion": 9.5,
        "both": 9.5,
    }
    normal, current = problems["none"].covariance, problems["covariance"].covariance
    assert np.all(np.diag(current) > 1.2 * np.diag(normal))
    np.testing.assert_array_equal(problems["risk_aversion"].covariance, normal)
    np.testing.assert_array_equal(problems["both"].covariance, current)
    for problem in problems.values():
        np.testing.assert_array_equal(problem.expected_returns, problems["none"].expected_returns)


def test_zero_returns_limits_and_holdings_reach_the_problem() -> None:
    settings = _settings(
        expected_returns="zero", max_weight=0.3, cost_per_side=0.001, risk_aversion=3.0
    )
    problem, _ = build_problem(_calibrate(), settings, EQUAL)
    np.testing.assert_array_equal(problem.expected_returns, np.zeros(5))
    assert (problem.max_weight, problem.cost_per_side, problem.risk_aversion) == (0.3, 0.001, 3.0)
    assert problem.previous_weights is EQUAL
    assert problem.instrument_ids == (1, 2, 3, 4, 5)


def test_status_reports_why_and_how_old() -> None:
    _, probabilities = _returns_and_probabilities(400)
    before = _model()  # Trained before the window, so all 400 sessions came later.
    recent = _model(trained_through=_stamp(349))
    every, last_50 = (
        _probability_rows(probabilities, [before]),
        _probability_rows(probabilities[350:], [recent], first=350),
    )

    def status(effect: str = "covariance", **changes: Any) -> RegimeStatus:
        return build_problem(_calibrate(**changes), _settings(regime_effect=effect), None)[1]

    assert status() == RegimeStatus(None, 0, 400, "regime")
    assert status(sessions=350) == RegimeStatus(None, 0, 350, "normal")  # Calm.
    assert status("risk_aversion") == RegimeStatus(None, 0, 400, "normal")
    assert status(rows=last_50, models=[recent], min_state_sessions=2.0) == RegimeStatus(
        None, 0, 50, "regime"
    )
    assert status("none") == RegimeStatus()
    stale = status(rows=every[: 2 * 390])
    assert stale.fallback_reason is not None and stale.fallback_reason.startswith("stale: ")
    assert (stale.signal_age_sessions, stale.model_age_sessions) == (10, 400)
    thin = status(rows=last_50, models=[recent])
    assert thin.fallback_reason is not None and thin.fallback_reason.startswith("thin_state: ")
    assert (thin.signal_age_sessions, thin.model_age_sessions) == (0, 50)
    missing = status(rows=[])
    assert missing.fallback_reason is not None
    assert (missing.signal_age_sessions, missing.model_age_sessions) == (None, None)


def test_unsuitable_calibrations_are_refused() -> None:
    calibrated = _calibrate()
    without = replace(calibrated, regimes=None)
    with pytest.raises(ValueError, match="needs a calibration with regimes"):
        build_problem(without, _settings(regime_effect="covariance"), None)
    assert build_problem(without, _settings(regime_effect="none"), None)[1] == RegimeStatus()
    drifting = replace(calibrated, config={**calibrated.config, "drift_policy": "historical"})
    with pytest.raises(ValueError, match="zero drift"):
        build_problem(drifting, _settings(), None)


def test_later_data_never_changes_an_earlier_result() -> None:
    """One date is solved with only its own past, and again with a wild future in every input."""

    class Everything(_Reader):
        def read_point_in_time(self, family: Any, as_of: datetime) -> list[dict[str, Any]]:
            return self.rows

    values, probabilities = _returns_and_probabilities(460)
    now, later = _model("now"), _model("later", means=CALM_FIRST * 9, trained_through=_stamp(400))
    past = _probability_rows(probabilities[:400], [now])
    future = _probability_rows(probabilities[401:, ::-1], [later], first=401)
    wild = values.copy()
    wild[400:] *= -100

    def solve(
        returns: FloatArray, rows: list[dict[str, Any]], models: list[StoredRegimeModel]
    ) -> tuple[Any, ...]:
        calibrated = calibrate_market(
            _Features(_rows(returns)),
            range(1, 6),
            as_of=_stamp(399),
            lookback_sessions=300,
            drift="zero",
            calendar=None,
            regimes=RegimeSource(Everything(rows, models), FAMILY, "SPY"),
        )
        problem, status = build_problem(calibrated, _settings(), EQUAL)
        weights = optimize_mean_variance(problem).weights
        arrays = (problem.expected_returns, problem.covariance, weights)
        return calibrated.input_hash, status, *(array.tobytes() for array in arrays)

    earlier = solve(values[:400], past, [now])
    assert earlier == solve(wild, past + future, [now, later])
    assert earlier[1].used
