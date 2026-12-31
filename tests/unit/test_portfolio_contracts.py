"""Stage 6 contract: valid problems, trading cost, leftover cash and regime status."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from portfolio_optimization.contracts import (
    MAX_CASH_WEIGHT,
    OptimizationError,
    PortfolioProblem,
    RegimeStatus,
    TargetPortfolio,
    one_way_turnover,
    to_target_portfolio,
    trading_cost,
)

RETURNS = np.array([0.010, 0.012, 0.002])
# Volatilities of 5%, 6% and 1% over the holding period.
COVARIANCE = np.array([[0.0025, 0.0009, 0.0], [0.0009, 0.0036, 0.0], [0.0, 0.0, 0.0001]])
PREVIOUS = np.array([0.4, 0.4, 0.2])


def _problem(**changes: Any) -> PortfolioProblem:
    values: dict[str, Any] = {
        "instrument_ids": (1, 2, 3),
        "expected_returns": RETURNS,
        "covariance": COVARIANCE,
        "risk_aversion": 5.0,
        "max_weight": 0.5,
        "cost_per_side": 0.0005,
        "previous_weights": PREVIOUS,
    }
    return PortfolioProblem(**(values | changes))


def test_valid_problems_are_accepted() -> None:
    _problem()
    _problem(previous_weights=None)
    _problem(previous_weights=np.array([0.7, 0.2, 0.1]))  # Drifted above the limit.
    _problem(previous_weights=np.array([0.4, 0.4, 0.1]))  # 10% cash.
    _problem(previous_weights=np.zeros(3))
    _problem(max_weight=1 / 3)  # Exactly one portfolio is possible.
    # Returns that a portfolio implies grow with risk aversion, so large ones can be decimals.
    _problem(risk_aversion=1000.0, expected_returns=1000 * COVARIANCE @ PREVIOUS)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"instrument_ids": ()}, "nonempty and unique"),
        ({"instrument_ids": (1, 1, 3)}, "nonempty and unique"),
        ({"expected_returns": np.zeros(2)}, "match instrument_ids"),
        ({"covariance": np.eye(2)}, "match instrument_ids"),
        ({"expected_returns": np.array([0.01, np.nan, 0.0])}, "must be finite"),
        ({"covariance": np.triu(COVARIANCE)}, "symmetric"),
        ({"covariance": COVARIANCE + 0.003 * (np.eye(3)[[1, 0, 2]] - np.diag([0, 0, 1]))}, "semi"),
        ({"covariance": np.diag([0.0025, 0.0036, 0.0])}, "positive variances"),
        ({"expected_returns": 100 * RETURNS, "covariance": 1e4 * COVARIANCE}, "not percent"),
        ({"expected_returns": 100 * RETURNS}, "not percent"),
        ({"risk_aversion": 0.0}, "risk_aversion"),
        ({"risk_aversion": float("inf")}, "risk_aversion"),
        ({"cost_per_side": -0.0005}, "cost_per_side"),
        ({"cost_per_side": 5.0}, "cost_per_side"),
        ({"max_weight": 0.0}, "max_weight must be"),
        ({"max_weight": float("nan")}, "max_weight must be"),
        ({"max_weight": 0.3}, "cannot reach 100% with 3 assets"),
        ({"previous_weights": np.array([0.5, 0.5])}, "previous_weights must be finite and match"),
        ({"previous_weights": np.array([np.nan, 0.5, 0.5])}, "previous_weights must be finite"),
        ({"previous_weights": np.array([1.1, -0.1, 0.0])}, "nonnegative and sum to at most one"),
        ({"previous_weights": np.array([0.4, 0.4, 0.21])}, "nonnegative and sum to at most one"),
    ],
)
def test_invalid_problems_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _problem(**changes)


def test_trading_cost_is_one_sale_and_one_purchase() -> None:
    """Moving 10% of the portfolio at 0.05% per side costs 0.01% of its value."""

    turnover = one_way_turnover(np.array([0.3, 0.5, 0.2]), PREVIOUS)
    assert turnover == pytest.approx(0.10)
    assert trading_cost(turnover, 0.0005) == pytest.approx(0.0001)


def test_buying_from_cash_costs_one_side() -> None:
    """10% is bought from cash and 5% moves between assets: 20% changes hands at 0.05% each."""

    turnover = one_way_turnover(np.array([0.45, 0.35, 0.2]), np.array([0.4, 0.4, 0.1]))
    assert turnover == pytest.approx(0.10)
    assert trading_cost(turnover, 0.0005) == pytest.approx(0.20 * 0.0005)


@pytest.mark.parametrize(
    ("solver_weights", "expected", "cash"),
    [
        ([0.5 + 3e-9, 0.5 - 2e-9, -1e-9], [0.5, 0.5 - 2e-9, 0.0], 2e-9),
        ([0.4 - 4e-7, 0.4, 0.2], [0.4 - 4e-7, 0.4, 0.2], 4e-7),
        # A sum above one is divided out, so cash is never negative.
        ([0.4, 0.4, 0.2 + 5e-7], np.array([0.4, 0.4, 0.2 + 5e-7]) / (1 + 5e-7), 0.0),
    ],
)
def test_rounding_is_removed_and_the_rest_is_cash(
    solver_weights: list[float], expected: list[float], cash: float
) -> None:
    target = to_target_portfolio(_problem(), np.array(solver_weights))
    np.testing.assert_allclose(target.weights, expected, rtol=0, atol=1e-15)
    assert target.cash_weight == pytest.approx(cash, abs=1e-15)
    assert target.turnover == one_way_turnover(target.weights, PREVIOUS)


def test_rounding_noise_never_breaks_a_limit() -> None:
    problem = _problem(previous_weights=None)
    noise = np.random.default_rng(0).uniform(-3e-7, 3e-7, size=(2000, 3))
    for row in np.array([0.5, 0.5, 0.0]) + noise:
        target = to_target_portfolio(problem, row)
        assert target.weights.min() >= 0
        assert target.weights.max() <= problem.max_weight
        assert 0 <= target.cash_weight <= MAX_CASH_WEIGHT
        assert target.turnover is None


@pytest.mark.parametrize(
    "solver_weights",
    [
        [0.4, 0.4, 0.1999],  # Too little in total.
        [0.4, 0.4, 0.2001],  # Too much in total.
        [0.6, 0.4001, -0.0001],  # Negative.
        [0.600002, 0.3999998, -0.0000009],  # Above the limit.
        [np.nan, 0.5, 0.5],
        [np.inf, 0.0, 0.0],
    ],
)
def test_errors_larger_than_rounding_are_refused(solver_weights: list[float]) -> None:
    """Each case breaks one rule only, so that no other check can hide a missing one."""

    with pytest.raises(OptimizationError):
        to_target_portfolio(_problem(max_weight=0.6), np.array(solver_weights))


@pytest.mark.parametrize(
    ("weights", "cash", "turnover", "message"),
    [
        ([0.6, 0.6, -0.2], 0.0, None, "nonnegative"),
        ([0.5, 0.5], 0.0, None, "match instrument_ids"),
        ([0.5, 0.4, 0.09], 0.01, None, "cash_weight"),
        ([0.5, 0.4, 0.1], 1e-7, None, "sum to one"),
        ([0.5, 0.4, 0.1], 0.0, 1.2, "turnover"),
    ],
)
def test_target_portfolio_rejects_inconsistent_values(
    weights: list[float], cash: float, turnover: float | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TargetPortfolio((1, 2, 3), np.array(weights), cash, turnover)


def test_regime_status_separates_used_fallback_and_off() -> None:
    assert RegimeStatus(signal_age_sessions=0, model_age_sessions=63).used
    # A failed refit leaves an old model in use: allowed, but visible in its age.
    assert RegimeStatus(signal_age_sessions=0, model_age_sessions=190).used
    assert not RegimeStatus("stale: no probability since 2026-11-27", 5, 40).used
    assert not RegimeStatus("no_history: no regime probabilities").used
    assert not RegimeStatus().used


@pytest.mark.parametrize(
    ("reason", "signal", "model", "message"),
    [
        (" ", 0, 10, "blank"),
        (None, 0, None, "given together"),
        ("stale", -1, 10, "trained before"),
        ("stale", 5, 5, "trained before"),
        (None, 3, 10, "needs a fallback_reason"),
    ],
)
def test_inconsistent_regime_status_is_rejected(
    reason: str | None, signal: int | None, model: int | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RegimeStatus(reason, signal, model)


@pytest.mark.parametrize("unusable", [(None, None, None), ("stale: 3 sessions", 3, 17)])
def test_only_usable_regimes_can_supply_the_risk_estimate(unusable: tuple[Any, ...]) -> None:
    assert RegimeStatus(None, 0, 17, "regime").used
    with pytest.raises(ValueError, match="only usable regimes"):
        RegimeStatus(*unusable, "regime")
