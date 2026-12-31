"""Stage 6 optimizer: answers worked out by hand, the separate recheck, and refusals."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import cvxpy as cp
import numpy as np
import pytest

from portfolio_optimization.contracts import (
    FloatArray,
    OptimizationError,
    PortfolioProblem,
    one_way_turnover,
)
from portfolio_optimization.cvxpy_models import mean_variance, optimize_mean_variance
from portfolio_optimization.verification import allowed_gap, optimality_gap


def _problem(
    returns: list[float], covariance: list[list[float]] | FloatArray, **changes: Any
) -> PortfolioProblem:
    values: dict[str, Any] = {
        "instrument_ids": tuple(range(len(returns))),
        "expected_returns": np.array(returns),
        "covariance": np.array(covariance),
        "risk_aversion": 5.0,
        "max_weight": 1.0,
        "cost_per_side": 0.0005,
    }
    if changes.get("previous_weights") is not None:
        changes["previous_weights"] = np.array(changes["previous_weights"])
    return PortfolioProblem(**(values | changes))


def _two_assets(**changes: Any) -> PortfolioProblem:
    """Asset 1 returns 0.5% more than asset 2.

    With ``w2 = 1 - w1``, the best ``w1`` without costs is

        ((r1 - r2) / risk_aversion + v2 - c12) / (v1 + v2 - 2 c12)
        = (0.005 / 5 + 0.002 - 0.0005) / (0.003 + 0.002 - 0.001) = 0.0025 / 0.004 = 62.5%

    Moving weight between the assets costs 0.1%: a sale and a purchase at 0.05% each. The extra 0.5%
    is then worth 0.4% to a buyer of asset 1, who stops at 0.0023 / 0.004 = 57.5%, and 0.6% to a
    seller, who stops at 0.0027 / 0.004 = 67.5%. Between those two, no trade pays.
    """

    return _problem([0.015, 0.010], [[0.003, 0.0005], [0.0005, 0.002]], **changes)


def _three_assets(**changes: Any) -> PortfolioProblem:
    """No expected returns and no correlation, so weights go as 1 / variance: 500 : 333 : 167.

    With costs and holdings of 30%, 34% and 36%, asset 2 stays at 34%. Assets 1 and 3 share the
    other 66% and trade until the risk saved is worth the 0.1% cost:

        5 (0.006 w3 - 0.002 w1) = 0.001 with w3 = 0.66 - w1, so w1 = 0.0188 / 0.04 = 47%

    Trading asset 2 would save only 0.04% against asset 1 and 0.06% against asset 3.
    """

    return _problem([0.0, 0.0, 0.0], np.diag([0.002, 0.003, 0.006]), **changes)


HAND_WORKED = {
    "two assets, first purchase is free": (_two_assets(), [0.625, 0.375]),
    "buying stops when the cost exceeds the gain": (
        _two_assets(previous_weights=[0.3, 0.7]),
        [0.575, 0.425],
    ),
    "selling stops when the cost exceeds the gain": (
        _two_assets(previous_weights=[0.9, 0.1]),
        [0.675, 0.325],
    ),
    "no trade when none pays": (_two_assets(previous_weights=[0.6, 0.4]), [0.6, 0.4]),
    # Both assets are bought up to their best weights, and buying either costs the same.
    "cash is spent as if there were no cost": (
        _two_assets(previous_weights=[0.3, 0.3]),
        [0.625, 0.375],
    ),
    # Asset 1 gets the cash. Its last 2.5 points would need a sale that is not worth 0.1%.
    "nothing is sold when cash is nearly enough": (
        _two_assets(previous_weights=[0.3, 0.4]),
        [0.6, 0.4],
    ),
    # The cash brings asset 1 to 40%. Up to 57.5% it is worth a sale of asset 2.
    "cash first, then a sale": (_two_assets(previous_weights=[0.3, 0.6]), [0.575, 0.425]),
    "the limit holds": (_two_assets(max_weight=0.6), [0.6, 0.4]),
    "costs do not excuse breaking the limit": (
        _two_assets(max_weight=0.6, previous_weights=[0.9, 0.1]),
        [0.6, 0.4],
    ),
    "three assets by inverse variance": (_three_assets(), [1 / 2, 1 / 3, 1 / 6]),
    "what a limit frees is shared 2 to 1": (
        _three_assets(max_weight=0.45),
        [0.45, 0.55 * 2 / 3, 0.55 / 3],
    ),
    "three assets with costs": (
        _three_assets(previous_weights=[0.30, 0.34, 0.36]),
        [0.47, 0.34, 0.19],
    ),
    # At 62.5% and 37.5%, adding weight to asset 1 or 2 is worth 0.47%, so -2% attracts nothing.
    "no short position in a losing asset": (
        _problem([0.015, 0.010, -0.02], [[0.003, 0.0005, 0], [0.0005, 0.002, 0], [0, 0, 0.004]]),
        [0.625, 0.375, 0.0],
    ),
}


@pytest.mark.parametrize("case", HAND_WORKED)
def test_optimizer_matches_answers_worked_out_by_hand(case: str) -> None:
    problem, expected = HAND_WORKED[case]
    target = optimize_mean_variance(problem)

    np.testing.assert_allclose(target.weights, expected, rtol=0, atol=1e-7)
    if problem.previous_weights is None:
        assert target.turnover is None
    else:
        turnover = one_way_turnover(np.array(expected), problem.previous_weights)
        assert target.turnover == pytest.approx(turnover, abs=1e-7)


@pytest.mark.parametrize("case", HAND_WORKED)
def test_recheck_finds_nothing_better_than_the_hand_worked_answers(case: str) -> None:
    """The recheck is right on its own, without the solver."""

    problem, expected = HAND_WORKED[case]
    assert optimality_gap(problem, np.array(expected)) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("risk_aversion", [5.0, 1_000.0, 100_000.0])
def test_recheck_is_equally_strict_at_any_risk_aversion(risk_aversion: float) -> None:
    """Weights may be off by 0.00001 percentage points, but not by 0.0001."""

    problem = _two_assets(risk_aversion=risk_aversion)
    best = (0.005 / risk_aversion + 0.0015) / 0.004
    for error, allowed in ((1e-7, True), (1e-6, False)):
        weights = np.array([best + error, 1.0 - best - error])
        assert (optimality_gap(problem, weights) <= allowed_gap(problem)) is allowed


def test_solver_gets_the_whole_objective_times_the_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """At 57.5% and 42.5%, bought from 30% and 70%, the objective worked out by hand is

        return 1.2875% - risk 2.5 * 0.0015975 = 0.399375% - cost 0.05% * 0.55 = 0.0275%

    which is 0.860625%, so the solver must see 86.0625.
    """

    solve, seen = cp.Problem.solve, []
    monkeypatch.setattr(
        cp.Problem, "solve", lambda model, **given: (seen.append(model), solve(model, **given))
    )
    optimize_mean_variance(_two_assets(previous_weights=[0.3, 0.7]))
    assert seen[0].value == pytest.approx(86.0625, abs=1e-6)


def _twenty_assets(rng: np.random.Generator, **changes: Any) -> PortfolioProblem:
    loadings = rng.normal(0, 0.03, size=(20, 3))
    covariance = loadings @ loadings.T + np.diag(rng.uniform(1e-5, 2e-3, 20))
    values = {"max_weight": 0.25, "previous_weights": np.full(20, 0.05)}
    return _problem(list(rng.normal(0, 0.003, 20)), covariance, **(values | changes))


@pytest.mark.parametrize("held", [0.05, 0.03])  # Fully invested, and with 40% cash.
def test_recheck_never_understates_a_better_portfolio(held: float) -> None:
    """No random portfolio may improve on another by more than the recheck says is possible."""

    def objective(problem: PortfolioProblem, weights: FloatArray) -> float:
        risk = weights @ problem.covariance @ weights
        cost = problem.cost_per_side * np.abs(weights - held).sum()
        gain = problem.expected_returns @ weights
        return float(gain - problem.risk_aversion / 2 * risk - cost)

    rng = np.random.default_rng(0)
    for _ in range(50):
        problem = _twenty_assets(rng, max_weight=1.0, previous_weights=np.full(20, held))
        current, *others = rng.dirichlet(np.full(20, 0.3), size=21)
        improvement = max(objective(problem, other) for other in others)
        improvement -= objective(problem, current)
        assert improvement <= optimality_gap(problem, current)


def test_scale_factor_does_not_change_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _twenty_assets(np.random.default_rng(1))
    expected = optimize_mean_variance(problem).weights
    for scale in (1_000.0, 100_000.0):
        monkeypatch.setattr(mean_variance, "OBJECTIVE_SCALE", scale)
        weights = optimize_mean_variance(problem).weights
        np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-6)


def test_same_problem_gives_the_same_bits() -> None:
    problem = _twenty_assets(np.random.default_rng(2))
    first, second = optimize_mean_variance(problem), optimize_mean_variance(problem)
    np.testing.assert_array_equal(first.weights, second.weights)


def test_returns_implied_by_a_portfolio_give_it_back() -> None:
    """The default expected returns rely on this: implied by equal weight means equal weight."""

    base = _twenty_assets(np.random.default_rng(3), previous_weights=None)
    held = np.random.default_rng(4).dirichlet(np.full(20, 5.0))
    implied = base.risk_aversion * base.covariance @ held
    target = optimize_mean_variance(_problem(list(implied), base.covariance, max_weight=0.25))
    np.testing.assert_allclose(target.weights, held, rtol=0, atol=1e-6)


def test_traces_left_by_the_last_solve_do_not_stop_the_next_one() -> None:
    """A solve leaves weights near 1e-10 in assets it does not want.

    With a solver tolerance of that size, two in three of these rebalances were refused.
    """

    rng = np.random.default_rng(0)
    for _ in range(20):
        problem = _twenty_assets(rng, previous_weights=None)
        best = optimize_mean_variance(problem).weights
        held = np.where(best < 1e-6, 1e-10, best * np.exp(rng.normal(0, 0.04, 20)))
        optimize_mean_variance(replace(problem, previous_weights=held / held.sum()))


@pytest.mark.parametrize("risk_aversion", [0.001, 100_000.0])
def test_extreme_risk_aversion_is_solved(risk_aversion: float) -> None:
    """The settings allow up to 1,000, times a stress multiplier of up to 100."""

    rng = np.random.default_rng(0)
    for _ in range(20):
        optimize_mean_variance(_twenty_assets(rng, risk_aversion=risk_aversion))


def test_identical_assets_are_handled() -> None:
    """Two copies of one asset make the covariance singular; together they still get 40%."""

    covariance = [[0.003, 0.003, 0.0], [0.003, 0.003, 0.0], [0.0, 0.0, 0.002]]
    weights = optimize_mean_variance(_problem([0.0, 0.0, 0.0], covariance)).weights
    assert weights[0] + weights[1] == pytest.approx(0.4, abs=1e-6)


@pytest.fixture
def solver_log(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    with caplog.at_level(logging.INFO, logger=mean_variance.logger.name):
        yield caplog


@pytest.mark.parametrize(
    ("settings", "status"),
    [
        ({"max_iter": 1}, "user_limit"),
        # The same early stop, with the solver told to call a very rough answer good enough.
        (
            {"max_iter": 1} | dict.fromkeys(["reduced_tol_gap_abs", "reduced_tol_feas"], 1e3),
            "optimal_inaccurate",
        ),
    ],
)
def test_unfinished_answers_are_refused_and_logged(
    settings: dict[str, float],
    status: str,
    monkeypatch: pytest.MonkeyPatch,
    solver_log: pytest.LogCaptureFixture,
) -> None:
    """After one iteration the weights already sum to one, but are 54% and 46%, not 62.5%."""

    solve = cp.Problem.solve
    monkeypatch.setattr(
        cp.Problem, "solve", lambda model, **given: solve(model, **(given | settings))
    )
    with (
        pytest.warns(UserWarning, match="inaccurate"),
        pytest.raises(OptimizationError, match=status),
    ):
        optimize_mean_variance(_two_assets())
    assert f"status={status}" in solver_log.text


def test_solver_crash_is_refused_and_logged(
    monkeypatch: pytest.MonkeyPatch, solver_log: pytest.LogCaptureFixture
) -> None:
    def crash(model: cp.Problem, **settings: object) -> None:
        raise cp.SolverError("Solver 'CLARABEL' failed.")

    monkeypatch.setattr(cp.Problem, "solve", crash)
    with pytest.raises(OptimizationError, match="solver_error"):
        optimize_mean_variance(_two_assets())
    assert "status=solver_error" in solver_log.text


def test_successful_solves_are_logged(solver_log: pytest.LogCaptureFixture) -> None:
    optimize_mean_variance(_two_assets())
    assert "status=optimal" in solver_log.text


def test_wrong_formula_is_caught_although_the_solver_is_satisfied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With half the trading cost, buying stops at 60% instead of 57.5%, and the status is fine."""

    norm = cp.norm1
    monkeypatch.setattr(cp, "norm1", lambda change: norm(change) / 2)
    problem = _two_assets(previous_weights=[0.3, 0.7])
    with pytest.raises(OptimizationError, match="could be better"):
        optimize_mean_variance(problem)
    assert optimality_gap(problem, np.array([0.6, 0.4])) > 1000 * allowed_gap(problem)
