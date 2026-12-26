"""Long-only mean-variance optimization with trading costs, solved by Clarabel through CVXPY."""

from __future__ import annotations

import logging

import cvxpy as cp
import numpy as np

from portfolio_optimization.contracts import (
    OBJECTIVE_SCALE,
    SOLVER_TOLERANCE,
    OptimizationError,
    PortfolioProblem,
    TargetPortfolio,
    to_target_portfolio,
)
from portfolio_optimization.verification import MAX_OPTIMALITY_GAP, optimality_gap

logger = logging.getLogger(__name__)


def optimize_mean_variance(problem: PortfolioProblem) -> TargetPortfolio:
    """The best portfolio for the objective and limits in ``contracts``.

    Raises ``OptimizationError`` unless the solver reports ``optimal`` and a separate check confirms
    that no allowed portfolio is noticeably better. A solver that stops early still returns
    plausible weights, so its status alone decides whether they are looked at.
    """

    weights = cp.Variable(len(problem.instrument_ids))
    # The contract has already checked that the covariance is positive semidefinite.
    risk = cp.quad_form(weights, problem.covariance, assume_PSD=True)
    objective = problem.expected_returns @ weights - problem.risk_aversion / 2.0 * risk
    if problem.previous_weights is not None:
        objective -= problem.cost_per_side * cp.norm1(weights - problem.previous_weights)
    limits = [cp.sum(weights) == 1, weights >= 0, weights <= problem.max_weight]
    model = cp.Problem(cp.Maximize(OBJECTIVE_SCALE * objective), limits)

    status = _solve(model)
    logger.info("portfolio.solver_finished status=%s", status)
    if status != cp.OPTIMAL:
        raise OptimizationError(f"the solver stopped with status {status!r} instead of 'optimal'")

    target = to_target_portfolio(problem, np.asarray(weights.value, dtype=np.float64))
    gap = optimality_gap(problem, target.weights)
    if not gap <= MAX_OPTIMALITY_GAP:
        raise OptimizationError(
            f"another portfolio could be better by {gap:.3g} per holding period, "
            f"more than the {MAX_OPTIMALITY_GAP:g} allowed for rounding"
        )
    return target


def _solve(model: cp.Problem) -> str:
    """Solve ``model`` and return the status, also when CVXPY raises because the solver failed."""

    try:
        model.solve(
            solver=cp.CLARABEL,
            tol_gap_abs=SOLVER_TOLERANCE,
            tol_gap_rel=SOLVER_TOLERANCE,
            tol_feas=SOLVER_TOLERANCE,
        )
    except cp.SolverError:
        return str(cp.SOLVER_ERROR)
    return str(model.status)
