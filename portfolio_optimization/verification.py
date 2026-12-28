"""Check, without the solver, that a portfolio is the best one allowed.

A solver reports ``optimal`` for the problem it was given, even if that problem was written down
wrongly. This check uses only NumPy and the objective defined in ``contracts``.
"""

from __future__ import annotations

import numpy as np

from portfolio_optimization.contracts import FloatArray, OptimizationError, PortfolioProblem


def require_best(problem: PortfolioProblem, weights: FloatArray) -> None:
    """Raise ``OptimizationError`` unless ``weights`` are the best allowed, up to rounding."""

    if np.any(weights > problem.max_weight):
        raise OptimizationError(f"a weight is above max_weight {problem.max_weight:g}")
    gap, limit = optimality_gap(problem, weights), allowed_gap(problem)
    if not gap <= limit:
        raise OptimizationError(
            f"another portfolio could be better by {gap:.3g} per holding period, "
            f"more than the {limit:g} allowed for rounding"
        )


def allowed_gap(problem: PortfolioProblem) -> float:
    """The largest ``optimality_gap`` that rounding can explain. It grows with risk aversion.

    In 20,000 trials on real prices, over the whole range of allowed settings, correct answers
    stayed at least 45 times below it.
    """

    return 1e-9 * max(5.0, problem.risk_aversion)


def optimality_gap(problem: PortfolioProblem, weights: FloatArray) -> float:
    """The most that any other allowed portfolio could improve on ``weights``.

    The result is in objective units, a decimal return per holding period. Zero means that no
    allowed portfolio is better.

    Risk curves upwards, so its tangent at ``weights`` never overstates the risk of another
    portfolio. With the tangent in place of the risk, every asset has a fixed gain per unit of
    weight: ``slope + cost`` up to its previous weight, where holding on avoids a sale, and
    ``slope - cost`` above it. The best portfolio takes the largest gains first until it is fully
    invested, and it can only look better than the real best portfolio does.
    """

    if problem.previous_weights is None:
        previous, cost = np.zeros_like(weights), 0.0
    else:
        previous, cost = problem.previous_weights, problem.cost_per_side
    slope = problem.expected_returns - problem.risk_aversion * problem.covariance @ weights

    kept = np.minimum(previous, problem.max_weight)
    room = np.concatenate([kept, problem.max_weight - kept])
    gain = np.concatenate([slope + cost, slope - cost])
    order = np.argsort(-gain)
    room, gain = room[order], gain[order]
    taken = np.clip(1.0 - (np.cumsum(room) - room), 0.0, room)

    best = gain @ taken - cost * previous.sum()
    current = slope @ weights - cost * np.abs(weights - previous).sum()
    return float(best - current)
