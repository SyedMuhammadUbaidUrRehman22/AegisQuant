"""Check, without the solver, that a portfolio is the best one allowed.

A solver reports ``optimal`` for the problem it was given, even if that problem was written down
wrongly. This check uses only NumPy and the objective defined in ``contracts``.
"""

from __future__ import annotations

import numpy as np

from portfolio_optimization.contracts import FloatArray, PortfolioProblem

# Correct answers stay below 1e-12 on real data and below 2e-9 at the most extreme settings allowed.
# A wrong formula, such as half the trading cost, typically gives 5e-5 or more.
MAX_OPTIMALITY_GAP = 1e-8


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
