"""Hold one strategy from trade to trade: prices move its weights, and trades cost money.

Sessions are rows of ``values``, the daily log returns. A decision at the close of session ``d``
knows the returns up to ``d`` and is traded at the close of ``d + 1``. The new weights therefore
earn the returns from session ``d + 2`` on.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from portfolio_optimization.contracts import (
    FloatArray,
    drift_weights,
    one_way_turnover,
    trading_cost,
)
from portfolio_optimization.evaluation import protocol

# Weights to buy, given the session of the decision and the holdings at its close (None at first).
Decide = Callable[[int, FloatArray | None], FloatArray]


@dataclass(frozen=True, eq=False)
class Simulation:
    """``targets`` holds the weights bought at the close of each session in ``trades``.

    ``returns``, ``turnover`` and ``cost`` have one entry per session, from ``first_session`` on.
    Returns are simple and after costs. A trade's turnover and cost belong to the session at whose
    close it happened, so they are zero on most sessions.
    """

    trades: tuple[int, ...]
    targets: FloatArray
    first_session: int
    returns: FloatArray
    turnover: FloatArray
    cost: FloatArray

    def holdings(self, values: FloatArray, session: int) -> FloatArray:
        """Weights after the close of ``session``, including a trade at that close."""

        if session < self.trades[0]:
            raise ValueError("nothing is held before the first trade")
        last = bisect_right(self.trades, session) - 1
        return drift_weights(self.targets[last], values[self.trades[last] + 1 : session + 1])


def simulate(values: FloatArray, decisions: Sequence[int], decide: Decide) -> Simulation:
    """Follow ``decide`` from decision to decision, with the protocol's timing and costs.

    The last portfolio is held for a full holding period. The first purchase is free.
    """

    trades = tuple(decision + protocol.EXECUTION_DELAY_SESSIONS for decision in decisions)
    first, stop = trades[0] + 1, trades[-1] + 1 + protocol.HOLDING_SESSIONS
    returns, turnover, cost = np.zeros((3, stop))
    targets = [decide(decisions[0], None)]
    for number, trade in enumerate(trades):
        if number > 0:
            weights, since = targets[-1], trades[number - 1] + 1
            decision = decisions[number]
            target = decide(decision, drift_weights(weights, values[since : decision + 1]))
            sold = drift_weights(weights, values[since : trade + 1])
            turnover[trade] = one_way_turnover(target, sold)
            cost[trade] = trading_cost(turnover[trade], protocol.COST_PER_SIDE)
            returns[trade] = (1.0 + returns[trade]) * (1.0 - cost[trade]) - 1.0
            targets.append(target)
        end = stop if number == len(trades) - 1 else trades[number + 1] + 1
        weights = targets[-1] / targets[-1].sum()
        value = np.exp(values[trade + 1 : end].cumsum(axis=0)) @ weights
        returns[trade + 1 : end] = value / np.append(1.0, value[:-1]) - 1.0
    return Simulation(
        trades, np.array(targets), first, returns[first:], turnover[first:], cost[first:]
    )
