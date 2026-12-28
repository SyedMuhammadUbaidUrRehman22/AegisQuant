"""Follow one strategy close by close, with or without the risk engine.

Timing and costs are those of Stage 6's evaluation. A portfolio decided at the close of session
``d`` is traded at the close of ``d + 1`` and earns returns from ``d + 2`` on. The first purchase is
free. Sessions are rows of a ``ReturnPanel``.

With the engine, a vetoed portfolio is not traded, so the holdings move on with prices. The kill
switch is followed at every close, and a fixed rule stands in for the person who resets it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date

import numpy as np

from monte_carlo.calibration import ReturnPanel
from portfolio_optimization.contracts import FloatArray, one_way_turnover, trading_cost
from portfolio_optimization.evaluation import protocol as stage_6
from risk_engine.contracts import LimitCheck, Outcome
from risk_engine.evaluation import protocol
from risk_engine.kill_switch import KillSwitch

# Weights to buy, given the session of the decision and the holdings at its close, None if there are
# none.
Propose = Callable[[int, FloatArray | None], FloatArray]
# What the engine says about such weights, given also the kill switch after the same close.
Judge = Callable[
    [int, FloatArray, FloatArray | None, KillSwitch], tuple[Outcome, tuple[LimitCheck, ...]]
]


@dataclass(frozen=True)
class Judgement:
    """The engine's answer to the portfolio of one date, with every check that did not pass."""

    day: date
    outcome: Outcome
    failed: tuple[LimitCheck, ...]


@dataclass(frozen=True)
class ReplayedTrip:
    """``reset`` is the decision date on which the block ended, None if it never did."""

    day: date
    drawdown: float
    reset: date | None


@dataclass(frozen=True, eq=False)
class Replay:
    """What a strategy held and earned.

    The arrays have one row or entry per session of the panel. ``weights`` are those after the close
    and after a trade at that close. ``returns`` are simple and after costs. The turnover and cost
    of a trade belong to the session at whose close it happened. Everything is zero while nothing is
    held. ``sessions`` are those that the evaluation measures: from the one after the first trade to
    the end of the last holding period.
    """

    sessions: range
    weights: FloatArray
    returns: FloatArray
    turnover: FloatArray
    cost: FloatArray
    judgements: tuple[Judgement, ...]
    trips: tuple[ReplayedTrip, ...]


def replay(panel: ReturnPanel, decisions: Sequence[int], propose: Propose, judge: Judge) -> Replay:
    """Follow the strategy through ``decisions``.

    A run without the engine needs a ``judge`` that accepts everything. Its trips then only say when
    the kill switch would have tripped.
    """

    growth = np.exp(panel.values)
    weights = np.zeros_like(growth)
    returns, turnover, cost = np.zeros((3, len(growth)))
    judgements: list[Judgement] = []
    trips: list[ReplayedTrip] = []
    held: FloatArray | None = None
    orders: dict[int, FloatArray] = {}  # Accepted weights, by the session of their trade.
    switch, tripped_at = KillSwitch(), 0

    delay = stage_6.EXECUTION_DELAY_SESSIONS
    stop = decisions[-1] + delay + 1 + stage_6.HOLDING_SESSIONS
    for session in range(decisions[0], stop):
        day = panel.sessions[session].astimezone(UTC).date()
        if held is not None:
            value = held * growth[session]
            returns[session] = value.sum() - 1.0
            held = value / value.sum()
        if session in orders:
            target = orders[session]
            if held is not None:
                turnover[session] = one_way_turnover(target, held)
                cost[session] = trading_cost(turnover[session], stage_6.COST_PER_SIDE)
                returns[session] = (1.0 + returns[session]) * (1.0 - cost[session]) - 1.0
            held = target / target.sum()
        if held is not None:
            weights[session] = held

        blocked = switch.trip is not None
        switch = switch.after_close(
            panel.sessions[session], float(returns[session]), protocol.LIMITS.max_drawdown
        )
        if switch.trip is not None and not blocked:
            tripped_at = session
            trips.append(ReplayedTrip(day, switch.trip.drawdown, reset=None))

        if session in decisions:
            if switch.trip is not None and session - tripped_at >= protocol.RESET_AFTER_SESSIONS:
                switch = switch.reset()
                trips[-1] = replace(trips[-1], reset=day)
            target = propose(session, held)
            outcome, checks = judge(session, target, held, switch)
            failed = tuple(check for check in checks if check.result != "passed")
            judgements.append(Judgement(day, outcome, failed))
            if outcome != "vetoed":
                orders[session + delay] = target
    return Replay(
        range(decisions[0] + delay + 1, stop),
        weights,
        returns,
        turnover,
        cost,
        tuple(judgements),
        tuple(trips),
    )
