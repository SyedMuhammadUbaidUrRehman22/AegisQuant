"""What the kill switch, a liquidation and a recovery did to the account, for the report."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime

import numpy as np

from execution_engine.contracts import Fill
from execution_engine.evaluation.account import AccountRun, Judgement
from execution_engine.evaluation.costs import cost_in_dollars, dollars_traded
from execution_engine.evaluation.history import MarketHistory
from monte_carlo.contracts import FloatArray
from portfolio_optimization.evaluation.measures import Measures, measure
from risk_engine.contracts import Outcome

WHOLE_TIME = "all"


@dataclass(frozen=True)
class TripReport:
    day: date
    drawdown: float


@dataclass(frozen=True)
class LiquidationReport:
    """``drawdown`` is that of the trip behind it. ``cost`` and ``market_move`` are dollars:
    spread and impact, and what prices fell between the start and the fills. ``ended`` is None if it
    was still selling at the end of the run."""

    started: date
    drawdown: float
    ended: date | None
    outcome: str
    reason: str
    dollars_sold: float
    cost: float
    market_move: float


@dataclass(frozen=True)
class RecoveryReport:
    """``dollars_traded`` and ``cost`` belong to the first portfolio that was bought afterwards;
    both are zero if none was."""

    day: date
    drawdown: float
    dollars_traded: float
    cost: float


@dataclass(frozen=True)
class RunReport:
    """One run of a strategy. ``measures`` has one entry per period; the period ``all`` is the whole
    time. ``sessions_halted`` began without permission to trade a portfolio."""

    measures: dict[str, Measures]
    sessions_halted: int
    trips: tuple[TripReport, ...]
    liquidations: tuple[LiquidationReport, ...]
    recoveries: tuple[RecoveryReport, ...]
    judgements: tuple[Judgement, ...]

    def count(self, outcome: Outcome) -> int:
        return sum(item.outcome == outcome for item in self.judgements)


@dataclass(frozen=True, eq=False)
class DailyFigures:
    """Decimals for each session of the history: the return after costs, the one-way turnover and
    the cost. All are 0 outside of the run."""

    returns: FloatArray
    turnover: FloatArray
    cost: FloatArray


def daily_figures(run: AccountRun, market: MarketHistory) -> DailyFigures:
    values = run.values
    returns, turnover, cost = np.zeros((3, len(values)))
    days = slice(run.first + 1, run.sessions.stop)
    returns[days] = values[days] / values[run.first : run.sessions.stop - 1] - 1.0
    row = {stamp: number for number, stamp in enumerate(market.panel.sessions)}
    for order in run.orders:
        for fill in order.fills:
            session = row[fill.session]
            # Half of what is bought and sold, as in Stage 6.
            turnover[session] += dollars_traded((fill,)) / 2.0 / values[session]
            cost[session] += cost_in_dollars((fill,)) / values[session]
    return DailyFigures(returns, turnover, cost)


def measure_periods(
    figures: DailyFigures,
    sessions: range,
    cash: FloatArray,
    market: MarketHistory,
    crises: Mapping[str, tuple[date, date]],
) -> dict[str, Measures]:
    """``cash`` holds the daily returns of the cash stand-in."""

    periods = {WHOLE_TIME: list(sessions)} | {
        name: [session for session in sessions if first <= market.day(session) <= last]
        for name, (first, last) in crises.items()
    }
    return {
        name: measure(figures.returns[rows], cash[rows], figures.turnover[rows], figures.cost[rows])
        for name, rows in periods.items()
    }


def describe_run(
    run: AccountRun,
    market: MarketHistory,
    cash: FloatArray,
    crises: Mapping[str, tuple[date, date]],
) -> RunReport:
    figures = daily_figures(run, market)
    return RunReport(
        measures=measure_periods(figures, run.sessions, cash, market, crises),
        sessions_halted=len(run.halted),
        trips=tuple(TripReport(_day(trip.session), trip.drawdown) for trip in run.trips),
        liquidations=_describe_liquidations(run),
        recoveries=tuple(
            RecoveryReport(
                item.day,
                item.drawdown,
                dollars_traded(_fills_of(run, item.rebought)),
                cost_in_dollars(_fills_of(run, item.rebought)),
            )
            for item in run.recoveries
        ),
        judgements=run.judgements,
    )


def _describe_liquidations(run: AccountRun) -> tuple[LiquidationReport, ...]:
    drawdowns = {trip.session: trip.drawdown for trip in run.trips}
    decided = {item.state.order.order_key: item.state.order.decision_price for item in run.orders}
    reports = []
    for number, item in enumerate(run.liquidations):
        result = run.results[number] if number < len(run.results) else None
        fills = _fills_of(run, item.liquidation_key)
        reports.append(
            LiquidationReport(
                started=_day(item.session),
                drawdown=drawdowns[item.session],
                ended=None if result is None else _day(result.session),
                outcome="still selling" if result is None else result.outcome,
                reason="the run ended first" if result is None else result.reason,
                dollars_sold=dollars_traded(fills),
                cost=cost_in_dollars(fills),
                market_move=sum(
                    fill.quantity * (decided[fill.order_key] - fill.market_price) for fill in fills
                ),
            )
        )
    return tuple(reports)


def _fills_of(run: AccountRun, source_key: str | None) -> Sequence[Fill]:
    return [
        fill
        for item in run.orders
        if item.state.order.source_key == source_key
        for fill in item.fills
    ]


def _day(stamp: datetime) -> date:
    return stamp.astimezone(UTC).date()
