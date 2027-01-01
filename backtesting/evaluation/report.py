"""Compare the eight strategies over a finished run, and write down what comes out.

The database is only read, and the accounts are kept in memory. This is description, not a test:
the protocol's one statistical test is the one with the shifted regime signal.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, select

from backtesting.contracts import settings_hash
from backtesting.evaluation import protocol
from backtesting.evaluation.accounts import Forecast, StrategyRun, follow, read_known
from backtesting.evaluation.measures import (
    Confidence,
    Interval,
    Performance,
    best_by_luck,
    judge_ratios,
    perform,
)
from config.settings import Settings
from data_pipeline.ingestion.service import code_state
from data_pipeline.schema.tables import ingestion_runs
from execution_engine.evaluation.history import MarketHistory
from execution_engine.evaluation.replays import daily_figures
from execution_engine.evaluation.rules import EngineRules
from execution_engine.market import read_bars
from execution_engine.tables import account_values
from monte_carlo.calibration import ReturnPanel
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.report import CASH_SYMBOL, WHOLE_TIME
from portfolio_optimization.service import Strategy

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reports"
DEFAULT_STRATEGY = protocol.STRATEGIES[0]
CRISES = {name: stage_6.EXIT_PERIODS[name] for name in ("covid", "rate_hikes")}
CASH, VAR = "cash", "var"
_HALF_A_CENT = 0.005


class ValuesDiffer(Exception):
    """The account in memory is not that of the run, so the comparison cannot be trusted."""


@dataclass(frozen=True)
class Event:
    day: date
    text: str

    def __str__(self) -> str:
        return f"{self.day} {self.text}"


@dataclass(frozen=True)
class StrategyReport:
    """``performance`` has one entry per period; the period ``all`` is the whole time, which is the
    only one with a ``confidence``.

    ``exposure`` holds averages over all closes of a calendar year and of the whole time: the share
    of each group of instruments and of cash in the account, and the one-day VaR at 99%.
    ``halted`` counts the sessions that began without permission to trade a portfolio.
    """

    performance: dict[str, Performance]
    confidence: Confidence
    exposure: dict[str, dict[str, float]]
    highest_var: float
    halted: int
    events: tuple[Event, ...]


@dataclass(frozen=True)
class EvaluationReport:
    """``code`` made this report, and ``loaded_by`` loaded the prices of the run behind it.

    At ``compared_closes``, the account of the default strategy had the same value in memory as in
    the database.
    """

    code: str
    uncommitted: bool
    loaded_by: tuple[str, ...]
    data_hash: str
    settings_hash: str
    decisions: int
    first_return: date
    last_return: date
    compared_closes: int
    best_by_luck: float
    strategies: dict[str, StrategyReport]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=date.isoformat, allow_nan=False) + "\n"

    def to_markdown(self) -> str:
        whole = {name: item.performance[WHOLE_TIME] for name, item in self.strategies.items()}
        best = max(whole, key=lambda name: whole[name].sharpe_ratio)
        deflated = self.strategies[best].confidence.deflated_sharpe_ratio
        default = self.strategies[DEFAULT_STRATEGY]
        lines = [
            "# Walk-forward backtest",
            "",
            f"{self.decisions} decisions and {whole[best].sessions:,} daily returns, from "
            f"{self.first_return} to {self.last_return}, after costs.",
            "",
            f"- Code of this report: `{self.code}`"
            + (", with changes that are not committed" if self.uncommitted else ""),
            f"- Prices of the run loaded by: {', '.join(f'`{item}`' for item in self.loaded_by)}",
            f"- Returns: `{self.data_hash}`",
            f"- Settings: `{self.settings_hash}`",
            f"- `{DEFAULT_STRATEGY}` is the run on the database. Its account in memory had the "
            f"same value at all {self.compared_closes:,} closes, to the cent.",
            "",
            "## Whole time, per year",
            "",
            *_whole_time_table(self.strategies),
            "",
            f"**The best of the {len(self.strategies)} is `{best}`.** The confidence that its true "
            f"Sharpe ratio is above {self.best_by_luck:.2f} is {deflated:.0%}. That is the ratio "
            f"which the best of {len(self.strategies)} strategies without any skill would reach by "
            'luck. The column "better than luck" shows the same for each strategy. The ranges hold '
            "the true ratio about 95% of the time. A worst drawdown happens once, so it has none.",
        ]
        for period, (first, last) in CRISES.items():
            found = {name: item.performance.get(period) for name, item in self.strategies.items()}
            shown = {name: item for name, item in found.items() if item is not None}
            if shown:
                lines += [
                    "",
                    f"## From {first} to {last}",
                    "",
                    *_period_table(shown),
                    "",
                    "Return and drawdown are those of the period, all else is per year. The period "
                    "is too short for a 95% range.",
                ]
        lines += [
            "",
            "## Exposure",
            "",
            "Average of all closes. Every single one is in `daily.csv`.",
            "",
            *_exposure_table(
                "Strategy",
                {f"`{name}`": item.exposure[WHOLE_TIME] for name, item in self.strategies.items()},
                {f"`{name}`": item.highest_var for name, item in self.strategies.items()},
            ),
            "",
            f"`{DEFAULT_STRATEGY}` by year:",
            "",
            *_exposure_table(
                "Year", {name: row for name, row in default.exposure.items() if name != WHOLE_TIME}
            ),
            "",
            "## Kill switch",
            "",
            "| Strategy | Sessions halted | What happened |",
            "| --- | --- | --- |",
            *(
                f"| `{name}` | {item.halted:,} "
                f"| {'<br>'.join(map(str, item.events)) or 'nothing'} |"
                for name, item in self.strategies.items()
            ),
        ]
        return "\n".join(lines) + "\n"


def _range(interval: Interval) -> str:
    return f"{interval[0]:.2f} to {interval[1]:.2f}"


def _whole_time_table(strategies: Mapping[str, StrategyReport]) -> list[str]:
    lines = [
        "| Strategy | Return | Volatility | Sharpe ratio | 95% range | Better than luck "
        "| Sortino ratio | 95% range | Worst drawdown | Turnover | Cost |",
        "| --- " * 11 + "|",
    ]
    for name, strategy in strategies.items():
        item, trust = strategy.performance[WHOLE_TIME], strategy.confidence
        lines.append(
            f"| `{name}` | {item.annual_return:.2%} | {item.volatility:.2%} "
            f"| {item.sharpe_ratio:.2f} | {_range(trust.sharpe_ratio)} "
            f"| {trust.deflated_sharpe_ratio:.0%} "
            f"| {item.sortino_ratio:.2f} | {_range(trust.sortino_ratio)} "
            f"| {item.worst_drawdown:.2%} | {item.annual_turnover:.0%} | {item.annual_cost:.3%} |"
        )
    return lines


def _period_table(found: Mapping[str, Performance]) -> list[str]:
    return [
        "| Strategy | Return | Volatility | Sharpe ratio | Sortino ratio | Worst drawdown "
        "| Turnover | Cost |",
        "| --- " * 8 + "|",
        *(
            f"| `{name}` | {item.total_return:.2%} | {item.volatility:.2%} "
            f"| {item.sharpe_ratio:.2f} | {item.sortino_ratio:.2f} | {item.worst_drawdown:.2%} "
            f"| {item.annual_turnover:.0%} | {item.annual_cost:.3%} |"
            for name, item in found.items()
        ),
    ]


def _exposure_table(
    label: str,
    rows: Mapping[str, Mapping[str, float]],
    highest_var: Mapping[str, float] | None = None,
) -> list[str]:
    columns = [name.capitalize() for name in next(iter(rows.values())) if name != VAR]
    columns += ["One-day VaR at 99%"] + ([] if highest_var is None else ["Highest VaR"])
    lines = [f"| {label} | {' | '.join(columns)} |", "| --- " * (len(columns) + 1) + "|"]
    for name, row in rows.items():
        cells = [f"{share:.1%}" for column, share in row.items() if column != VAR]
        cells.append(f"{row[VAR]:.2%}")
        if highest_var is not None:
            cells.append(f"{highest_var[name]:.2%}")
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return lines


def read_market(
    engine: Engine, symbols: Sequence[str], returns: ReturnPanel, first_close: datetime
) -> MarketHistory:
    """The bars behind ``returns``. They start with ``first_close``, which has no return."""

    closes = (first_close, *returns.sessions)
    bars = [read_bars(engine, returns.instrument_ids, close) for close in closes]
    return MarketHistory(tuple(symbols), returns, bars)


def evaluate(
    engine: Engine,
    settings: Settings,
    *,
    strategy: Strategy,
    forecast: Forecast,
    market: MarketHistory,
    dates: Sequence[datetime],
    end: datetime,
) -> tuple[EvaluationReport, str]:
    """The report on a finished run over ``dates``, and every close of every account as CSV.

    ``strategy`` is the one of the run, which is settled up to ``end``. Raises ``ValuesDiffer`` if
    the account in memory was ever worth something else than the one in the database.
    """

    row = {close: number for number, close in enumerate(market.panel.sessions)}
    known = {row[as_of]: read_known(engine, strategy, forecast, as_of) for as_of in dates}
    runs = {}
    for name in protocol.STRATEGIES:
        logger.info("backtest.compare strategy=%s", name)
        runs[name] = follow(name, market, known, end=row[end], settings=settings, strategy=strategy)
        if name == DEFAULT_STRATEGY:
            # First, because nothing else counts if this is wrong.
            compared = require_same_values(engine, market, runs[name])
    rules = EngineRules(market, settings.risk_engine, strategy.lookback_sessions)
    exposures = {name: _daily_exposure(run, rules) for name, run in runs.items()}
    measured = runs[DEFAULT_STRATEGY].account.sessions
    code, uncommitted = code_state()
    report = EvaluationReport(
        code=code,
        uncommitted=uncommitted,
        loaded_by=_loaded_by(engine),
        data_hash=market.panel.data_hash,
        settings_hash=settings_hash(settings),
        decisions=len(dates),
        first_return=market.day(measured[0]),
        last_return=market.day(measured[-1]),
        compared_closes=compared,
        best_by_luck=best_by_luck(len(runs), len(measured)),
        strategies={
            name: _describe(run, market, exposures[name], len(runs)) for name, run in runs.items()
        },
    )
    return report, _as_csv(runs, market, exposures)


def require_same_values(engine: Engine, market: MarketHistory, run: StrategyRun) -> int:
    """Compare the account in memory with that of the run at every close. Returns how many."""

    with engine.connect() as connection:
        rows = connection.execute(
            select(account_values.c.session, account_values.c.value).order_by(
                account_values.c.session
            )
        ).all()
    account = run.account
    sessions = range(account.first, account.sessions.stop)
    if [item.session for item in rows] != [market.panel.sessions[item] for item in sessions]:
        raise ValuesDiffer("the run on the database was not settled on the same sessions")
    for session, stored in zip(sessions, rows, strict=True):
        ours = float(account.values[session])
        if abs(ours - float(stored.value)) >= _HALF_A_CENT:
            raise ValuesDiffer(
                f"on {market.day(session)} the account in memory was worth ${ours:,.2f}, but that "
                f"of the run ${stored.value:,.2f}"
            )
    return len(rows)


def _daily_exposure(run: StrategyRun, rules: EngineRules) -> dict[str, FloatArray]:
    """By group, for cash and for the VaR: one value for each session of the history."""

    market, weights = rules.market, run.weights
    shares = {
        name: weights[:, np.isin(market.symbols, group.instruments)].sum(axis=1)
        for name, group in rules.settings.groups.items()
    }
    var = np.zeros(len(weights))
    for session in range(run.account.first, run.account.sessions.stop):
        held = zip(market.panel.instrument_ids, weights[session].tolist(), strict=True)
        # As for an account that is worth $1.
        exposure = rules.exposure(session, {item: share for item, share in held if share > 0})
        assert exposure is not None  # The first decision already needed as many returns.
        var[session] = exposure.var
    return shares | {CASH: 1.0 - weights.sum(axis=1), VAR: var}


def _describe(
    run: StrategyRun, market: MarketHistory, exposure: Mapping[str, FloatArray], strategies: int
) -> StrategyReport:
    account, figures = run.account, daily_figures(run.account, market)
    cash = np.expm1(market.panel.values[:, market.symbols.index(CASH_SYMBOL)])
    measured = list(account.sessions)
    periods = {WHOLE_TIME: measured} | {
        name: [item for item in measured if first <= market.day(item) <= last]
        for name, (first, last) in CRISES.items()
    }
    years: dict[str, list[int]] = {WHOLE_TIME: measured}
    for session in measured:
        years.setdefault(str(market.day(session).year), []).append(session)
    return StrategyReport(
        performance={
            name: perform(
                figures.returns[rows], cash[rows], figures.turnover[rows], figures.cost[rows]
            )
            for name, rows in periods.items()
            if rows
        },
        confidence=judge_ratios(figures.returns[measured] - cash[measured], strategies),
        exposure={
            year: {name: float(daily[rows].mean()) for name, daily in exposure.items()}
            for year, rows in years.items()
        },
        highest_var=float(exposure[VAR][measured].max()),
        halted=len(account.halted),
        events=_events(run, market),
    )


def _events(run: StrategyRun, market: MarketHistory) -> tuple[Event, ...]:
    """What the kill switch did, and the rule that stands in for a person."""

    account = run.account
    symbols = dict(zip(market.panel.instrument_ids, market.symbols, strict=True))
    events = [
        Event(_day(trip.session), f"tripped at a drawdown of {trip.drawdown:.1%}")
        for trip in account.trips
    ]
    for item in account.orders:
        order = item.state.order
        if order.purpose == "risk_reduction":
            sold = f"sold {order.quantity:,} shares of {symbols[order.instrument_id]}"
            events.append(Event(_day(order.decided_at), f"{sold}, which was above its limit"))
    events += [
        Event(item.day, f"recovered at a drawdown of {item.drawdown:.1%}")
        for item in account.recoveries
    ]
    return tuple(sorted(events, key=lambda event: event.day))


def _as_csv(
    runs: Mapping[str, StrategyRun],
    market: MarketHistory,
    exposures: Mapping[str, Mapping[str, FloatArray]],
) -> str:
    columns = list(exposures[DEFAULT_STRATEGY])
    lines = [",".join(["strategy", "session", "value", *columns])]
    for name, run in runs.items():
        for session in range(run.account.first, run.account.sessions.stop):
            shares = [f"{exposures[name][column][session]:.6f}" for column in columns]
            value = f"{run.account.values[session]:.2f}"
            lines.append(",".join([name, market.day(session).isoformat(), value, *shares]))
    return "\n".join(lines) + "\n"


def _loaded_by(engine: Engine) -> tuple[str, ...]:
    """The versions of the code that stored the prices, which is how a run begins."""

    runs = ingestion_runs.c
    found = select(runs.code_version).where(runs.status == "succeeded").distinct()
    with engine.connect() as connection:
        return tuple(sorted(connection.scalars(found)))


def _day(stamp: datetime) -> date:
    return stamp.astimezone(UTC).date()


def write_report(report: EvaluationReport, daily: str, output_dir: Path) -> dict[str, str]:
    """Write the report as Markdown and JSON and the closes as CSV. Returns where they are."""

    files = {
        "report.md": report.to_markdown(),
        "report.json": report.to_json(),
        "daily.csv": daily,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return {name: str(output_dir / name) for name in files}
