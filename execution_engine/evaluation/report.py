"""Run the Stage 8 evaluation protocol on the stored history and write down what comes out.

The database is only read. Orders are simulated in memory and nothing is stored.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine

from config import load_settings
from config.settings import ExecutionEngineSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.contracts import to_money
from execution_engine.evaluation import protocol
from execution_engine.evaluation.account import (
    AccountRun,
    Propose,
    Rules,
    Trade,
    follow,
    trade_session,
    trade_with_even_volume,
)
from execution_engine.evaluation.costs import (
    CostSummary,
    CostTest,
    LargeOrder,
    after_first_purchase,
    check_costs,
    largest_orders,
    summarize_costs,
)
from execution_engine.evaluation.history import MarketHistory, read_history
from execution_engine.evaluation.replays import (
    WHOLE_TIME,
    DailyFigures,
    RunReport,
    daily_figures,
    describe_run,
    measure_periods,
)
from execution_engine.evaluation.rules import (
    DrawdownRules,
    EngineRules,
    propose_equal_weight,
    propose_ewma,
)
from execution_engine.evaluation.second_calculation import account_values
from monte_carlo.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import SESSIONS_PER_YEAR, Measures
from portfolio_optimization.evaluation.report import CASH_SYMBOL
from portfolio_optimization.evaluation.simulation import simulate
from risk_engine.contracts import Outcome
from risk_engine.evaluation import protocol as stage_7

DEFAULT_OUTPUT_DIR = Path("data/reports/stage_8")
ASSUMED_VOLUME, EVEN_VOLUME = "assumed curve", "even volume"
STAGE_6, SIMULATED = "Stage 6's calculation", "simulated account"
# The two calculations of the account's value may differ by this share of it, which is $1 of
# $1,000,000. Only rounding to ``PRICE_STEP`` may cause a difference.
VALUE_TOLERANCE = 1e-6
_OUTCOMES: dict[Outcome, str] = {
    "accepted": "accepted with a warning",
    "accepted_reducing_risk": "accepted because it reduces risk",
    "vetoed": "vetoed",
}


class ValuesDiffer(Exception):
    """The second calculation of the account's value disagrees with the first."""


@dataclass(frozen=True)
class AgainstStage6:
    """The same target weights in the account and in Stage 6's calculation.

    Both start at the close of the first trades. ``largest_gap`` is that of the account's value to
    the other one, on ``gap_day``: -0.01 means that the account was worth 1% less.
    """

    measures: dict[str, Measures]
    largest_gap: float
    gap_day: date


@dataclass(frozen=True)
class ReplayReport:
    """One strategy in the three runs of the protocol."""

    first_return: date
    last_return: date
    runs: dict[str, RunReport]


@dataclass(frozen=True)
class EvaluationReport:
    """``sizes`` are by starting cash, ``schedules`` by the volume within the day and then by
    algorithm. ``largest_value_gap`` is the largest difference between the two calculations of the
    account's value in any run, as a share of it."""

    data_hash: str
    decisions: int
    test: CostTest
    conclusion: str
    sizes: dict[str, CostSummary]
    schedules: dict[str, dict[str, CostSummary]]
    largest_orders: tuple[LargeOrder, ...]
    against_stage_6: dict[str, AgainstStage6]
    replays: dict[str, ReplayReport]
    largest_value_gap: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=date.isoformat, allow_nan=False)

    def to_markdown(self) -> str:
        tested = next(iter(self.sizes.values()))
        lines = [
            f"{self.decisions} decisions. Data `{self.data_hash[:12]}`.",
            "",
            f"**{self.conclusion}.** The {tested.orders} orders of `{protocol.TESTED_STRATEGY}` "
            f"after the first purchase cost {self.test.cost:.4%} of the dollars traded. The bounds "
            f"are {self.test.lowest:.4%} and {self.test.highest:.4%}. The market moved by "
            f"{tested.market_move:+.4%} until the fills, which is not a cost.",
            "",
            "By size of the account:",
            "",
            *_cost_table("Starting cash", self.sizes),
            "",
            "These accounts bought every portfolio, as in Stage 6. Costs and slippage count only "
            "shares that traded. The fall of a price on the day of its dividend counts as a move "
            "of the market. An order stays open if the volume or the cash of a session is too "
            "small for it.",
        ]
        for volume, algorithms in self.schedules.items():
            lines += [
                "",
                f"By schedule, {volume}, risk aversion {protocol.EXECUTION.risk_aversion:g}:",
                "",
                *_cost_table("Schedule", algorithms),
            ]
        lines += ["", *_largest_order_lines(self.largest_orders)]
        for name, comparison in self.against_stage_6.items():
            lines += ["", *_comparison_lines(name, comparison)]
        for name, result in self.replays.items():
            lines += ["", *_replay_lines(name, result)]
        lines += [
            "",
            "Our books matched the broker's after every session. The second calculation of the "
            f"value differed by at most {self.largest_value_gap:.1e} of it.",
        ]
        return "\n".join(lines) + "\n"


def _percent(value: float | None, digits: int = 2) -> str:
    return "unknown" if value is None else f"{value:.{digits}%}"


def _cost_table(label: str, summaries: Mapping[str, CostSummary]) -> list[str]:
    return [
        f"| {label} | Orders | Traded | Cost | Published formula | Market move "
        "| Deviation of the slippage | Not done on day 1 | Never done | Longest, sessions "
        "| Unfilled shares | Unfilled |",
        "| --- " * 12 + "|",
        *(
            f"| `{name}` | {item.orders} | ${item.dollars_traded:,.0f} | {item.cost:.4%} "
            f"| {_percent(item.published_cost, 4)} | {item.market_move:+.4%} "
            f"| {_percent(item.slippage_deviation, 3)} | {item.unfinished_first_day} "
            f"| {item.never_finished} | {item.longest_sessions} | {item.unfilled_shares:,} "
            f"| ${item.unfilled_dollars:,.0f} |"
            for name, item in summaries.items()
        ),
    ]


def _largest_order_lines(orders: Sequence[LargeOrder]) -> list[str]:
    return [
        "The orders with the largest share of the volume of a session:",
        "",
        "| Day | Order | Shares | Filled | Share of the volume | Daily volatility | Cost "
        "| Market move |",
        "| --- " * 8 + "|",
        *(
            f"| {item.day} | {item.side} {item.symbol} | {item.quantity:,} | {item.filled:,} "
            f"| {item.share:.3%} | {item.volatility:.2%} | {item.cost:.4%} "
            f"| {item.market_move:+.2%} |"
            for item in orders
        ),
    ]


def _measure_row(label: str, item: Measures, *, whole: bool) -> str:
    years = item.sessions / SESSIONS_PER_YEAR if whole else 1.0
    return (
        f"| {label} | {item.annual_return if whole else item.total_return:.2%} "
        f"| {item.volatility:.2%} | {item.worst_drawdown:.2%} | {item.turnover / years:.0%} "
        f"| {item.cost / years:.3%} |"
    )


def _comparison_lines(name: str, item: AgainstStage6) -> list[str]:
    return [
        f"`{name}` with the same targets, per year:",
        "",
        "| | Return | Volatility | Worst drawdown | Turnover | Cost |",
        "| --- " * 6 + "|",
        *(_measure_row(label, measures, whole=True) for label, measures in item.measures.items()),
        "",
        f"Largest gap between the two values: {item.largest_gap:+.2%} on {item.gap_day}.",
    ]


def _replay_lines(name: str, result: ReplayReport) -> list[str]:
    lines = [
        f"`{name}`, returns from {result.first_return} to {result.last_return}:",
        "",
        "| Period and run | Return | Volatility | Worst drawdown | Turnover | Cost |",
        "| --- " * 6 + "|",
    ]
    for period in next(iter(result.runs.values())).measures:
        whole = period == WHOLE_TIME
        lines += [
            _measure_row(
                f"`{period}`{', per year' if whole else ''}, `{run}`",
                item.measures[period],
                whole=whole,
            )
            for run, item in result.runs.items()
        ]
    for run, item in result.runs.items():
        lines += [
            "",
            f"`{name}`, `{run}`: {item.count('vetoed')} of {len(item.judgements)} portfolios "
            f"vetoed, {item.count('accepted_reducing_risk')} accepted because they reduce risk, "
            f"{len(item.trips)} trips, {len(item.liquidations)} liquidations, "
            f"{len(item.recoveries)} recoveries, {item.sessions_halted} sessions without trading.",
            "",
            *_event_lines(item),
        ]
    return lines


def _event_lines(run: RunReport) -> list[str]:
    """In the order of a session: a trip, a liquidation, a recovery, and then the portfolio."""

    events: list[tuple[date, int, str]] = [
        (item.day, 0, f"tripped at a drawdown of {item.drawdown:.2%}") for item in run.trips
    ]
    for sale in run.liquidations:
        end = "" if sale.ended is None else f" on {sale.ended}"
        events.append(
            (
                sale.started,
                1,
                f"liquidation at a drawdown of {sale.drawdown:.2%}, {sale.outcome}{end}: sold "
                f"${sale.dollars_sold:,.0f} at a cost of ${sale.cost:,.0f}, the market "
                f"took another {_signed_dollars(sale.market_move)}. {sale.reason}",
            )
        )
    for back in run.recoveries:
        events.append(
            (
                back.day,
                2,
                f"recovered at a drawdown of {back.drawdown:.2%}; the next portfolio traded "
                f"${back.dollars_traded:,.0f} at a cost of ${back.cost:,.0f}",
            )
        )
    for judged in run.judgements:
        shown = "warning" if judged.outcome == "accepted" else "breached"
        reasons = "; ".join(check.reason for check in judged.failed if check.result == shown)
        if reasons:
            events.append((judged.day, 3, f"{_OUTCOMES[judged.outcome]}: {reasons}"))
    return [f"- {day} {text}" for day, _, text in sorted(events, key=lambda event: event[:2])]


class _Runner:
    """Runs the account and checks its value with the second calculation every time."""

    def __init__(self, market: MarketHistory) -> None:
        self._market = market
        self.largest_gap = 0.0
        items = market.panel.instrument_ids
        # The account is valued in steps of ``PRICE_STEP``.
        self._closes = np.array(
            [[float(to_money(bars[item].close)) for item in items] for bars in market.bars[1:]]
        )
        self._dividends = np.array(
            [[bars[item].dividend for item in items] for bars in market.bars[1:]]
        )

    def run(
        self,
        decisions: Sequence[int],
        propose: Propose,
        *,
        settings: ExecutionEngineSettings = protocol.EXECUTION,
        rules: Rules | None = None,
        after_trip: protocol.AfterTrip = "no switch",
        trade: Trade = trade_session,
    ) -> AccountRun:
        run = follow(
            self._market,
            decisions,
            propose,
            settings=settings,
            rules=rules,
            after_trip=after_trip,
            trade=trade,
        )
        rows = slice(run.first, run.sessions.stop)
        again = account_values(
            float(settings.starting_cash),
            [fill for item in run.orders for fill in item.fills],
            sessions=self._market.panel.sessions[rows],
            instrument_ids=self._market.panel.instrument_ids,
            closes=self._closes[rows],
            dividends=self._dividends[rows],
        )
        gap = float(np.abs(again / run.values[rows] - 1.0).max())
        if not gap <= VALUE_TOLERANCE:
            raise ValuesDiffer(
                f"the two calculations of the account's value differ by {gap:.2e} of it, more than "
                f"the {VALUE_TOLERANCE:g} allowed for rounding"
            )
        self.largest_gap = max(self.largest_gap, gap)
        return run


def evaluate(
    market: MarketHistory,
    strategies: Mapping[str, Propose],
    *,
    decisions: Sequence[int],
    early_decisions: Sequence[int],
    rules: Rules,
    early_rules: Rules,
    crises: Mapping[str, tuple[date, date]],
) -> EvaluationReport:
    """The test, the descriptions and the replays.

    ``strategies`` must hold ``ewma`` and ``equal_weight``. ``early_decisions`` are those of the
    2008 replay, which ``early_rules`` judge.

    The tested orders are those of an account that buys every portfolio, as Stage 6 did. Its
    portfolios start from what it really holds. The other sizes and schedules, and Stage 6's
    calculation, then use the same target weights, so that nothing but the execution differs.
    """

    runner, cash = _Runner(market), _cash_returns(market)
    against, tested = {}, None
    for name, propose in strategies.items():
        run = runner.run(decisions, propose)
        against[name] = compare_with_stage_6(run, market, decisions, cash)
        if name == protocol.TESTED_STRATEGY:
            tested = run
    if tested is None:
        raise ValueError(f"the test needs the strategy {protocol.TESTED_STRATEGY}")
    targets, orders = tested.targets, after_first_purchase(tested)
    summary, largest = (
        summarize_costs(orders, market),
        largest_orders(orders, market, protocol.LARGEST_ORDERS),
    )

    def same_targets(
        settings: ExecutionEngineSettings, trade: Trade = trade_session
    ) -> CostSummary:
        run = runner.run(
            decisions, lambda session, held: targets[session], settings=settings, trade=trade
        )
        return summarize_costs(after_first_purchase(run), market)

    default = protocol.EXECUTION
    sizes = {_dollars(default.starting_cash): summary} | {
        _dollars(size): same_targets(default.model_copy(update={"starting_cash": size}))
        for size in protocol.LARGER_ACCOUNTS
    }
    by_algorithm = {
        name: default.model_copy(update={"algorithm": name}) for name in protocol.ALGORITHMS
    }
    even = trade_with_even_volume(default.volume_curve)
    schedules: dict[str, dict[str, CostSummary]] = {
        ASSUMED_VOLUME: {
            name: summary if settings == default else same_targets(settings)
            for name, settings in by_algorithm.items()
        },
        EVEN_VOLUME: {
            name: same_targets(settings, even) for name, settings in by_algorithm.items()
        },
    }

    def replay(
        propose: Propose,
        dates: Sequence[int],
        judged_by: Rules,
        periods: Mapping[str, tuple[date, date]],
    ) -> ReplayReport:
        runs = {}
        for name in protocol.RUNS:
            run = runner.run(dates, propose, rules=judged_by, after_trip=name)
            runs[str(name)] = describe_run(run, market, cash, periods)
            measured = run.sessions
        return ReplayReport(market.day(measured[0]), market.day(measured[-1]), runs)

    replays = {
        name: replay(propose, decisions, rules, crises) for name, propose in strategies.items()
    }
    replays["equal_weight_2008"] = replay(
        strategies["equal_weight"], early_decisions, early_rules, {}
    )
    test = check_costs(summary)
    return EvaluationReport(
        data_hash=market.panel.data_hash,
        decisions=len(decisions),
        test=test,
        conclusion=test.conclusion,
        sizes=sizes,
        schedules=schedules,
        largest_orders=largest,
        against_stage_6=against,
        replays=replays,
        largest_value_gap=runner.largest_gap,
    )


def compare_with_stage_6(
    run: AccountRun, market: MarketHistory, decisions: Sequence[int], cash: FloatArray
) -> AgainstStage6:
    """Stage 6's calculation for the weights that ``run`` bought, next to the account."""

    stage = simulate(market.panel.values, decisions, lambda session, held: run.targets[session])
    figures = {SIMULATED: daily_figures(run, market)}
    padded = np.zeros((3, len(run.values)))
    rows = slice(run.sessions.start, run.sessions.stop)
    padded[:, rows] = stage.returns, stage.turnover, stage.cost
    figures = {STAGE_6: DailyFigures(*padded)} | figures
    growth = {name: np.cumprod(1.0 + item.returns[rows]) for name, item in figures.items()}
    gaps = growth[SIMULATED] / growth[STAGE_6] - 1.0
    largest = int(np.abs(gaps).argmax())
    return AgainstStage6(
        measures={
            name: measure_periods(item, run.sessions, cash, market, {})[WHOLE_TIME]
            for name, item in figures.items()
        },
        largest_gap=float(gaps[largest]),
        gap_day=market.day(run.sessions[largest]),
    )


def _cash_returns(market: MarketHistory) -> FloatArray:
    column = market.panel.values[:, market.symbols.index(CASH_SYMBOL)]
    return np.asarray(np.expm1(column), dtype=np.float64)


def _signed_dollars(amount: float) -> str:
    return f"{'-' if amount < 0 else ''}${abs(amount):,.0f}"


def _dollars(amount: Decimal) -> str:
    return f"${amount:,.0f}"


def run_protocol(market: MarketHistory, calendar: SessionCalendar) -> EvaluationReport:
    """The locked protocol on ``market``, whose returns must be those of Stage 6's results."""

    if not market.panel.data_hash.startswith(protocol.DATA_HASH_PREFIX):
        raise ValueError(
            f"the returns have the data_hash {market.panel.data_hash[:12]}, but the protocol was "
            f"fixed for {protocol.DATA_HASH_PREFIX}"
        )
    sessions = stage_6.protocol_sessions(calendar)
    row = {market.day(number): number for number in range(len(market.panel.sessions))}
    decisions = [row[day] for day in stage_6.locked_rebalance_dates(calendar)]
    return evaluate(
        market,
        {
            "ewma": propose_ewma(market, decisions),
            "equal_weight": propose_equal_weight(len(market.symbols)),
        },
        decisions=decisions,
        early_decisions=[row[day] for day in stage_7.financial_crisis_decisions(sessions)],
        rules=EngineRules(market),
        early_rules=DrawdownRules(market),
        crises={name: protocol.CRISES[name] for name in ("covid", "rate_hikes")},
    )


def write_report(report: EvaluationReport, output_dir: Path) -> None:
    """Write the report as JSON and as Markdown, and print where it is and what the test says."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = output_dir / "evaluation.json", output_dir / "evaluation.md"
    json_path.write_text(report.to_json() + "\n", encoding="utf-8")
    markdown_path.write_text(report.to_markdown(), encoding="utf-8")
    print(
        json.dumps(
            {
                "json": str(json_path),
                "markdown": str(markdown_path),
                "conclusion": report.conclusion,
                "cost": report.test.cost,
            },
            sort_keys=True,
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the locked protocol on the database and write the report."""

    parser = argparse.ArgumentParser(
        prog="python -m execution_engine.evaluation",
        description="AegisQuant Stage 8 evaluation. Dates, settings and numbers are locked, see "
        "docs/stage_8_evaluation_protocol.md. The database is only read.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args(argv)
    settings = load_settings()
    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    engine = create_engine(
        settings.database.sqlalchemy_url(),
        pool_pre_ping=True,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )
    try:
        market = read_history(engine, settings.monte_carlo.instruments, calendar)
    finally:
        engine.dispose()
    write_report(run_protocol(market, calendar), arguments.output_dir)
    return 0
