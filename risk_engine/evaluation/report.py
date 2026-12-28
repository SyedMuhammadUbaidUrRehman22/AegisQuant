"""Run the Stage 7 evaluation protocol on the stored history and write down what comes out.

The database is only read. The history is read once, up to the protocol's last session, and each
close is then given the part of it that was known on that date.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.calibration import CalibratedMarket, RegimeSource, ReturnPanel, calibrate_panel
from portfolio_optimization.contracts import FloatArray, RegimeStatus
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import SESSIONS_PER_YEAR, Measures, measure
from portfolio_optimization.evaluation.report import CASH_SYMBOL, load_history
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from regime_detection.service import WalkForwardConfig
from risk_engine.contracts import DECIDING_METHOD, LimitCheck, Method, Outcome, RiskMeasure
from risk_engine.evaluation import protocol
from risk_engine.evaluation.coverage import (
    Coverage,
    CoverageTest,
    check_coverage,
    describe_coverage,
    forecast_risk,
    next_losses,
)
from risk_engine.evaluation.replay import (
    Judge,
    Judgement,
    Propose,
    Replay,
    ReplayedTrip,
    replay,
)
from risk_engine.kill_switch import KillSwitch
from risk_engine.limits import check_kill_switch, judge
from risk_engine.metrics import portfolio_returns, scaled_historical_measure

DEFAULT_OUTPUT_DIR = Path("data/reports/stage_7")
WHOLE_TIME = "all"
WITHOUT, WITH = "without the engine", "with the engine"
_OUTCOMES: dict[Outcome, str] = {
    "accepted": "accepted with a warning",
    "accepted_reducing_risk": "accepted because it reduces risk",
    "vetoed": "vetoed",
}


@dataclass(frozen=True)
class Breach:
    """A day whose loss was above the deciding VaR of the close before."""

    day: date
    loss: float
    var: float


@dataclass(frozen=True)
class ReplayReport:
    """One strategy over the same decisions without and with the engine.

    ``measures`` holds both for each period; the period ``all`` is the whole time. ``judgements``
    and ``trips`` belong to the run with the engine.
    """

    first_return: date
    last_return: date
    measures: dict[str, dict[str, Measures]]
    judgements: tuple[Judgement, ...]
    trips: tuple[ReplayedTrip, ...]

    def with_outcome(self, outcome: Outcome) -> list[Judgement]:
        return [item for item in self.judgements if item.outcome == outcome]


@dataclass(frozen=True)
class EvaluationReport:
    """``coverage`` has one entry per confidence level and method."""

    data_hash: str
    regime_config_hash: str
    first_loss: date
    last_loss: date
    test: CoverageTest
    conclusion: str
    breaches: tuple[Breach, ...]
    coverage: dict[str, dict[Method, Coverage]]
    replays: dict[str, ReplayReport]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=date.isoformat, allow_nan=False)

    def to_markdown(self) -> str:
        test = self.test
        lines = [
            f"{test.forecasts} losses from {self.first_loss} to {self.last_loss}. "
            f"Data `{self.data_hash[:12]}`, regimes `{self.regime_config_hash[:12]}`.",
            "",
            f"**{self.conclusion}.** {test.breaches} losses were above the deciding VaR at "
            f"{test.confidence:.0%}, {test.expected:.1f} were expected. "
            f"Kupiec's test gives a p-value of {test.p_value:.3f}.",
        ]
        for level, methods in self.coverage.items():
            first = next(iter(methods.values()))
            periods = "".join(f"| `{name}` " for name in first.breaches_in)
            lines += [
                "",
                f"VaR at {level}, {first.expected:.1f} breaches expected:",
                "",
                f"| Method | Breaches {periods}| Most in {protocol.CLUSTER_SESSIONS} sessions "
                "| Average loss on these days | Average CVaR of these days |",
                "| --- " * (5 + len(first.breaches_in)) + "|",
            ]
            lines += [
                f"| `{method}` | {item.breaches} "
                + "".join(f"| {count} " for count in item.breaches_in.values())
                + f"| {item.most_in_cluster} | {_percent(item.breach_loss)} "
                f"| {_percent(item.breach_cvar)} |"
                for method, item in methods.items()
            ]
        for name, result in self.replays.items():
            lines += ["", *_replay_lines(name, result)]
        return "\n".join(lines) + "\n"


def _percent(value: float | None) -> str:
    return "none" if value is None else f"{value:.2%}"


def _replay_lines(name: str, result: ReplayReport) -> list[str]:
    lines = [
        f"`{name}`, {len(result.judgements)} decisions, returns from {result.first_return} to "
        f"{result.last_return}:",
        "",
        "| Period | | Return | Volatility | Worst drawdown | Turnover |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for period, runs in result.measures.items():
        for run, item in runs.items():
            whole = period == WHOLE_TIME
            years = item.sessions / SESSIONS_PER_YEAR if whole else 1.0
            lines.append(
                f"| `{period}`{', per year' if whole else ''} | {run} "
                f"| {item.annual_return if whole else item.total_return:.1%} "
                f"| {item.volatility:.1%} | {item.worst_drawdown:.1%} "
                f"| {item.turnover / years:.0%} |"
            )
    lines += [
        "",
        f"Vetoed: {len(result.with_outcome('vetoed'))}. Accepted above the VaR limit because they "
        f"reduce risk: {len(result.with_outcome('accepted_reducing_risk'))}. Kill switch trips: "
        f"{len(result.trips)}.",
        "",
    ]
    events = []
    for trip in result.trips:
        end = "never reset" if trip.reset is None else f"reset on {trip.reset}"
        events.append((trip.day, f"tripped at a drawdown of {trip.drawdown:.2%}, {end}"))
    for judged in result.judgements:
        shown = "warning" if judged.outcome == "accepted" else "breached"
        reasons = "; ".join(check.reason for check in judged.failed if check.result == shown)
        if reasons:
            events.append((judged.day, f"{_OUTCOMES[judged.outcome]}: {reasons}"))
    # A trip at the close of a decision comes before the decision.
    lines += [f"- {day} {event}" for day, event in sorted(events, key=lambda event: event[0])]
    return lines


def evaluate(
    panel: ReturnPanel,
    regimes: RegimeSource,
    *,
    symbols: Sequence[str],
    decisions: Sequence[date],
    loss_days: Sequence[date],
    early_decisions: Sequence[date],
    lookback_sessions: int,
    refit_interval_sessions: int,
) -> EvaluationReport:
    """Replay the strategies, and test the deciding VaR on ``loss_days``.

    ``symbols`` are the instruments of ``panel`` in the same order. ``early_decisions`` are those of
    the 2008 replay.
    """

    days = [stamp.astimezone(UTC).date() for stamp in panel.sessions]
    decided = [days.index(day) for day in decisions]
    if decided[0] + 1 < lookback_sessions:
        raise ValueError(f"the first decision needs {lookback_sessions} returns behind it")

    def known_at(session: int) -> ReturnPanel:
        """The ``lookback_sessions`` returns that end with ``session``."""

        rows = slice(session + 1 - lookback_sessions, session + 1)
        return ReturnPanel(
            panel.instrument_ids, panel.sessions[rows], panel.values[rows], panel.sessions[session]
        )

    def calibrate_on(session: int) -> CalibratedMarket:
        return calibrate_panel(known_at(session), drift="zero", regimes=regimes)

    def by_every_rule(statuses: Mapping[int, RegimeStatus]) -> Judge:
        """The whole engine. ``statuses`` say how regimes entered the portfolio of each session."""

        def judge_on(
            session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
        ) -> tuple[Outcome, tuple[LimitCheck, ...]]:
            log_returns = known_at(session).values
            decision = judge(
                dict(zip(symbols, target.tolist(), strict=True)),
                proposed=(_deciding_risk(target, log_returns),),
                held=() if held is None else (_deciding_risk(held, log_returns),),
                switch=switch,
                regimes=statuses[session],
                data_changed=False,
                settings=protocol.LIMITS,
                refit_interval_sessions=refit_interval_sessions,
            )
            return decision.outcome, decision.checks

        return judge_on

    problems, statuses = {}, {}
    for session in decided:
        problems[session], statuses[session] = build_problem(
            calibrate_on(session), OPTIMIZED["regime"], None
        )

    def optimize(session: int, held: FloatArray | None) -> FloatArray:
        return optimize_mean_variance(replace(problems[session], previous_weights=held)).weights

    def buy_equal_weight(session: int, held: FloatArray | None) -> FloatArray:
        return np.full(len(symbols), 1.0 / len(symbols))

    early = [days.index(day) for day in early_decisions]
    regime = _replay_twice(panel, decided, optimize, by_every_rule(statuses))
    equal_weight = _replay_twice(
        panel, decided, buy_equal_weight, by_every_rule(dict.fromkeys(decided, RegimeStatus()))
    )
    equal_weight_2008 = _replay_twice(panel, early, buy_equal_weight, _judge_drawdown_only)

    closes = [days.index(day) - 1 for day in loss_days]
    held = regime[WITHOUT].weights
    losses = next_losses(closes, held, panel.values)
    forecasts = forecast_risk(closes, held, calibrate_on)
    confidence = protocol.LIMITS.confidence
    var = forecasts[confidence, DECIDING_METHOD][:, 0]
    test = check_coverage(losses, var, confidence)
    coverage: dict[str, dict[Method, Coverage]] = {}
    for (level, method), forecast in forecasts.items():
        coverage.setdefault(f"{level:.0%}", {})[method] = describe_coverage(
            losses, forecast, level, loss_days, stage_6.EXIT_PERIODS
        )

    cash = np.expm1(panel.values[:, symbols.index(CASH_SYMBOL)])
    crises = {name: protocol.CRISES[name] for name in ("covid", "rate_hikes")}
    return EvaluationReport(
        data_hash=panel.data_hash,
        regime_config_hash=regimes.family.config_hash,
        first_loss=loss_days[0],
        last_loss=loss_days[-1],
        test=test,
        conclusion=test.conclusion,
        breaches=tuple(
            Breach(day, float(loss), float(limit))
            for day, loss, limit in zip(loss_days, losses, var, strict=True)
            if loss > limit
        ),
        coverage=coverage,
        replays={
            "regime": _summarize(regime, days, cash, crises),
            "equal_weight": _summarize(equal_weight, days, cash, crises),
            "equal_weight_2008": _summarize(equal_weight_2008, days, cash, {}),
        },
    )


def _deciding_risk(weights: FloatArray, log_returns: FloatArray) -> RiskMeasure:
    limits = protocol.LIMITS
    return scaled_historical_measure(
        portfolio_returns(weights, log_returns),
        limits.confidence,
        decay=limits.volatility_decay,
        start_sessions=limits.volatility_start_sessions,
    )


def _judge_drawdown_only(
    session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
) -> tuple[Outcome, tuple[LimitCheck, ...]]:
    """All that can be judged in 2008, because five years of earlier returns do not exist."""

    check = check_kill_switch(switch, protocol.LIMITS)
    return "vetoed" if check.result == "breached" else "accepted", (check,)


def _replay_twice(
    panel: ReturnPanel, decisions: Sequence[int], propose: Propose, engine: Judge
) -> dict[str, Replay]:
    return {
        WITHOUT: replay(panel, decisions, propose, lambda *_: ("accepted", ())),
        WITH: replay(panel, decisions, propose, engine),
    }


def _summarize(
    runs: Mapping[str, Replay],
    days: Sequence[date],
    cash: FloatArray,
    crises: Mapping[str, tuple[date, date]],
) -> ReplayReport:
    sessions = runs[WITH].sessions
    periods = {WHOLE_TIME: list(sessions)} | {
        name: [session for session in sessions if first <= days[session] <= last]
        for name, (first, last) in crises.items()
    }
    return ReplayReport(
        first_return=days[sessions[0]],
        last_return=days[sessions[-1]],
        measures={
            period: {
                run: measure(item.returns[rows], cash[rows], item.turnover[rows], item.cost[rows])
                for run, item in runs.items()
            }
            for period, rows in periods.items()
        },
        judgements=runs[WITH].judgements,
        trips=runs[WITH].trips,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the locked protocol and write the report as JSON and as Markdown."""

    parser = argparse.ArgumentParser(
        prog="python -m risk_engine.evaluation",
        description="AegisQuant Stage 7 evaluation. Dates, limits and numbers are locked, see "
        "docs/stage_7_evaluation_protocol.md. The database is only read.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args(argv)
    settings = load_settings()
    symbols, regime = settings.monte_carlo.instruments, settings.regime_detection
    regime_config = WalkForwardConfig(**regime.model_dump(exclude={"instruments"}))
    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    sessions = stage_6.protocol_sessions(calendar)
    engine = create_engine(
        settings.database.sqlalchemy_url(),
        pool_pre_ping=True,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )
    try:
        panel, regimes = load_history(
            engine,
            as_of=calendar.bounds(stage_6.LAST_SESSION)[1],
            # The first session has no return.
            sessions=len(sessions) - 1,
            symbols=symbols,
            regime_config=regime_config,
            regime_symbol=regime.instruments[0],
            calendar=calendar,
        )
    finally:
        engine.dispose()
    if not panel.data_hash.startswith(protocol.DATA_HASH_PREFIX):
        raise ValueError(
            f"the stored returns have the data_hash {panel.data_hash[:12]}, but the protocol was "
            f"fixed for {protocol.DATA_HASH_PREFIX}"
        )
    report = evaluate(
        panel,
        regimes,
        symbols=symbols,
        decisions=stage_6.locked_rebalance_dates(calendar),
        loss_days=protocol.return_dates(sessions),
        early_decisions=protocol.financial_crisis_decisions(sessions),
        lookback_sessions=stage_6.LOOKBACK_RETURNS,
        refit_interval_sessions=regime_config.refit_interval_sessions,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = arguments.output_dir / "evaluation.json"
    markdown_path = arguments.output_dir / "evaluation.md"
    json_path.write_text(report.to_json() + "\n", encoding="utf-8")
    markdown_path.write_text(report.to_markdown(), encoding="utf-8")
    print(
        json.dumps(
            {
                "json": str(json_path),
                "markdown": str(markdown_path),
                "conclusion": report.conclusion,
                "breaches": report.test.breaches,
                "vetoed": {
                    name: len(item.with_outcome("vetoed")) for name, item in report.replays.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0
