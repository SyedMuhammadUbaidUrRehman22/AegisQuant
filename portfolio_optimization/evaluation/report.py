"""Run the evaluation protocol on the stored history and write down what comes out.

The database is only read. The history is read once, up to the protocol's last session, and each
decision is then given the part of it that was known on its date.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.persistence import FeatureRepository
from monte_carlo.calibration import (
    RegimeSource,
    ReturnPanel,
    Row,
    calibrate_panel,
    read_return_panel,
)
from monte_carlo.service import resolve_instruments
from portfolio_optimization.contracts import FloatArray, OptimizationError
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.evaluation import protocol
from portfolio_optimization.evaluation.measures import (
    SESSIONS_PER_YEAR,
    Measures,
    SharpeTest,
    compare_sharpe_ratios,
    measure,
)
from portfolio_optimization.evaluation.simulation import Simulation, simulate
from portfolio_optimization.evaluation.strategies import OPTIMIZED, StrategyInputs, strategy_inputs
from regime_detection.persistence import ModelFamily, RegimeRepository, StoredRegimeModel
from regime_detection.service import WalkForwardConfig, model_family

DEFAULT_OUTPUT_DIR = Path("data/reports/stage_6")
CASH_SYMBOL = "SHY"
WHOLE_TIME = "all"


@dataclass(frozen=True)
class StoredRegimes:
    """Stage 3's probabilities and models, read once instead of on every date.

    Which model serves a session does not depend on later data. The rows up to a date are therefore
    the same as if they had been read on that date.
    """

    rows: Sequence[Row]
    models: Sequence[StoredRegimeModel]

    def read_point_in_time(self, family: ModelFamily, as_of: datetime) -> Sequence[Row]:
        return [row for row in self.rows if row["bar_end_at"] <= as_of]

    def family_models(self, family: ModelFamily) -> Sequence[StoredRegimeModel]:
        return self.models


@dataclass(frozen=True)
class ExitTest:
    """Every solve was optimal and confirmed by the separate check, or there would be no report."""

    solves: int
    largest_sum_error: float
    smallest_weight: float
    largest_weight: float


@dataclass(frozen=True)
class EvaluationReport:
    """``measures`` holds one entry per period and strategy; the period ``all`` is the whole time.

    ``normal_risk_dates`` counts the decisions on which ``regime``, ``ewma`` or both used the
    regime-free covariance.
    """

    data_hash: str
    regime_config_hash: str
    decisions: int
    first_decision: date
    last_decision: date
    first_return: date
    last_return: date
    test: SharpeTest
    conclusion: str
    correlation: float
    measures: dict[str, dict[str, Measures]]
    regimes_unusable_dates: int
    normal_risk_dates: dict[str, int]
    exit_test: ExitTest

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=date.isoformat, allow_nan=False)

    def to_markdown(self) -> str:
        regime, ewma = (self.measures[WHOLE_TIME][name].sharpe_ratio for name in ("regime", "ewma"))
        lines = [
            f"{self.decisions} decisions from {self.first_decision} to {self.last_decision}, "
            f"returns from {self.first_return} to {self.last_return}. "
            f"Data `{self.data_hash[:12]}`, regimes `{self.regime_config_hash[:12]}`.",
            "",
            f"**{self.conclusion}.** Sharpe ratio of `regime` {regime:.3f}, of `ewma` {ewma:.3f}, "
            f"difference {self.test.difference:+.3f}, "
            f"{protocol.BOOTSTRAP_CONFIDENCE:.0%} interval [{self.test.low:+.3f}, "
            f"{self.test.high:+.3f}]. Correlation of their daily returns {self.correlation:.4f}.",
        ]
        for period, strategies in self.measures.items():
            whole = period == WHOLE_TIME
            unit = " per year" if whole else ""
            sessions = strategies["regime"].sessions
            lines += [
                "",
                f"`{period}`, {sessions} sessions:",
                "",
                f"| Strategy | Return{unit} | Volatility | Sharpe ratio | Worst drawdown "
                f"| Turnover{unit} | Cost{unit} |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            years = sessions / SESSIONS_PER_YEAR if whole else 1.0
            lines += [
                f"| `{name}` | {item.annual_return if whole else item.total_return:.1%} "
                f"| {item.volatility:.1%} | {item.sharpe_ratio:.2f} | {item.worst_drawdown:.1%} "
                f"| {item.turnover / years:.0%} | {item.cost / years:.3%} |"
                for name, item in strategies.items()
            ]
        counts = self.normal_risk_dates
        lines += [
            "",
            f"Regimes were unusable on {self.regimes_unusable_dates} of {self.decisions} dates. "
            f"Normal risk was used on {counts['regime']} dates by `regime`, on {counts['ewma']} "
            f"by `ewma` and on {counts['both']} by both.",
            "",
            f"Exit test: {self.exit_test.solves} solves, all optimal. Weights sum to one within "
            f"{self.exit_test.largest_sum_error:.1e} and lie between "
            f"{self.exit_test.smallest_weight:g} and {self.exit_test.largest_weight:g}.",
        ]
        return "\n".join(lines) + "\n"


def load_history(
    engine: Engine,
    *,
    as_of: datetime,
    sessions: int,
    symbols: Sequence[str],
    regime_config: WalkForwardConfig,
    regime_symbol: str,
    calendar: SessionCalendar | None,
) -> tuple[ReturnPanel, RegimeSource]:
    """The last ``sessions`` daily returns up to ``as_of``, and Stage 3's regimes."""

    panel = read_return_panel(
        FeatureRepository(engine),
        tuple(resolve_instruments(engine, symbols).values()),
        as_of=as_of,
        lookback_sessions=sessions,
        calendar=calendar,
    )
    repository = RegimeRepository(engine)
    regime_id = resolve_instruments(engine, (regime_symbol,))[regime_symbol]
    family = model_family(regime_config, regime_id)
    stored = StoredRegimes(
        repository.read_point_in_time(family, as_of), repository.family_models(family)
    )
    return panel, RegimeSource(stored, family, regime_symbol)


def evaluate(
    panel: ReturnPanel,
    regimes: RegimeSource,
    *,
    decisions: Sequence[date],
    periods: Mapping[str, tuple[date, date]],
    lookback_sessions: int,
    cash_column: int,
) -> tuple[EvaluationReport, dict[str, Simulation]]:
    """Run every strategy over ``decisions``, solve every session of ``periods``, and measure.

    A failed solve raises ``OptimizationError`` with its strategy and date. The exit test has then
    failed, and there is no report.
    """

    days = [stamp.astimezone(UTC).date() for stamp in panel.sessions]
    decided = [days.index(day) for day in decisions]
    if decided[0] + 1 < lookback_sessions:
        raise ValueError(f"the first decision needs {lookback_sessions} returns behind it")
    exit_sessions = {index for period in periods.values() for index in _within(days, period)}
    inputs = {
        session: _inputs_on(panel, regimes, session, lookback_sessions)
        for session in sorted(exit_sessions.union(decided))
    }
    simulations, solved = _run_strategies(panel, inputs, decided)

    start = simulations["regime"].first_session
    returned = days[start : start + len(simulations["regime"].returns)]
    cash = np.expm1(panel.values[start : start + len(returned), cash_column])
    regime, ewma = simulations["regime"].returns - cash, simulations["ewma"].returns - cash
    test = compare_sharpe_ratios(regime, ewma)
    normal = {
        name: {session for session in decided if inputs[session].at_normal_risk(name)}
        for name in ("regime", "ewma")
    }
    report = EvaluationReport(
        data_hash=panel.data_hash,
        regime_config_hash=regimes.family.config_hash,
        decisions=len(decided),
        first_decision=decisions[0],
        last_decision=decisions[-1],
        first_return=returned[0],
        last_return=returned[-1],
        test=test,
        conclusion=test.conclusion,
        correlation=float(np.corrcoef(regime, ewma)[0, 1]),
        measures={
            name: _measure_all(simulations, cash, _within(returned, period))
            for name, period in {WHOLE_TIME: (returned[0], returned[-1]), **periods}.items()
        },
        regimes_unusable_dates=sum(not inputs[session].regimes_used for session in decided),
        normal_risk_dates={
            "regime": len(normal["regime"]),
            "ewma": len(normal["ewma"]),
            "both": len(normal["regime"] & normal["ewma"]),
        },
        exit_test=ExitTest(
            solves=len(solved),
            largest_sum_error=float(np.abs(solved.sum(axis=1) - 1.0).max()),
            smallest_weight=float(solved.min()),
            largest_weight=float(solved.max()),
        ),
    )
    return report, simulations


def _run_strategies(
    panel: ReturnPanel, inputs: Mapping[int, StrategyInputs], decided: Sequence[int]
) -> tuple[dict[str, Simulation], FloatArray]:
    """Every strategy's history, and the weights of every solve.

    ``inputs`` may hold more sessions than ``decided``. They are solved from the holdings on that
    day, which they do not change.
    """

    solved: list[FloatArray] = []

    def optimize(name: str, session: int, holdings: FloatArray | None) -> FloatArray:
        problem = replace(inputs[session].problems[name], previous_weights=holdings)
        try:
            solved.append(optimize_mean_variance(problem).weights)
        except OptimizationError as error:
            raise OptimizationError(
                f"{name} on {panel.sessions[session]:%Y-%m-%d}: {error}"
            ) from error
        return solved[-1]

    def look_up(name: str, session: int, _: FloatArray | None) -> FloatArray:
        return inputs[session].targets[name]

    simulations = {}
    for name in OPTIMIZED:
        simulations[name] = simulate(panel.values, decided, partial(optimize, name))
        for session in sorted(set(inputs).difference(decided)):
            optimize(name, session, simulations[name].holdings(panel.values, session))
    for name in inputs[decided[0]].targets:
        simulations[name] = simulate(panel.values, decided, partial(look_up, name))
    return simulations, np.array(solved)


def _inputs_on(
    panel: ReturnPanel, regimes: RegimeSource, session: int, lookback_sessions: int
) -> StrategyInputs:
    """Calibrate on the ``lookback_sessions`` returns that end with ``session``."""

    known = slice(session + 1 - lookback_sessions, session + 1)
    window = ReturnPanel(
        panel.instrument_ids, panel.sessions[known], panel.values[known], panel.sessions[session]
    )
    return strategy_inputs(calibrate_panel(window, drift="zero", regimes=regimes))


def _within(days: Sequence[date], period: tuple[date, date]) -> list[int]:
    first, last = period
    return [index for index, day in enumerate(days) if first <= day <= last]


def _measure_all(
    simulations: Mapping[str, Simulation], cash: FloatArray, rows: list[int]
) -> dict[str, Measures]:
    return {
        name: measure(item.returns[rows], cash[rows], item.turnover[rows], item.cost[rows])
        for name, item in simulations.items()
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the locked protocol and write the report as JSON and as Markdown."""

    parser = argparse.ArgumentParser(
        prog="python -m portfolio_optimization.evaluation",
        description="AegisQuant Stage 6 evaluation. Dates and numbers are locked, see "
        "docs/stage_6_evaluation_protocol.md. The database is only read.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args(argv)
    settings = load_settings()
    symbols, regime = settings.monte_carlo.instruments, settings.regime_detection
    calendar = SessionCalendar(protocol.CALENDAR_CODE)
    engine = create_engine(
        settings.database.sqlalchemy_url(),
        pool_pre_ping=True,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )
    try:
        panel, regimes = load_history(
            engine,
            as_of=calendar.bounds(protocol.LAST_SESSION)[1],
            # The first session has no return.
            sessions=len(protocol.protocol_sessions(calendar)) - 1,
            symbols=symbols,
            regime_config=WalkForwardConfig(**regime.model_dump(exclude={"instruments"})),
            regime_symbol=regime.instruments[0],
            calendar=calendar,
        )
    finally:
        engine.dispose()
    report, _ = evaluate(
        panel,
        regimes,
        decisions=protocol.locked_rebalance_dates(calendar),
        periods=protocol.EXIT_PERIODS,
        lookback_sessions=protocol.LOOKBACK_RETURNS,
        cash_column=symbols.index(CASH_SYMBOL),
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
                "solves": report.exit_test.solves,
            },
            sort_keys=True,
        )
    )
    return 0
