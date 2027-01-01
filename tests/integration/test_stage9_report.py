"""The comparison of the strategies, on finished runs over a made-up market with a crash."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine

pytest.importorskip("torch")

from backtesting.contracts import StepRecord, settings_hash
from backtesting.evaluation import accounts, protocol
from backtesting.evaluation.accounts import Forecast, Known, StrategyRun, follow, read_known
from backtesting.evaluation.measures import best_by_luck, deflated_sharpe_ratio
from backtesting.evaluation.report import (
    EvaluationReport,
    ValuesDiffer,
    _events,
    evaluate,
    read_market,
    require_same_values,
    write_report,
)
from backtesting.harness.prices import read_returns
from config.settings import Settings
from data_pipeline.ingestion.service import code_state
from execution_engine.evaluation.history import MarketHistory
from execution_engine.evaluation.rules import EngineRules
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from tests.integration.conftest import empty_tables
from tests.integration.test_stage5_scenarios import _instruments
from tests.integration.test_stage9_runner import (
    CALENDAR,
    CLOSES,
    DATES,
    DECISIONS,
    END,
    SYMBOLS,
    _backtest,
    _Market,
    _settings,
    _strategy,
)

pytestmark = pytest.mark.database

# The first close has no return, so a session is one row earlier in the returns.
ROWS = tuple(session - 1 for session in DECISIONS)


def _finish_run(
    engine: Engine, settings: Settings, **market: Any
) -> tuple[MarketHistory, tuple[StepRecord, ...]]:
    """Do a run. Returns its market as the comparison reads it, and its records."""

    fixture = _Market(engine, _instruments(engine, *SYMBOLS), **market)
    fixture.load(CLOSES[-1].date())
    records = _backtest(fixture, settings, load=None).run()
    returns = read_returns(engine, SYMBOLS, CALENDAR, as_of=END, sessions=CLOSES.index(END) + 1)
    return read_market(engine, SYMBOLS, returns, CLOSES[0]), records


def _known(engine: Engine, settings: Settings, forecast: Forecast) -> dict[int, Known]:
    strategy = _strategy(settings)
    return {
        row: read_known(engine, strategy, forecast, as_of)
        for row, as_of in zip(ROWS, DATES, strict=True)
    }


def _without_forecast(as_of: datetime) -> None:
    return None


def _made_up_forecast(as_of: datetime) -> dict[int, float] | None:
    """A day moves SHY by 8% and the others by 2%. There is no forecast for the first date."""

    if as_of == DATES[0]:
        return None
    return {item: 0.08**2 if item == SYMBOLS.index("SHY") + 1 else 0.02**2 for item in range(1, 7)}


def _follow(
    name: str, market: MarketHistory, known: Mapping[int, Known], settings: Settings
) -> StrategyRun:
    end = len(market.panel.sessions) - 1
    return follow(name, market, known, end=end, settings=settings, strategy=_strategy(settings))


class _Evaluated:
    """What the comparison found, read before the next test empties the tables."""

    def __init__(self, engine: Engine, settings: Settings) -> None:
        self.settings, (self.market, _) = settings, _finish_run(engine, settings)
        self.known = _known(engine, settings, _made_up_forecast)
        self.without = _known(engine, settings, _without_forecast)
        self.report, self.daily = evaluate(
            engine,
            settings,
            strategy=_strategy(settings),
            forecast=_made_up_forecast,
            market=self.market,
            dates=DATES,
            end=END,
        )
        run = _follow("regime", self.market, self.known, settings)
        self.refusals = [
            _refusal(lambda changed=changed: require_same_values(engine, self.market, changed))
            for changed in _changed(run)
        ]


def _changed(run: StrategyRun) -> list[StrategyRun]:
    """A cent too much at one close, less than half a cent, and one close too few."""

    values = [run.account.values.copy() for _ in range(2)]
    values[0][170] += 0.01
    values[1][170] += 0.004
    accounts = [replace(run.account, values=item) for item in values]
    fewer = range(run.account.sessions.start, run.account.sessions.stop - 1)
    accounts.append(replace(run.account, sessions=fewer))
    return [replace(run, account=account) for account in accounts]


def _refusal(compare: Callable[[], int]) -> str | int:
    try:
        return compare()
    except ValuesDiffer as error:
        return str(error)


@pytest.fixture(scope="module")
def evaluated(migrated_engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> _Evaluated:
    empty_tables(migrated_engine)
    return _Evaluated(migrated_engine, _settings(tmp_path_factory.mktemp("checkpoints")))


@pytest.fixture(scope="module")
def report(evaluated: _Evaluated) -> EvaluationReport:
    return evaluated.report


def test_the_default_strategy_is_the_run_on_the_database(report: EvaluationReport) -> None:
    """At every close, through the crash, the halt, the sale of GLD and the recovery."""

    assert report.compared_closes == 23
    regime = report.strategies["regime"]
    assert [str(event) for event in regime.events] == [
        "2023-09-05 tripped at a drawdown of 19.0%",
        "2023-09-15 sold 635 shares of GLD, which was above its limit",
        "2023-09-21 recovered at a drawdown of 7.7%",
    ]
    # From the session after the trip to that of the recovery.
    assert regime.halted == 180 - 168


def test_a_cent_at_one_close_is_noticed(evaluated: _Evaluated) -> None:
    cent, rounding, fewer = evaluated.refusals
    assert "on 2023-09-08 the account in memory was worth $" in str(cent)
    assert rounding == 23
    assert fewer == "the run on the database was not settled on the same sessions"


@pytest.mark.parametrize(
    ("name", "gold", "waiting", "reason", "expected"),
    [
        # Two ETFs are above their limit at once, and a third one on the next date.
        (
            "historical_returns",
            (-0.02, 0.06),
            6,
            "QQQ is above its limit, so 485 shares are sold",
            [
                "2023-09-01 tripped at a drawdown of 15.5%",
                "2023-09-15 sold 411 shares of SPY, which was above its limit",
                "2023-09-15 sold 485 shares of QQQ, which was above its limit",
                "2023-09-21 sold 454 shares of SHY, which was above its limit",
                "2023-09-27 recovered at a drawdown of 15.0%",
            ],
        ),
        # The account would lose more without GLD, so the risk engine refuses its sale.
        (
            "regime",
            (0.06, 0.0),
            6,
            "GLD stays above its limit, because the one-day VaR would rise",
            [
                "2023-09-06 tripped at a drawdown of 17.6%",
                "2023-09-21 recovered at a drawdown of 5.9%",
            ],
        ),
        # The drawdown is still too large at the first date after the sale.
        (
            "regime_risk_aversion",
            (-0.02, 0.0),
            2,
            "is not resolved: its drawdown is 22.33% now, limit 15.00%",
            [
                "2023-09-05 tripped at a drawdown of 18.3%",
                "2023-09-11 sold 1,301 shares of GLD, which was above its limit",
                "2023-09-21 recovered at a drawdown of 12.1%",
            ],
        ),
    ],
    ids=["sales", "sale_refused", "recovery_refused"],
)
def test_other_strategies_and_markets_are_also_those_of_a_run_on_the_database(
    clean_engine: Engine,
    tmp_path: Path,
    name: str,
    gold: tuple[float, float],
    waiting: int,
    reason: str,
    expected: list[str],
) -> None:
    """The run on the database can be given the settings of every strategy that is optimized."""

    settings = _settings(tmp_path)
    rule = settings.backtesting.model_copy(update={"recovery_after_sessions": waiting})
    settings = settings.model_copy(update={"backtesting": rule})
    own = settings.model_copy(update={"portfolio_optimization": OPTIMIZED[name]})
    market, records = _finish_run(clean_engine, own, gold=gold)
    run = _follow(name, market, _known(clean_engine, settings, _without_forecast), settings)
    assert require_same_values(clean_engine, market, run) == 23
    assert [str(event) for event in _events(run, market)] == expected
    reasons = [str(item.reason) for item in records if item.step == "account"]
    assert any(reason in item for item in reasons), reasons


def test_every_strategy_has_an_account_of_its_own(evaluated: _Evaluated) -> None:
    rows = list(csv.DictReader(io.StringIO(evaluated.daily)))
    assert list(evaluated.report.strategies) == list(protocol.STRATEGIES)
    assert len(rows) == 8 * 23
    last = {row["strategy"]: row["value"] for row in rows if row["session"] == "2023-09-29"}
    assert list(last) == list(protocol.STRATEGIES)
    assert len(set(last.values())) == 8


def test_only_the_strategy_forecast_follows_the_forecasts(evaluated: _Evaluated) -> None:
    for number, row in enumerate(ROWS):
        with_it, without = (known[row].inputs for known in (evaluated.known, evaluated.without))
        for name in ("regime", "ewma"):
            np.testing.assert_array_equal(
                with_it.problems[name].covariance, without.problems[name].covariance
            )
        same = np.array_equal(
            with_it.problems["forecast"].covariance, without.problems["forecast"].covariance
        )
        assert same == (number == 0)
    followed = {
        name: [
            _follow(name, evaluated.market, known, evaluated.settings).account.values[-1]
            for known in (evaluated.known, evaluated.without)
        ]
        for name in ("forecast", "ewma")
    }
    assert followed["ewma"][0] == followed["ewma"][1]
    assert followed["forecast"][0] != followed["forecast"][1]
    # The report is made with them.
    reported = _daily(evaluated, "forecast")[-1]["value"]
    assert reported == f"{followed['forecast'][0]:.2f}"


def _daily(evaluated: _Evaluated, name: str) -> list[dict[str, str]]:
    rows = csv.DictReader(io.StringIO(evaluated.daily))
    return [row for row in rows if row["strategy"] == name]


def test_the_measures_follow_from_the_daily_values(evaluated: _Evaluated) -> None:
    """Worked out again from what the accounts were worth, and from the return of SHY."""

    report = evaluated.report
    assert (report.first_return, report.last_return) == (date(2023, 8, 31), date(2023, 9, 29))
    assert report.best_by_luck == best_by_luck(8, 21)
    shy = np.exp(evaluated.market.panel.values[-21:, SYMBOLS.index("SHY")]) - 1
    for name, strategy in report.strategies.items():
        found = strategy.performance["all"]
        # The day before the first return is the one on which the first orders were filled.
        values = np.array([float(row["value"]) for row in _daily(evaluated, name)])[-22:]
        excess = values[1:] / values[:-1] - 1 - shy
        assert found.total_return == pytest.approx(values[-1] / values[0] - 1, rel=1e-5)
        sharpe = excess.mean() / excess.std(ddof=1) * np.sqrt(252)
        assert found.sharpe_ratio == pytest.approx(sharpe, rel=1e-5)
        fall = (values / np.maximum.accumulate(values) - 1).min()
        assert found.worst_drawdown == pytest.approx(fall, rel=1e-5)
        confidence = deflated_sharpe_ratio(excess, 8)
        assert strategy.confidence.deflated_sharpe_ratio == pytest.approx(confidence, rel=1e-4)


def test_the_limits_on_regimes_get_what_was_known_at_the_close(
    evaluated: _Evaluated, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[EngineRules] = []

    def build(*arguments: Any) -> EngineRules:
        built.append(EngineRules(*arguments))
        return built[-1]

    monkeypatch.setattr(accounts, "EngineRules", build)
    for name in ("regime", "regime_risk_aversion", "ewma", "equal_weight"):
        _follow(name, evaluated.market, evaluated.known, evaluated.settings)
    model_ages = [[rules.regimes(row).model_age_sessions for row in ROWS] for rules in built]
    assert model_ages[0] == model_ages[1]
    assert all(age is not None for age in model_ages[0])
    assert model_ages[2] == model_ages[3] == [None] * len(ROWS)


def test_the_daily_exposure_adds_up_to_the_account(evaluated: _Evaluated) -> None:
    rows = list(csv.DictReader(io.StringIO(evaluated.daily)))
    for row in rows:
        shares = [float(row[name]) for name in ("equity", "bond", "commodity", "cash")]
        assert min(shares) >= 0.0
        assert sum(shares) == pytest.approx(1.0, abs=3e-6)
    first = [row for row in rows if row["session"] == "2023-08-29"]
    # The orders of the first decision are filled at the next session.
    assert {(row["cash"], row["var"]) for row in first} == {("1.000000", "0.000000")}
    regime = evaluated.report.strategies["regime"]
    measured = [float(row["var"]) for row in rows if row["strategy"] == "regime"][2:]
    assert len(measured) == 21
    assert regime.exposure["all"]["var"] == pytest.approx(np.mean(measured), abs=1e-6)
    assert regime.highest_var == pytest.approx(max(measured), abs=1e-6)
    assert regime.exposure["2023"] == regime.exposure["all"]


def test_the_report_names_what_it_is_made_from(evaluated: _Evaluated, tmp_path: Path) -> None:
    report = evaluated.report
    assert (report.code, report.uncommitted) == code_state()
    assert report.loaded_by == ("test",)
    assert report.data_hash == evaluated.market.panel.data_hash
    assert report.settings_hash == settings_hash(evaluated.settings)
    assert (report.decisions, report.strategies["regime"].performance["all"].sessions) == (6, 21)

    files = write_report(report, evaluated.daily, tmp_path / "reports")
    assert list(files) == ["report.md", "report.json", "daily.csv"]
    text = Path(files["report.md"]).read_text(encoding="utf-8")
    for named in (report.code, report.data_hash, report.settings_hash, "at all 23 closes"):
        assert named in text
    assert all(f"| `{name}` |" in text for name in protocol.STRATEGIES)
    # The made-up market has neither of the two periods.
    assert "## From" not in text
    stored = json.loads(Path(files["report.json"]).read_text(encoding="utf-8"))
    assert stored == json.loads(report.to_json())
    assert Path(files["daily.csv"]).read_text(encoding="utf-8") == evaluated.daily
