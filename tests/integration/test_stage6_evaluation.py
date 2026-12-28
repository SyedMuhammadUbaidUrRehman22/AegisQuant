"""Stored features and regimes -> the evaluation of all strategies, on PostgreSQL."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.persistence import FeatureRepository
from monte_carlo.calibration import RETURN_FEATURE
from portfolio_optimization.evaluation import protocol
from portfolio_optimization.evaluation import report as report_module
from portfolio_optimization.evaluation.measures import sharpe_ratio
from portfolio_optimization.evaluation.report import evaluate, load_history
from portfolio_optimization.evaluation.simulation import simulate
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from portfolio_optimization.service import Strategy, run_portfolio
from portfolio_optimization.tables import portfolio_runs
from tests.integration.test_stage3_materialization import SESSIONS
from tests.integration.test_stage5_calibration import TWO_STATES, _bar_end, _materialize, _seed
from tests.integration.test_stage5_scenarios import _count, _instruments
from tests.integration.test_stage6_service import _store_returns

pytestmark = pytest.mark.database
SYMBOLS = ("SPY", "TLT", "SHY", "GLD", "USO")


def test_evaluation_buys_what_the_command_stores(clean_engine: Engine) -> None:
    """``python -m portfolio_optimization``, run date by date, gives the ``regime`` strategy.

    The other ETFs follow SPY, so its regimes matter for all of them.
    """

    spy = _seed(clean_engine)
    stored_rows = FeatureRepository(clean_engine).read_as_of(_bar_end(SESSIONS - 1))
    market = [row["value"] for row in stored_rows if row["feature_name"] == RETURN_FEATURE][1:]
    noise = np.random.default_rng(2).normal(0, [0.002, 0.001, 0.002, 0.002], (len(market), 4))
    sessions = [_bar_end(session) for session in range(1, SESSIONS)]
    ids = _instruments(clean_engine, *SYMBOLS[1:])
    followers = np.outer(market, [0.3, 0.05, 0.5, 1.5]) + noise
    _store_returns(clean_engine, ids, sessions, followers)
    _materialize(clean_engine, SESSIONS - 1)
    # The short fixture has thin states and few refits; the limits have their own unit tests.
    limits = {"min_state_sessions": 5.0, "max_label_drift": 10.0}
    decisions = (160, 181, 202)
    strategy = Strategy(
        symbols=SYMBOLS,
        lookback_sessions=150,
        settings=OPTIMIZED["regime"],
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
        **limits,
    )
    stored = [
        run_portfolio(
            clean_engine, strategy, as_of=_bar_end(session), is_accepted=lambda _: True
        ).record
        for session in decisions
    ]

    panel, regimes = load_history(
        clean_engine,
        as_of=_bar_end(SESSIONS - 1),
        sessions=len(sessions),
        symbols=SYMBOLS,
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
    )
    assert panel.instrument_ids == (spy, *ids)
    report, simulations = evaluate(
        panel,
        replace(regimes, **limits),
        decisions=[_bar_end(session).date() for session in decisions],
        periods={},
        lookback_sessions=150,
        cash_column=SYMBOLS.index("SHY"),
    )
    np.testing.assert_array_equal(
        simulations["regime"].targets, [record.target.weights for record in stored]
    )
    assert report.regimes_unusable_dates == 0
    in_use = [record.regimes.risk_estimate for record in stored]
    assert set(in_use) == {"normal", "regime"}
    assert report.normal_risk_dates["regime"] == in_use.count("normal")


def test_command_writes_the_report_and_stores_nothing(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The locked protocol, shortened to 2026 and five ETFs without stored regimes."""

    monkeypatch.setattr(protocol, "FIRST_SESSION", date(2026, 1, 2))
    monkeypatch.setattr(protocol, "LOOKBACK_RETURNS", 150)
    monkeypatch.setattr(protocol, "EXIT_PERIODS", {"week": (date(2026, 9, 14), date(2026, 9, 18))})
    calendar = SessionCalendar(protocol.CALENDAR_CODE)
    days = protocol.protocol_sessions(calendar)
    decisions = protocol.rebalance_dates(days)
    monkeypatch.setattr(protocol, "locked_rebalance_dates", lambda _: decisions)
    volatility = [0.01, 0.006, 0.001, 0.009, 0.02]
    returns = np.random.default_rng(0).normal(0, volatility, (len(days) - 1, 5))
    closes = [calendar.bounds(day)[1] for day in days[1:]]
    _store_returns(clean_engine, _instruments(clean_engine, *SYMBOLS), closes, returns)
    settings = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    market = settings.monte_carlo.model_copy(update={"instruments": SYMBOLS})
    shortened = settings.model_copy(update={"monte_carlo": market})
    monkeypatch.setattr(report_module, "load_settings", lambda: shortened)
    monkeypatch.setattr(
        report_module,
        "create_engine",
        lambda _, **options: create_engine(database_url, **options),
    )

    assert report_module.main(["--output-dir", str(tmp_path / "new" / "folder")]) == 0
    printed = json.loads(capsys.readouterr().out)
    report = json.loads(Path(printed["json"]).read_text(encoding="utf-8"))
    assert (report["first_decision"], report["decisions"]) == ("2026-08-10", len(decisions))
    assert report["regimes_unusable_dates"] == len(decisions) == 3
    # None of the week's five sessions is a decision.
    assert printed["solves"] == report["exit_test"]["solves"] == 5 * (3 + 5)
    assert printed["conclusion"] == report["conclusion"]
    assert report["measures"]["week"]["equal_weight"]["sessions"] == 5
    # Sharpe ratios are above SHY. The first session has no return, so rows count from the second.
    rows = [days.index(day) - 1 for day in decisions]
    equal = simulate(returns, rows, lambda *_: np.full(5, 0.2))
    held = slice(equal.first_session, equal.first_session + len(equal.returns))
    expected = sharpe_ratio(equal.returns - np.expm1(returns[held, SYMBOLS.index("SHY")]))
    assert report["measures"]["all"]["equal_weight"]["sharpe_ratio"] == pytest.approx(expected)
    assert f"**{report['conclusion']}.**" in Path(printed["markdown"]).read_text(encoding="utf-8")
    assert _count(clean_engine, portfolio_runs) == 0
