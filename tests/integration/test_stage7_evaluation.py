"""The Stage 7 evaluation against the real commands, and its own command, on PostgreSQL."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.persistence import FeatureRepository
from monte_carlo.calibration import RETURN_FEATURE
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.report import load_history
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from portfolio_optimization.service import Strategy, run_portfolio
from risk_engine.artifacts import ResetRecord
from risk_engine.contracts import LimitCheck
from risk_engine.evaluation import protocol
from risk_engine.evaluation import report as report_module
from risk_engine.evaluation.report import evaluate
from risk_engine.persistence import RiskRepository
from risk_engine.service import check_portfolio, monitor_holdings
from risk_engine.tables import kill_switch_trips, risk_decisions
from tests.integration.test_stage3_materialization import SESSIONS
from tests.integration.test_stage5_calibration import TWO_STATES, _bar_end, _materialize, _seed
from tests.integration.test_stage5_scenarios import _count, _instruments
from tests.integration.test_stage6_service import _store_returns
from tests.integration.test_stage7_decisions import _save_reset
from tests.integration.test_stage7_service import SYMBOLS

pytestmark = pytest.mark.database


def _use_periods(monkeypatch: pytest.MonkeyPatch, first: date, last: date) -> None:
    periods = dict.fromkeys(("calm", "covid", "rate_hikes"), (first, last))
    monkeypatch.setattr(stage_6, "EXIT_PERIODS", periods)
    monkeypatch.setattr(protocol, "CRISES", periods)


def _not_passed(checks: tuple[LimitCheck, ...]) -> dict[tuple[Any, ...], float | None]:
    """The measured value of each check that did not pass, by everything else that it says."""

    return {
        (check.rule, check.subject, check.result, check.limit, check.reason): check.measured
        for check in checks
        if check.result != "passed"
    }


def test_the_replay_decides_like_the_commands(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``portfolio_optimization``, ``monitor`` and ``check``, run date by date.

    As in Stage 7's protocol, a trip is reset after a fixed time and not by a controlled recovery.

    The ETFs follow SPY, so its regimes matter for all of them. All but SPY also lose 1.3% a day in
    sessions 164 to 179.
    """

    monkeypatch.setattr(protocol, "RESET_AFTER_SESSIONS", 20)
    _seed(clean_engine)
    stored = FeatureRepository(clean_engine).read_as_of(_bar_end(SESSIONS - 1))
    market = [row["value"] for row in stored if row["feature_name"] == RETURN_FEATURE][1:]
    noise = np.random.default_rng(2).normal(0, 0.002, (len(market), 5))
    followers = np.outer(market, [0.4, 0.1, 0.1, 0.03, 0.1]) + noise
    followers[163:179] -= 0.013
    sessions = [_bar_end(session) for session in range(1, SESSIONS)]
    _store_returns(clean_engine, _instruments(clean_engine, *SYMBOLS[1:]), sessions, followers)
    _materialize(clean_engine, SESSIONS - 1)
    # The short fixture has thin states and few refits; the limits have their own unit tests.
    limits = {"min_state_sessions": 5.0, "max_label_drift": 10.0}
    strategy = Strategy(
        symbols=SYMBOLS,
        lookback_sessions=160,
        settings=OPTIMIZED["regime"],
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
        **limits,
    )

    decisions, made, trips = (160, 169, 178, 187, 196, 205), [], {}
    for session in decisions:
        now = _bar_end(session)
        run_portfolio(
            clean_engine, strategy, as_of=now, is_accepted=RiskRepository(clean_engine).is_accepted
        )
        for trip in monitor_holdings(
            clean_engine, strategy, as_of=now, settings=protocol.LIMITS
        ).open_trips:
            trips[trip.session.date()] = (trip.trip.drawdown, None)
            if (now - trip.session).days >= 20:
                _save_reset(clean_engine, ResetRecord(trip, now, "A. Person", "Reviewed"))
                trips[trip.session.date()] = (trip.trip.drawdown, now.date())
        made.append(
            check_portfolio(
                clean_engine,
                strategy,
                as_of=now,
                settings=protocol.LIMITS,
                simulation=SimulationConfig(n_paths=500, n_steps=21, seed=0),
            ).record.decision
        )

    panel, regimes = load_history(
        clean_engine,
        as_of=_bar_end(SESSIONS - 1),
        sessions=len(sessions),
        symbols=SYMBOLS,
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
    )
    _use_periods(monkeypatch, _bar_end(165).date(), _bar_end(185).date())
    report = evaluate(
        panel,
        replace(regimes, **limits),
        symbols=SYMBOLS,
        decisions=[_bar_end(session).date() for session in decisions],
        loss_days=[_bar_end(session).date() for session in range(162, 228)],
        early_decisions=[_bar_end(session).date() for session in (1, 22)],
        lookback_sessions=160,
        refit_interval_sessions=TWO_STATES.refit_interval_sessions,
    )
    replayed = report.replays["regime"]
    assert {
        trip.day: (pytest.approx(trip.drawdown, rel=1e-9), trip.reset) for trip in replayed.trips
    } == trips
    for ours, theirs in zip(replayed.judgements, made, strict=True):
        assert ours.outcome == theirs.outcome
        assert _not_passed(ours.failed) == pytest.approx(_not_passed(theirs.checks), rel=1e-9)
    # The switch tripped, blocked two portfolios and was reset. The next one was still too risky.
    assert [decision.outcome for decision in made] == [
        "accepted",
        "accepted_reducing_risk",
        *["vetoed"] * 3,
        "accepted_reducing_risk",
    ]
    assert [reset for _, reset in trips.values()] == [_bar_end(196).date()]


def test_command_writes_the_report_and_stores_nothing(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The locked protocol, shortened to 2026 and six ETFs without stored regimes."""

    monkeypatch.setattr(stage_6, "FIRST_SESSION", date(2026, 1, 2))
    monkeypatch.setattr(stage_6, "LOOKBACK_RETURNS", 165)
    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    days = stage_6.protocol_sessions(calendar)
    decisions = stage_6.rebalance_dates(days)
    losses = days[days.index(decisions[0]) + 2 : days.index(decisions[-1]) + 23]
    monkeypatch.setattr(stage_6, "locked_rebalance_dates", lambda _: decisions)
    monkeypatch.setattr(protocol, "return_dates", lambda _: losses)
    monkeypatch.setattr(protocol, "financial_crisis_decisions", lambda _: days[1:44:21])
    _use_periods(monkeypatch, date(2026, 9, 14), date(2026, 9, 18))
    returns = np.random.default_rng(0).normal(0, 0.006, (len(days) - 1, len(SYMBOLS)))
    closes = [calendar.bounds(day)[1] for day in days[1:]]
    _store_returns(clean_engine, _instruments(clean_engine, *SYMBOLS), closes, returns)
    settings = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    market = settings.monte_carlo.model_copy(update={"instruments": SYMBOLS})
    shortened = settings.model_copy(update={"monte_carlo": market})
    used: dict[str, Any] = {}

    def connect(_: object, **options: Any) -> Engine:
        used.update(options)
        return create_engine(database_url, **options)

    monkeypatch.setattr(report_module, "load_settings", lambda: shortened)
    monkeypatch.setattr(report_module, "create_engine", connect)
    folder = tmp_path / "new" / "folder"

    # Only the returns that the protocol names are evaluated.
    with pytest.raises(ValueError, match="fixed for 2fd4aa194cb7") as refused:
        report_module.main(["--output-dir", str(folder)])
    assert not folder.exists() and capsys.readouterr().out == ""
    found = re.search(r"data_hash (\w{12}),", str(refused.value))
    assert found is not None
    monkeypatch.setattr(protocol, "DATA_HASH_PREFIX", found[1])

    assert report_module.main(["--output-dir", str(folder)]) == 0
    assert used["connect_args"] == {"options": "-c default_transaction_read_only=on"}
    printed = json.loads(capsys.readouterr().out)
    report = json.loads(Path(printed["json"]).read_text(encoding="utf-8"))
    assert report["data_hash"].startswith(found[1])
    assert (report["first_loss"], report["last_loss"]) == (str(losses[0]), str(losses[-1]))
    assert report["test"]["forecasts"] == len(losses) == 63
    assert printed["conclusion"] == report["conclusion"]
    assert printed["breaches"] == report["test"]["breaches"] == len(report["breaches"])
    # Without any regime history the engine accepts no portfolio that asked for regimes.
    assert printed["vetoed"] == {"regime": 3, "equal_weight": 0, "equal_weight_2008": 0}
    (reason,) = {
        check["rule"]
        for item in report["replays"]["regime"]["judgements"]
        for check in item["failed"]
    }
    assert reason == "regime_signal"
    assert len(report["replays"]["equal_weight_2008"]["judgements"]) == 3
    week = report["replays"]["equal_weight"]["measures"]["covid"]["with the engine"]
    assert week["sessions"] == 5 and week["volatility"] > 0
    assert f"**{report['conclusion']}.**" in Path(printed["markdown"]).read_text(encoding="utf-8")
    assert _count(clean_engine, risk_decisions) == _count(clean_engine, kill_switch_trips) == 0
