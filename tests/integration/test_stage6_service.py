"""Stored features and regimes -> optimized, checked and stored portfolios, on PostgreSQL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date, datetime

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine, select

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.computation import FeatureObservation
from feature_engineering.persistence import FeatureRepository
from feature_engineering.registry import FeatureRegistry
from monte_carlo.calibration import RETURN_FEATURE
from portfolio_optimization import cli, service
from portfolio_optimization.contracts import FloatArray, OptimizationError, RegimeStatus
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.service import HeldWeights, PortfolioRun, Strategy, run_portfolio
from portfolio_optimization.tables import portfolio_runs, portfolio_weights
from tests.integration.test_stage3_materialization import SESSIONS
from tests.integration.test_stage5_calibration import TWO_STATES, _bar_end, _materialize, _seed
from tests.integration.test_stage5_scenarios import _count, _instruments

pytestmark = pytest.mark.database
SETTINGS = load_settings("dev", environ={})
STRATEGY = SETTINGS.portfolio_optimization.model_copy(update={"max_weight": 0.6})


def _store_returns(
    engine: Engine, ids: Sequence[int], sessions: Sequence[datetime], returns: FloatArray
) -> None:
    feature = FeatureRegistry().get(RETURN_FEATURE)
    FeatureRepository(engine).materialize(
        [
            FeatureObservation(
                instrument_id=instrument_id,
                feature_name=feature.name,
                feature_version=feature.version,
                definition_hash=feature.definition_hash,
                bar_end_at=stamp,
                feature_as_of=stamp,
                value=float(value),
                missing_reason="available",
            )
            for stamp, row in zip(sessions, returns, strict=True)
            for instrument_id, value in zip(ids, row, strict=True)
        ]
    )


def _run(
    engine: Engine, session: int, held_weights: HeldWeights | None = None, **changes: object
) -> PortfolioRun:
    """Every portfolio counts as accepted here. Vetoes have their own tests in Stage 7."""

    strategy = Strategy(
        symbols=("SPY", "TLT", "USO"),
        lookback_sessions=150,
        settings=STRATEGY.model_copy(update=changes),
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
        # The short fixture has thin states and few refits; the limits have their own unit tests.
        min_state_sessions=5,
        max_label_drift=10,
    )
    return run_portfolio(
        engine,
        strategy,
        as_of=_bar_end(session),
        is_accepted=lambda _: True,
        held_weights=held_weights,
    )


def test_each_portfolio_starts_from_the_one_before(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SPY is calm in sessions 180-209 and stressed before and after. TLT and USO follow it."""

    spy = _seed(clean_engine)
    stored = FeatureRepository(clean_engine).read_as_of(_bar_end(SESSIONS - 1))
    market = np.array([row["value"] for row in stored if row["feature_name"] == RETURN_FEATURE][1:])
    noise = np.random.default_rng(1).normal(0, 0.002, (len(market), 2))
    returns = np.column_stack([market, market[:, None] * [0.3, 1.5] + noise])
    ids = (spy, *_instruments(clean_engine, "TLT", "USO"))
    sessions = [_bar_end(session) for session in range(1, SESSIONS)]
    _store_returns(clean_engine, ids[1:], sessions, returns[:, 1:])

    first = _run(clean_engine, 160)
    assert first.created and first.previous_as_of is None
    assert (first.record.regimes.fallback_reason or "").startswith("no_history")
    # At normal risk the default returns make equal weight the best portfolio.
    np.testing.assert_allclose(first.record.target.weights, 1 / 3, atol=1e-6)
    assert not _run(clean_engine, 160).created

    _materialize(clean_engine, 212)
    calm, stressed = _run(clean_engine, 190), _run(clean_engine, 212)
    for run, since in ((calm, 160), (stressed, 190)):
        assert run.created and run.previous_as_of == _bar_end(since)
        assert run.record.regimes.used
    # Decided in session 160 and traded in 161, so sessions 162-190 moved the weights.
    # Row 0 of ``returns`` is session 1.
    value = first.record.target.weights * np.exp(returns[161:190].sum(axis=0))
    previous = calm.record.problem.previous_weights
    assert previous is not None
    np.testing.assert_allclose(previous, value / value.sum(), rtol=1e-12)
    assert stressed.record.regimes.risk_estimate == "regime"
    assert np.abs(stressed.record.target.weights - 1 / 3).max() > 0.03

    replay = _run(clean_engine, 190)
    assert not replay.created and replay.record.portfolio_key == calm.record.portfolio_key
    # Session 160 was stored before its regimes existed.
    with pytest.raises(ValueError, match="made from other data"):
        _run(clean_engine, 160)
    with pytest.raises(ValueError, match="run dates in order"):
        _run(clean_engine, 180)
    with monkeypatch.context() as patch:
        patch.setattr(service, "optimize_mean_variance", _failed_solve)
        with pytest.raises(OptimizationError):
            _run(clean_engine, 229)
    assert (_count(clean_engine, portfolio_runs), _count(clean_engine, portfolio_weights)) == (3, 9)
    latest = PortfolioRepository(clean_engine).load(stressed.record.portfolio_key)
    assert latest.target.weights.tobytes() == stressed.record.target.weights.tobytes()

    # Another setting is another strategy: it holds nothing yet, and any date may be its first.
    other = _run(clean_engine, 180, regime_effect="none")
    assert other.created and other.previous_as_of is None
    assert other.record.regimes == RegimeStatus()
    assert other.record.calibration_config["regime_conditioning"] is False


def test_portfolios_start_from_what_the_account_holds(clean_engine: Engine) -> None:
    ids = _instruments(clean_engine, "SPY", "TLT", "USO")
    returns = np.random.default_rng(2).normal(0, 0.01, (200, 3))
    _store_returns(clean_engine, ids, [_bar_end(session) for session in range(1, 201)], returns)
    first = _run(clean_engine, 160, lambda *_: None, regime_effect="none")
    assert first.record.problem.previous_weights is None

    # Only a part was bought, so 60% is still cash. The accepted portfolio does not matter.
    asked: list[tuple[datetime, tuple[int, ...]]] = []

    def held_weights(cutoff: datetime, instrument_ids: tuple[int, ...]) -> FloatArray:
        asked.append((cutoff, instrument_ids))
        return np.array([0.3, 0.1, 0.0])

    second = _run(clean_engine, 180, held_weights, regime_effect="none")
    assert asked == [(_bar_end(180), ids)]
    assert second.created and second.previous_as_of == _bar_end(160)
    # Every asset is bought from cash up to a third, so half of 0.6 is the one-way turnover.
    np.testing.assert_allclose(second.record.target.weights, 1 / 3, atol=1e-6)
    assert second.record.target.turnover == pytest.approx(0.3, abs=1e-6)
    stored = PortfolioRepository(clean_engine).load(second.record.portfolio_key)
    assert stored.problem.previous_weights is not None
    assert stored.problem.previous_weights.tolist() == [0.3, 0.1, 0.0]

    # The same account gives the same run, and another one cannot replace it.
    assert not _run(clean_engine, 180, held_weights, regime_effect="none").created
    with pytest.raises(ValueError, match="made from other data or holdings"):
        _run(clean_engine, 180, lambda *_: None, regime_effect="none")


def _failed_solve(_problem: object) -> None:
    raise OptimizationError("the solver stopped")


def test_command_goes_from_stored_features_to_stored_weights(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calendar, symbols = SessionCalendar("XNYS"), ("SPY", "TLT", "USO")
    last_close = calendar.bounds(date(2026, 12, 4))[1]
    days = calendar.expected_completed_sessions(
        date(2026, 8, 3), date(2026, 12, 5), as_of=last_close
    )
    returns = np.random.default_rng(0).normal(0, [0.01, 0.005, 0.02], (len(days), 3))
    _store_returns(
        clean_engine,
        _instruments(clean_engine, *symbols),
        [calendar.bounds(day)[1] for day in days],
        returns,
    )
    market = SETTINGS.monte_carlo.model_copy(
        update={"instruments": symbols, "lookback_sessions": 60}
    )
    changes = {"monte_carlo": market, "portfolio_optimization": STRATEGY}
    loaded = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    monkeypatch.setattr(cli, "load_settings", lambda: loaded.model_copy(update=changes))
    monkeypatch.setattr(cli, "create_engine", lambda *_, **__: create_engine(database_url))

    def command(as_of: str) -> dict[str, object]:
        assert cli.main(["--as-of", as_of]) == 0
        printed: dict[str, object] = json.loads(capsys.readouterr().out)
        return printed

    friday = command("2026-12-04T21:00:00Z")
    assert friday["created"] is True and friday["as_of"] == last_close.isoformat()
    # No session was completed since, so Sunday's run is Friday's.
    assert command("2026-12-06T12:00:00Z") == friday | {"created": False}
    with clean_engine.connect() as connection:
        stored = connection.scalars(
            select(portfolio_weights.c.weight).order_by(portfolio_weights.c.instrument_id)
        ).all()
    assert friday["weights"] == {
        symbol: round(weight, 6) for symbol, weight in zip(symbols, stored, strict=True)
    }
    assert sum(stored) == pytest.approx(1.0, abs=1e-6)
