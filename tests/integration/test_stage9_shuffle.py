"""The shuffle test on a finished run over a made-up market: it uses what the run has stored."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine

pytest.importorskip("torch")

from backtesting.contracts import settings_hash
from backtesting.evaluation import protocol
from backtesting.evaluation.shuffle import _problem, read_inputs, run_shift
from backtesting.evaluation.shuffle_report import read_regimes, shuffle_run
from backtesting.harness.prices import read_returns
from monte_carlo.calibration import RegimeCalibration
from portfolio_optimization.evaluation.report import evaluate as evaluate_stage_6
from tests.integration.test_stage9_report import _finish_run, _known, _without_forecast
from tests.integration.test_stage9_runner import (
    CALENDAR,
    CLOSES,
    DATES,
    DECISIONS,
    SYMBOLS,
    _settings,
    _strategy,
)

pytestmark = pytest.mark.database


def test_the_shuffle_test_knows_what_the_run_knew(
    clean_engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(protocol, "CLOSEST_SHIFT", 3)
    settings = _settings(tmp_path)
    strategy, days = _strategy(settings), [close.date() for close in DATES]
    _finish_run(clean_engine, settings)
    # As in the command, the returns go on after the run, because the last portfolio is held longer.
    returns = read_returns(clean_engine, SYMBOLS, CALENDAR, as_of=CLOSES[-1], sessions=len(CLOSES))
    regimes = read_regimes(clean_engine, strategy, DATES[-1])
    shared = {"decisions": days, "lookback_sessions": 160, "cash_column": SYMBOLS.index("SHY")}
    inputs = read_inputs(returns, regimes, **shared)

    # Without a shift, every decision has the risk estimate that the run read at its close.
    known = _known(clean_engine, settings, _without_forecast)
    assert inputs.decisions == tuple(known)
    for number, session in enumerate(known):
        ours, theirs = _problem(inputs, number, 0), known[session].inputs.problems["regime"]
        np.testing.assert_allclose(ours.covariance, theirs.covariance, rtol=1e-12)
        np.testing.assert_allclose(ours.expected_returns, theirs.expected_returns, rtol=1e-12)
        stored = strategy.calibrate(clean_engine, DATES[number]).regimes
        assert isinstance(stored, RegimeCalibration)
        own = inputs.signal[session - DECISIONS[0] + 1]
        np.testing.assert_allclose(sorted(own), sorted(stored.parameters.initial), rtol=1e-12)

    report = shuffle_run(
        clean_engine,
        settings,
        strategy=strategy,
        returns=returns,
        dates=DATES,
        shifts=(3, 9, 18),
        workers=1,
    )
    assert (report.decisions, report.sessions) == (6, DECISIONS[-1] - DECISIONS[0] + 1)
    assert report.data_hash == returns.data_hash
    assert report.settings_hash == settings_hash(settings)
    assert report.result.real == run_shift(inputs, 0)
    assert [run.shift for run in report.result.shifted] == [3, 9, 18]

    # The real run is the strategy of Stage 6.
    stage_6, _ = evaluate_stage_6(returns, regimes, periods={}, **shared)
    expected = stage_6.measures["all"]["regime"]
    assert report.result.real.sharpe_ratio == expected.sharpe_ratio
    assert report.result.real.volatility == expected.volatility
