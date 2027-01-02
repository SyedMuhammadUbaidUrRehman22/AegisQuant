"""Forecasts of a walk-forward run on PostgreSQL: made as at the time, and stored once."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, Table, delete, func, select, update

pytest.importorskip("torch")

from backtesting.harness import forecasts as module
from backtesting.harness.forecasts import ForecastHistory, VolatilityForecast
from config.settings import RepresentationLearningSettings
from data_pipeline.schema.tables import ohlcv_bars
from feature_engineering.service import materialize_features
from representation_learning.artifacts import ForecastModelRecord
from representation_learning.evaluation.harness import EvaluationReport
from representation_learning.persistence import ForecastRepository
from representation_learning.service import run_stage4
from representation_learning.tables import forecast_models, forecasts
from representation_learning.training.checkpoint import (
    CheckpointError,
    load_checkpoint,
    save_checkpoint,
)
from representation_learning.training.config import LSTMConfig
from tests.integration.test_stage4_dataset import _bar_end, _seed

pytestmark = pytest.mark.database
CONFIG = LSTMConfig(hidden_size=4, max_epochs=2)
SESSIONS = 310
LAST = SESSIONS - 1
# Session 39 has the first complete window: 20 sessions of a volatility over 20 returns. After 60
# sessions to train and 40 to validate, the first model is trained. Then one follows every 50.
TRAINED = (138, 188, 238, 288)
YEAR = 50
# Stage 4 forecasts a year at once, and the run each session on its own. On some processors, like
# those of GitHub, the last digits of a 32-bit number depend on that.
ROUNDING = 1e-6
# The runner will ask on every 21st session.
DATES = (*range(100, LAST, 21), LAST)
Stored = tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]


@pytest.fixture()
def settings(tmp_path: Path) -> RepresentationLearningSettings:
    # model_construct skips the production minimum fold sizes to keep the tests small.
    return RepresentationLearningSettings.model_construct(
        instruments=("SPY", "QQQ"),
        features=("adjusted_log_return_1d", "rolling_annualized_volatility_20d", "momentum_20d"),
        sequence_length=20,
        initial_training_sessions=60,
        validation_sessions=40,
        test_sessions=YEAR,
        seed=0,
        checkpoint_dir=tmp_path,
    )


@pytest.fixture()
def prices(clean_engine: Engine) -> dict[int, np.ndarray]:
    """The adjusted closes by instrument id, with all features stored."""

    result = dict(
        _seed(clean_engine, name, seed, SESSIONS) for name, seed in (("SPY", 1), ("QQQ", 2))
    )
    materialize_features(clean_engine, as_of=_bar_end(LAST))
    return result


def _run(
    engine: Engine, settings: RepresentationLearningSettings, dates: tuple[int, ...] = DATES
) -> list[VolatilityForecast]:
    history = ForecastHistory(engine, settings, CONFIG)
    return [history.forecast(_bar_end(session)) for session in dates]


def _models(engine: Engine, settings: RepresentationLearningSettings) -> list[ForecastModelRecord]:
    family = ForecastHistory(engine, settings, CONFIG).family
    return list(ForecastRepository(engine).family_models(family, _bar_end(LAST)))


def _stored(engine: Engine, until: int = LAST) -> Stored:
    """All models and forecasts up to a session, except when they were written."""

    def rows(table: Table, time: Any) -> list[tuple[Any, ...]]:
        columns = [column for column in table.c if column.name != "created_at"]
        statement = select(*columns).where(time <= _bar_end(until))
        with engine.connect() as connection:
            return sorted((tuple(row) for row in connection.execute(statement)), key=repr)

    return (
        rows(forecast_models, forecast_models.c.trained_through),
        rows(forecasts, forecasts.c.bar_end_at),
    )


def _forget(engine: Engine) -> None:
    with engine.begin() as connection:
        connection.execute(delete(forecasts))
        connection.execute(delete(forecast_models))


def _change_judge(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[EvaluationReport], EvaluationReport]
) -> None:
    judge = module.judge_earlier_models

    def changed(*arguments: Any) -> EvaluationReport | None:
        report = judge(*arguments)
        return None if report is None else change(report)

    monkeypatch.setattr(module, "judge_earlier_models", changed)


def _with_verdict(report: EvaluationReport, approved: bool) -> EvaluationReport:
    return replace(report, promotions=(replace(report.promotions[0], promoted=approved),))


def test_models_are_those_of_stage_4_but_judged_by_earlier_years(
    clean_engine: Engine, settings: RepresentationLearningSettings, prices: dict[int, np.ndarray]
) -> None:
    _run(clean_engine, settings)
    models = _models(clean_engine, settings)
    assert [item.trained_through for item in models] == [_bar_end(item) for item in TRAINED]
    repository = ForecastRepository(clean_engine)
    mine = repository.read_point_in_time(models[0].family, _bar_end(LAST), promoted_only=False)

    evaluation = run_stage4(
        clean_engine, as_of=_bar_end(LAST), settings=settings, model_config=CONFIG
    )
    assert evaluation.family is not None and evaluation.family != models[0].family
    theirs = repository.read_point_in_time(evaluation.family, _bar_end(LAST), promoted_only=False)
    evaluated = repository.family_models(evaluation.family, _bar_end(LAST))
    # The same training data and the same weights. Stage 4 leaves the incomplete last year out.
    assert len(evaluated) == 3
    for one, other in zip(models[:3], evaluated, strict=True):
        for name in ("dataset_hash", "checkpoint_hash", "trained_from", "trained_through"):
            assert getattr(one, name) == getattr(other, name)
    assert len(theirs) == 3 * YEAR * 2
    same = mine[: len(theirs)]
    for key in ("instrument_id", "bar_end_at"):
        assert [row[key] for row in same] == [row[key] for row in theirs]
    np.testing.assert_allclose(
        [row["forecast"] for row in same],
        [row["forecast"] for row in theirs],
        rtol=0,
        atol=ROUNDING,
    )
    # Every session after the first training has a forecast, and 21 of them are in the last year.
    assert [row["bar_end_at"] for row in mine[::2]] == [
        _bar_end(session) for session in range(TRAINED[0] + 1, SESSIONS)
    ]

    # Stage 4 gives every model the results of all years, this run only those of earlier years.
    results = evaluated[0].fold_metrics
    assert all(item.fold_metrics == results for item in evaluated)
    assert [list(item.fold_metrics) for item in models] == [[], [0], [0, 1], [0, 1, 2]]
    judged = models[3].fold_metrics
    for year in (0, 1):
        assert judged[year] == pytest.approx(results[year], rel=0, abs=ROUNDING)
    # Five sessions were not over yet, which changes much more than rounding.
    assert abs(judged[2]["mse"] - results[2]["mse"]) > 100 * ROUNDING
    assert not models[0].promoted
    assert models[0].promotion_reason == "no results of earlier models yet"


def test_errors_count_only_sessions_that_were_over(
    clean_engine: Engine, settings: RepresentationLearningSettings, prices: dict[int, np.ndarray]
) -> None:
    _run(clean_engine, settings)
    model = _models(clean_engine, settings)[1]
    _, rows = _stored(clean_engine)
    errors = [
        (forecast - 0.5 * math.log(_realized(prices[instrument_id], _session(time)))) ** 2
        for _, instrument_id, time, forecast in rows
        if _session(time) + 5 <= TRAINED[1]
    ]
    assert len(errors) == (YEAR - 5) * 2
    assert model.fold_metrics[0]["mse"] == pytest.approx(np.mean(errors), rel=1e-9)


def _session(time: datetime) -> int:
    return (time - _bar_end(0)).days


def _realized(closes: np.ndarray, origin: int) -> float:
    """252 times the mean squared return of the five sessions after ``origin``."""

    squares = [
        math.log(closes[session] / closes[session - 1]) ** 2
        for session in range(origin + 1, origin + 6)
    ]
    return 252 * sum(squares) / 5


def test_an_approved_forecast_is_a_corrected_daily_variance(
    clean_engine: Engine,
    settings: RepresentationLearningSettings,
    prices: dict[int, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _change_judge(monkeypatch, lambda report: _with_verdict(report, approved=True))
    before, first_year, second_year = _run(clean_engine, settings, (TRAINED[0], 188, 200))
    assert before == VolatilityForecast(reason="no model yet: the first needs 100 sessions")
    assert first_year == VolatilityForecast(
        reason="model not approved: no results of earlier models yet"
    )
    _, rows = _stored(clean_engine)
    forecast = {(item, _session(time)): value for _, item, time, value in rows}
    # Session 195 is the last one whose five sessions are over at session 200.
    factors = [
        _realized(prices[item], origin) / math.exp(2 * value)
        for (item, origin), value in forecast.items()
        if origin <= 195
    ]
    assert len(factors) == (195 - TRAINED[0]) * 2
    correction = sum(factors) / len(factors)
    assert second_year.reason is None
    assert second_year.correction == pytest.approx(correction, rel=1e-9)
    assert second_year.daily_variances == pytest.approx(
        {item: correction * math.exp(2 * forecast[item, 200]) / 252 for item in prices}, rel=1e-9
    )


def test_a_model_that_lost_is_not_used(
    clean_engine: Engine,
    settings: RepresentationLearningSettings,
    prices: dict[int, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _change_judge(monkeypatch, lambda report: _with_verdict(report, approved=False))
    model_reason = _run(clean_engine, settings, (200,))[0].reason
    reason = _models(clean_engine, settings)[1].promotion_reason
    assert reason.startswith("pooled test MSE: lstm ")
    assert model_reason == f"model not approved: {reason}"


def test_the_rows_do_not_depend_on_the_calls(
    clean_engine: Engine,
    settings: RepresentationLearningSettings,
    prices: dict[int, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All at once, step by step, or with an interruption at every write."""

    at_once = _run(clean_engine, settings, (LAST,))
    expected = _stored(clean_engine)
    assert (len(expected[0]), len(expected[1])) == (4, (LAST - TRAINED[0]) * 2)

    # Later calls, also for earlier dates, add nothing.
    again = _run(clean_engine, settings, (150, LAST))
    assert _stored(clean_engine) == expected and again[-1] == at_once[-1]

    _forget(clean_engine)
    assert _run(clean_engine, settings)[-1] == at_once[-1]
    assert _stored(clean_engine) == expected

    _forget(clean_engine)
    interrupted = _interrupt_each_write_once(monkeypatch)
    while len(interrupted) < 8:
        with pytest.raises(KeyboardInterrupt):
            _run(clean_engine, settings, (LAST,))
    assert _run(clean_engine, settings, (LAST,)) == at_once
    assert len(interrupted) == 8  # Four models, and the forecasts of each.
    assert _stored(clean_engine) == expected


def _interrupt_each_write_once(monkeypatch: pytest.MonkeyPatch) -> set[tuple[str, str]]:
    """The first attempt at every write fails. Returns the writes that failed so far."""

    failed: set[tuple[str, str]] = set()
    for name in ("save_model_with_forecasts", "write_forecasts"):
        original = getattr(ForecastRepository, name)

        def write(
            self: ForecastRepository, model: Any, *rest: Any, _name: str = name, _do: Any = original
        ) -> Any:
            attempt = (_name, getattr(model, "model_key", model))
            if attempt not in failed:
                failed.add(attempt)
                raise KeyboardInterrupt
            return _do(self, model, *rest)

        monkeypatch.setattr(ForecastRepository, name, write)
    return failed


@pytest.mark.parametrize("planted", [False, True])
def test_only_a_planted_look_ahead_shows_the_future(
    clean_engine: Engine,
    settings: RepresentationLearningSettings,
    prices: dict[int, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
    planted: bool,
) -> None:
    """After session 230, every return becomes three times as large and changes its sign.

    What was stored up to then must stay the same. The planted look-ahead is Stage 4's approval by
    the results of all years. The comparison must find it.
    """

    today = 230

    def run() -> tuple[Stored, Stored]:
        if planted:
            full = run_stage4(
                clean_engine,
                as_of=_bar_end(LAST),
                settings=settings,
                model_config=CONFIG,
                persist=False,
            ).report
            monkeypatch.setattr(module, "judge_earlier_models", lambda *_: full)
        _forget(clean_engine)
        _run(clean_engine, settings)
        return _stored(clean_engine, until=today), _stored(clean_engine)

    past, everything = run()
    assert len(past[0]) == 2 and len(past[1]) == (today - TRAINED[0]) * 2
    with clean_engine.begin() as connection:
        for item, closes in prices.items():
            anchor = float(closes[today])
            connection.execute(
                update(ohlcv_bars)
                .where(
                    ohlcv_bars.c.instrument_id == item, ohlcv_bars.c.bar_end_at > _bar_end(today)
                )
                .values(adjusted_close=anchor * func.power(anchor / ohlcv_bars.c.adjusted_close, 3))
            )
    materialize_features(clean_engine, as_of=_bar_end(LAST))
    changed_past, changed = run()
    assert changed != everything
    assert changed_past[1] == past[1]
    assert (changed_past[0] == past[0]) == (not planted)


def test_a_model_trained_on_later_sessions_is_refused(
    clean_engine: Engine,
    settings: RepresentationLearningSettings,
    prices: dict[int, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = module.load_dataset

    def look_ahead(engine: Engine, as_of: datetime, *rest: Any, **options: Any) -> Any:
        # Only the data for training is loaded without any option.
        return load(engine, as_of if options else as_of + timedelta(days=1), *rest, **options)

    monkeypatch.setattr(module, "load_dataset", look_ahead)
    with pytest.raises(ValueError, match="do not end there"):
        _run(clean_engine, settings, (150,))
    assert _stored(clean_engine) == ([], [])


def test_a_replaced_model_file_stops_the_run(
    clean_engine: Engine, settings: RepresentationLearningSettings, prices: dict[int, np.ndarray]
) -> None:
    _run(clean_engine, settings, (150,))
    file = _models(clean_engine, settings)[0].checkpoint_path
    assert file is not None
    path = settings.checkpoint_dir / file
    # A valid file, but not the one that made the stored forecasts.
    save_checkpoint(load_checkpoint(path).forecaster, path, dataset_hash="0" * 64)
    with pytest.raises(CheckpointError, match="not the expected one"):
        _run(clean_engine, settings, (160,))


def test_a_time_without_a_close_is_an_error(
    clean_engine: Engine, settings: RepresentationLearningSettings, prices: dict[int, np.ndarray]
) -> None:
    history = ForecastHistory(clean_engine, settings, CONFIG)
    with pytest.raises(ValueError, match="no stored session closes at"):
        history.forecast(_bar_end(150) + timedelta(hours=1))
