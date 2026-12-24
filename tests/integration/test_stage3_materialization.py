"""Stage 1 bars -> Stage 2 features -> Stage 3 walk-forward regime history, on PostgreSQL."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, delete, func, insert, select, update

from data_pipeline.schema.tables import ingestion_runs, instruments, ohlcv_bars
from feature_engineering.service import materialize_features
from feature_engineering.tables import feature_values
from regime_detection import service
from regime_detection.artifacts import RegimeModelRecord, feature_identities_from_registry
from regime_detection.features import build_emission_matrix
from regime_detection.hmm import GaussianHMM
from regime_detection.persistence import ModelFamily, RegimeRepository
from regime_detection.service import (
    RegimeMaterialization,
    WalkForwardConfig,
    materialize_regimes,
    model_family,
)
from regime_detection.tables import regime_history, regime_models
from tests.factories import REGIME_FEATURES

START = datetime(2024, 1, 1, 14, 30, tzinfo=UTC)
SESSIONS = 230
WARMUP = 20  # The 20-day volatility needs 21 prices.
CONFIG = WalkForwardConfig(
    model_name="gaussian_hmm",
    model_version=1,
    emission_features=REGIME_FEATURES,
    min_states=2,
    max_states=3,
    n_restarts=2,
    seed=0,
    max_iter=60,
    tol=1e-4,
    min_state_sessions=2,
    refit_interval_sessions=30,
    min_training_sessions=80,
)


def _bar_end(session: int) -> datetime:
    return START + timedelta(days=session, hours=6, minutes=30)


def _seed(engine: Engine, symbol: str = "SPY") -> int:
    """Insert one instrument whose daily volatility alternates between calm and stressed."""

    rng = np.random.default_rng(5)
    stressed = (np.arange(SESSIONS) // 30) % 2 == 1
    returns = np.where(stressed, 0.025, 0.005) * rng.standard_normal(SESSIONS)
    prices = 100.0 * np.exp(np.cumsum(returns))
    with engine.begin() as connection:
        instrument_id = int(
            connection.scalar(
                insert(instruments)
                .values(
                    canonical_symbol=symbol,
                    name=symbol,
                    asset_class="etf",
                    venue_mic="ARCX",
                    currency="USD",
                    timezone="America/New_York",
                    calendar_code="XNYS",
                )
                .returning(instruments.c.instrument_id)
            )
        )
        run_id = uuid4()
        connection.execute(
            insert(ingestion_runs).values(
                run_id=run_id,
                batch_id=uuid4(),
                instrument_id=instrument_id,
                source_name="fixture",
                source_symbol=symbol,
                interval_code="1d",
                requested_start=date(2024, 1, 1),
                requested_end=date(2024, 12, 31),
                status="succeeded",
                started_at=START,
                completed_at=START,
                adapter_version="test",
                provider_library_version="test",
                calendar_library_version="test",
                contract_version=1,
                python_version="3.12",
                code_version="test",
                git_dirty=False,
                request_parameters={},
            )
        )
        rows: list[dict[str, Any]] = []
        for session, price in enumerate(prices):
            value = Decimal(f"{price:.8f}")
            rows.append(
                {
                    "instrument_id": instrument_id,
                    "interval_code": "1d",
                    "bar_start_at": START + timedelta(days=session),
                    "bar_end_at": _bar_end(session),
                    "session_date": (START + timedelta(days=session)).date(),
                    "open": value,
                    "high": value,
                    "low": value,
                    "close": value,
                    "adjusted_close": value,
                    "volume": 1_000_000,
                    "source_name": "fixture",
                    "ingestion_run_id": run_id,
                    "contract_version": 1,
                }
            )
        connection.execute(insert(ohlcv_bars), rows)
    materialize_features(engine, as_of=_bar_end(SESSIONS - 1))
    return instrument_id


def _run(
    engine: Engine, session: int, symbols: tuple[str, ...] = ("SPY",)
) -> RegimeMaterialization:
    return materialize_regimes(engine, as_of=_bar_end(session), config=CONFIG, symbols=symbols)


def _history(engine: Engine) -> list[tuple[Any, ...]]:
    with engine.connect() as connection:
        return [
            tuple(row)
            for row in connection.execute(
                select(regime_history).order_by(
                    regime_history.c.bar_end_at, regime_history.c.model_key, regime_history.c.state
                )
            )
        ]


def _models(engine: Engine) -> dict[str, datetime]:
    with engine.connect() as connection:
        return {
            row.model_key: row.trained_through
            for row in connection.execute(
                select(regime_models.c.model_key, regime_models.c.trained_through)
            )
        }


def _cutoffs(count: int) -> list[datetime]:
    return [_bar_end(WARMUP + 79 + 30 * k) for k in range(count)]


def _assert_point_in_time(
    engine: Engine, family: ModelFamily, as_of_session: int, cutoffs: list[datetime]
) -> None:
    rows = RegimeRepository(engine).read_point_in_time(family, _bar_end(as_of_session))
    by_bar: dict[datetime, list[Any]] = {}
    for row in rows:
        by_bar.setdefault(row["bar_end_at"], []).append(row)
    assert sorted(by_bar) == [
        _bar_end(session) for session in range(WARMUP + 80, as_of_session + 1)
    ]
    for bar, entries in by_bar.items():
        assert len({entry["model_key"] for entry in entries}) == 1
        trained_through = entries[0]["trained_through"]
        assert trained_through < bar
        assert trained_through == max(cutoff for cutoff in cutoffs if cutoff < bar)
        assert sum(entry["probability"] for entry in entries) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.database
def test_materialization_is_point_in_time_idempotent_and_append_only(clean_engine: Engine) -> None:
    instrument_id = _seed(clean_engine)
    family = model_family(CONFIG, instrument_id)

    first = _run(clean_engine, 170)  # inside the third block
    assert first.passed
    (spy,) = first.instruments
    assert [item.status for item in spy.refits] == ["fitted"] * 3
    assert {item.served_by for item in spy.refits} == set(_models(clean_engine))
    assert set(_models(clean_engine).values()) == set(_cutoffs(3))
    _assert_point_in_time(clean_engine, family, 170, _cutoffs(3))
    with clean_engine.connect() as connection:
        kinds = set(connection.scalars(select(regime_history.c.probability_kind).distinct()))
    assert kinds == {"filtered"}

    before = _history(clean_engine)
    replay = _run(clean_engine, 170)
    assert {item.status for item in replay.instruments[0].refits} == {"existing"}
    assert replay.instruments[0].rows_written == 0
    assert _history(clean_engine) == before

    later = _run(clean_engine, SESSIONS - 1)
    statuses = [item.status for item in later.instruments[0].refits]
    assert statuses == ["existing"] * 3 + ["fitted"] * 2
    after = _history(clean_engine)
    # Earlier rows, including their creation timestamps, are untouched; new ones only append.
    assert [row for row in after if row[2] <= _bar_end(170)] == before
    assert len(after) > len(before)
    assert set(_models(clean_engine).values()) == set(_cutoffs(5))
    _assert_point_in_time(clean_engine, family, SESSIONS - 1, _cutoffs(5))


@pytest.mark.database
def test_changing_features_after_a_cutoff_changes_no_earlier_probability(
    clean_engine: Engine,
) -> None:
    _seed(clean_engine)
    _run(clean_engine, SESSIONS - 1)
    original_rows, original_models = _history(clean_engine), _models(clean_engine)
    boundary = _cutoffs(3)[-1]
    with clean_engine.begin() as connection:
        connection.execute(
            update(feature_values)
            .where(feature_values.c.bar_end_at > boundary, feature_values.c.value.is_not(None))
            .values(value=feature_values.c.value * 3)
        )
        connection.execute(delete(regime_history))
        connection.execute(delete(regime_models))
    assert _run(clean_engine, SESSIONS - 1).passed
    replayed_rows, replayed_models = _history(clean_engine), _models(clean_engine)

    def values(rows: list[tuple[Any, ...]], early: bool) -> list[tuple[Any, ...]]:
        # Compare identity and value, not created_at.
        return [row[:5] for row in rows if (row[2] <= boundary) is early]

    assert values(replayed_rows, True) == values(original_rows, True)
    assert {key for key, cutoff in original_models.items() if cutoff <= boundary} == {
        key for key, cutoff in replayed_models.items() if cutoff <= boundary
    }
    assert values(replayed_rows, False) != values(original_rows, False)


@pytest.mark.database
def test_fallback_block_is_served_by_the_previous_model(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    instrument_id = _seed(clean_engine)
    real = service.fit_gaussian_hmm

    def fail_second_cutoff(data: np.ndarray, n_states: int, **kwargs: Any) -> GaussianHMM:
        model = real(data, n_states, **kwargs)
        if data.shape[0] == 110:
            return replace(model, transmat=np.full_like(model.transmat, np.inf))
        return model

    monkeypatch.setattr(service, "fit_gaussian_hmm", fail_second_cutoff)
    report = _run(clean_engine, SESSIONS - 1)
    refits = report.instruments[0].refits
    assert [item.status for item in refits] == ["fitted", "fallback", "fitted", "fitted", "fitted"]
    assert refits[1].served_by == refits[0].served_by
    cutoffs = [cutoff for index, cutoff in enumerate(_cutoffs(5)) if index != 1]
    assert set(_models(clean_engine).values()) == set(cutoffs)
    _assert_point_in_time(clean_engine, model_family(CONFIG, instrument_id), SESSIONS - 1, cutoffs)


@pytest.mark.database
def test_model_and_probabilities_commit_together(clean_engine: Engine) -> None:
    instrument_id = _seed(clean_engine)
    matrix = build_emission_matrix(_feature_rows(clean_engine), instrument_id, REGIME_FEATURES)
    fitted = service.fit_regime_model(matrix.values[:80], CONFIG)
    identities = feature_identities_from_registry(REGIME_FEATURES)
    record = RegimeModelRecord(
        model_name=CONFIG.model_name,
        model_version=CONFIG.model_version,
        instrument_id=instrument_id,
        feature_identities=identities,
        config=CONFIG.fit_config(identities),
        data_hash="d" * 64,
        trained_from=matrix.timestamps[0].to_pydatetime(),
        trained_through=matrix.timestamps[79].to_pydatetime(),
        model=fitted.model,
        standardization_mean=fitted.standardization_mean,
        standardization_std=fitted.standardization_std,
    )
    k = fitted.model.n_states
    # A timestamp before the training window is rejected after the model insert ran.
    with pytest.raises(ValueError, match="precede"):
        RegimeRepository(clean_engine).save_model_with_probabilities(
            record, "filtered", [_bar_end(0)], np.full((1, k), 1.0 / k)
        )
    with clean_engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(regime_models)) == 0
        assert connection.scalar(select(func.count()).select_from(regime_history)) == 0


def _feature_rows(engine: Engine) -> list[dict[str, Any]]:
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(select(feature_values)).mappings()]


@pytest.mark.database
def test_unknown_instruments_are_reported_without_blocking_others(clean_engine: Engine) -> None:
    _seed(clean_engine)
    report = _run(clean_engine, SESSIONS - 1, symbols=("ZZZ", "SPY"))
    unknown, spy = report.instruments
    assert not report.passed
    assert unknown.error == "unknown or inactive instrument" and unknown.refits == ()
    assert spy.error is None and spy.count("fitted") == 5
