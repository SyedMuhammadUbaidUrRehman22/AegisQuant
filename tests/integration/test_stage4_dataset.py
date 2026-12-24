"""Stage 1 bars -> stored Stage 2 features -> Stage 4 windowed dataset, on PostgreSQL."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, insert

from data_pipeline.schema.tables import ingestion_runs, instruments, ohlcv_bars
from feature_engineering.persistence import FeatureRepository
from feature_engineering.service import materialize_features
from representation_learning.data import (
    DEFAULT_SEQUENCE_FEATURES,
    build_windowed_dataset,
    dataset_sha256,
)

START = datetime(2024, 1, 1, 14, 30, tzinfo=UTC)
SESSIONS = 110
WARMUP = 60  # The 60-session correlation needs 61 prices.


def _bar_end(session: int) -> datetime:
    return START + timedelta(days=session, hours=6, minutes=30)


def _seed(
    engine: Engine, symbol: str, seed: int, sessions: int = SESSIONS
) -> tuple[int, np.ndarray]:
    noise = 0.01 * np.random.default_rng(seed).standard_normal(sessions)
    prices = [Decimal(f"{price:.8f}") for price in 100.0 * np.exp(np.cumsum(noise))]
    run_id = uuid4()
    with engine.begin() as connection:
        instrument_id = connection.scalar(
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
        assert instrument_id is not None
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
        connection.execute(
            insert(ohlcv_bars),
            [
                {
                    "instrument_id": instrument_id,
                    "interval_code": "1d",
                    "bar_start_at": START + timedelta(days=session),
                    "bar_end_at": _bar_end(session),
                    "session_date": (START + timedelta(days=session)).date(),
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "adjusted_close": price,
                    "volume": 1_000_000,
                    "source_name": "fixture",
                    "ingestion_run_id": run_id,
                    "contract_version": 1,
                }
                for session, price in enumerate(prices)
            ],
        )
    return instrument_id, np.array([float(price) for price in prices])


@pytest.mark.database
def test_stored_features_become_a_point_in_time_dataset(clean_engine: Engine) -> None:
    prices = dict(_seed(clean_engine, symbol, seed) for symbol, seed in (("SPY", 1), ("QQQ", 2)))
    spy = min(prices)
    as_of = _bar_end(SESSIONS - 1)
    materialize_features(clean_engine, as_of=as_of)
    repository = FeatureRepository(clean_engine)
    dataset = build_windowed_dataset(repository.read_as_of(as_of), as_of)

    first = WARMUP + 19
    count = SESSIONS - 5 - first
    assert dataset.windows.shape == (2 * count, 20, 5)
    assert dataset.feature_names == DEFAULT_SEQUENCE_FEATURES
    assert dataset.origins[0] == np.datetime64(_bar_end(first).replace(tzinfo=None))
    assert dataset.label_ends[-1] == np.datetime64(as_of.replace(tzinfo=None))

    correlation = DEFAULT_SEQUENCE_FEATURES.index("rolling_correlation_spy_60d")
    own = dataset.windows[dataset.instrument_ids == spy][:, :, correlation]
    np.testing.assert_allclose(own, 1.0, atol=1e-12)
    for instrument_id, series in prices.items():
        returns = np.diff(np.log(series))  # Entry i is the return of session i + 1.
        expected = [
            0.5 * np.log(252 * np.mean(returns[origin : origin + 5] ** 2))
            for origin in range(first, first + count)
        ]
        mine = dataset.instrument_ids == instrument_id
        np.testing.assert_allclose(dataset.targets[mine], expected, rtol=1e-9)

    # Replaying an earlier cutoff from the same table reproduces the earlier samples exactly.
    earlier = _bar_end(SESSIONS - 11)
    replay = build_windowed_dataset(repository.read_as_of(earlier), earlier)
    assert len(replay) == len(dataset) - 20
    assert dataset_sha256(replay) == dataset_sha256(dataset.take(np.arange(len(replay))))
