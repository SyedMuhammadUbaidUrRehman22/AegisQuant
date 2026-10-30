"""Database-backed Stage 1 persistence, idempotency, and recovery tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import Engine, text

from data_pipeline.ingestion.provider import HistoricalProvider
from data_pipeline.ingestion.repository import MarketDataRepository
from data_pipeline.ingestion.service import IngestionService
from data_pipeline.ingestion.snapshots import SnapshotStore
from data_pipeline.schema import IngestionRequest, Instrument, RunStatus, SourceBatch
from data_pipeline.universe import STAGE_1_UNIVERSE
from tests.factories import source_batch, source_row


class StaticProvider(HistoricalProvider):
    adapter_version = "test-1"
    library_version = "test-1"

    def __init__(self, batches: dict[str, SourceBatch]) -> None:
        self.batches = batches

    def fetch(self, instrument: Instrument, request: IngestionRequest) -> SourceBatch:
        return self.batches[instrument.canonical_symbol].model_copy(
            update={
                "requested_start": request.start_date,
                "requested_end": request.end_date,
            }
        )


def _service(engine: Engine, provider: HistoricalProvider, snapshot_root: Path) -> IngestionService:
    return IngestionService(
        repository=MarketDataRepository(engine),
        provider=provider,
        snapshots=SnapshotStore(snapshot_root),
        max_attempts=1,
        backoff_base_seconds=0.01,
        backoff_cap_seconds=0.01,
        price_jump_fraction=0.25,
        repeated_ohlc_sessions=3,
        volume_spike_multiple=20,
        volume_window_sessions=60,
    )


def _three_rows() -> tuple[dict[str, str | None], ...]:
    return tuple(source_row(day) for day in (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)))


class RangeProvider(HistoricalProvider):
    """Serve stored fixture rows for the requested range, as a vendor's current series would."""

    adapter_version = "test-1"
    library_version = "test-1"

    def __init__(self, rows: dict[date, dict[str, str | None]]) -> None:
        self.rows = rows
        self.fail_from: date | None = None

    def fetch(self, instrument: Instrument, request: IngestionRequest) -> SourceBatch:
        if self.fail_from is not None and request.start_date <= self.fail_from:
            raise RuntimeError("injected replay failure")
        return source_batch(
            tuple(
                row
                for session, row in sorted(self.rows.items())
                if request.start_date <= session < request.end_date
            ),
            start=request.start_date,
            end=request.end_date,
        )


_SESSIONS = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
_NEXT_SESSION = date(2024, 1, 5)


def _incremental_after_dividend(
    clean_engine: Engine, tmp_path: Path
) -> tuple[MarketDataRepository, IngestionService, RangeProvider, IngestionRequest]:
    """Store three bars, then restate them as a vendor does when a dividend goes ex."""

    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    provider = RangeProvider({day: source_row(day, adjusted_close="100") for day in _SESSIONS})
    service = _service(clean_engine, provider, tmp_path)
    initial = service.ingest_one(
        IngestionRequest(canonical_symbol="SPY", start_date=_SESSIONS[0], end_date=_NEXT_SESSION),
        as_of=datetime(2024, 1, 6, tzinfo=UTC),
    )
    assert initial.status is RunStatus.SUCCEEDED
    provider.rows = {
        **{day: source_row(day, adjusted_close="99") for day in _SESSIONS},
        _NEXT_SESSION: source_row(_NEXT_SESSION, adjusted_close="99", dividend="1"),
    }
    return (
        repository,
        service,
        provider,
        IngestionRequest(
            canonical_symbol="SPY", start_date=_SESSIONS[-1], end_date=date(2024, 1, 6)
        ),
    )


def _adjusted_closes(repository: MarketDataRepository) -> list[str]:
    rows = repository.bars_for_symbol("SPY", _SESSIONS[0], date(2024, 1, 6))
    return [f"{row['adjusted_close']:.2f}" for row in rows]


@pytest.mark.database
def test_incremental_replays_history_when_overlap_shows_a_new_adjustment_basis(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository, service, _, request = _incremental_after_dividend(clean_engine, tmp_path)

    result = service.ingest_one(
        request, as_of=datetime(2024, 1, 7, tzinfo=UTC), rebase_on_revision=True
    )

    assert result.status is RunStatus.SUCCEEDED
    assert _adjusted_closes(repository) == ["99.00"] * 4
    assert result.persistence is not None
    assert (result.persistence.inserted, result.persistence.updated) == (1, 3)
    with clean_engine.connect() as connection:
        runs = tuple(
            connection.execute(
                text(
                    "SELECT status, error_type, requested_start FROM ingestion_runs "
                    "ORDER BY started_at"
                )
            )
        )
    assert [tuple(run) for run in runs] == [
        ("succeeded", None, _SESSIONS[0]),
        ("abandoned", "AdjustmentBasisRevised", _SESSIONS[-1]),
        ("succeeded", None, _SESSIONS[0]),
    ]


@pytest.mark.database
def test_failed_history_replay_keeps_one_basis_and_retries_next_time(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository, service, provider, request = _incremental_after_dividend(clean_engine, tmp_path)
    as_of = datetime(2024, 1, 7, tzinfo=UTC)

    provider.fail_from = _SESSIONS[0]
    failed = service.ingest_one(request, as_of=as_of, rebase_on_revision=True)
    assert failed.status is RunStatus.FAILED
    assert _adjusted_closes(repository) == ["100.00"] * 3

    provider.fail_from = None
    retried = service.ingest_one(request, as_of=as_of, rebase_on_revision=True)
    assert retried.status is RunStatus.SUCCEEDED
    assert _adjusted_closes(repository) == ["99.00"] * 4


@pytest.mark.database
def test_incremental_without_revision_only_appends(clean_engine: Engine, tmp_path: Path) -> None:
    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    provider = RangeProvider({day: source_row(day) for day in (*_SESSIONS, _NEXT_SESSION)})
    service = _service(clean_engine, provider, tmp_path)
    service.ingest_one(
        IngestionRequest(canonical_symbol="SPY", start_date=_SESSIONS[0], end_date=_NEXT_SESSION),
        as_of=datetime(2024, 1, 6, tzinfo=UTC),
    )

    result = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=_SESSIONS[-1], end_date=date(2024, 1, 6)
        ),
        as_of=datetime(2024, 1, 7, tzinfo=UTC),
        rebase_on_revision=True,
    )

    assert result.persistence is not None
    assert (result.persistence.inserted, result.persistence.unchanged) == (1, 1)
    with clean_engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM ingestion_runs")) == 2


@pytest.mark.database
def test_reseeding_a_corrected_venue_keeps_one_instrument_identity(clean_engine: Engine) -> None:
    repository = MarketDataRepository(clean_engine)
    (original,) = repository.seed_instruments(
        (STAGE_1_UNIVERSE[0].model_copy(update={"venue_mic": "XNAS"}),)
    )

    (corrected,) = repository.seed_instruments(STAGE_1_UNIVERSE[:1])

    assert corrected.instrument_id == original.instrument_id
    assert corrected.venue_mic == STAGE_1_UNIVERSE[0].venue_mic
    assert repository.integrity_summary()["instruments"] == 1


@pytest.mark.database
def test_same_and_overlapping_loads_are_idempotent_and_corrections_explicit(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    initial_rows = list(_three_rows())
    initial_rows[0] = source_row(date(2024, 1, 2), dividend="0.50")
    provider = StaticProvider({"SPY": source_batch(tuple(initial_rows))})
    service = _service(clean_engine, provider, tmp_path)
    request = IngestionRequest(
        canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 5)
    )

    first = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))
    original = repository.bars_for_symbol("SPY", date(2024, 1, 2), date(2024, 1, 5))
    second = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))
    replayed = repository.bars_for_symbol("SPY", date(2024, 1, 2), date(2024, 1, 5))

    overlap_rows = (
        _three_rows()[1],
        _three_rows()[2],
        source_row(date(2024, 1, 5)),
    )
    provider.batches["SPY"] = source_batch(
        overlap_rows, start=date(2024, 1, 3), end=date(2024, 1, 6)
    )
    overlap = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 3), end_date=date(2024, 1, 6)
        ),
        as_of=datetime(2024, 1, 7, tzinfo=UTC),
    )

    corrected_rows = list(_three_rows())
    corrected_rows[1] = source_row(
        date(2024, 1, 3), open_price="100", high="103", low="99", close="102"
    )
    provider.batches["SPY"] = source_batch(tuple(corrected_rows))
    correction = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))
    corrected = repository.bars_for_symbol("SPY", date(2024, 1, 2), date(2024, 1, 5))
    final_replay = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))

    assert first.persistence is not None and first.persistence.inserted == 3
    assert second.persistence is not None and second.persistence.unchanged == 3
    assert overlap.persistence is not None
    assert (overlap.persistence.inserted, overlap.persistence.unchanged) == (1, 2)
    assert [row["updated_at"] for row in original] == [row["updated_at"] for row in replayed]
    assert correction.persistence is not None and correction.persistence.updated == 1
    assert correction.persistence.actions_updated == 1
    assert "source_correction" in corrected[1]["quality_flags"]
    assert final_replay.persistence is not None and final_replay.persistence.unchanged == 3
    assert repository.integrity_summary()["duplicate_bar_keys"] == 0
    with clean_engine.connect() as connection:
        action_active = connection.scalar(text("SELECT active FROM corporate_actions"))
    assert action_active is False


@pytest.mark.database
def test_failed_quality_transaction_can_retry_without_partial_rows(
    clean_engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    provider = StaticProvider({"SPY": source_batch(_three_rows())})
    service = _service(clean_engine, provider, tmp_path)
    request = IngestionRequest(
        canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 5)
    )

    def fail_after_bars(*args: object, **kwargs: object) -> tuple[int, int, int]:
        raise RuntimeError("injected transaction failure")

    with monkeypatch.context() as context:
        context.setattr(MarketDataRepository, "_persist_actions", staticmethod(fail_after_bars))
        failed = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))
    assert failed.status is RunStatus.FAILED
    assert repository.integrity_summary()["bars"] == 0

    succeeded = service.ingest_one(request, as_of=datetime(2024, 1, 6, tzinfo=UTC))

    assert succeeded.status is RunStatus.SUCCEEDED
    assert repository.integrity_summary()["bars"] == 3
    with clean_engine.connect() as connection:
        statuses = tuple(
            connection.scalars(text("SELECT status FROM ingestion_runs ORDER BY started_at"))
        )
    assert statuses == ("failed", "succeeded")


@pytest.mark.database
def test_concurrent_same_instrument_ingestion_serializes_without_duplicates(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    provider = StaticProvider({"SPY": source_batch(_three_rows())})
    request = IngestionRequest(
        canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 5)
    )

    def run() -> object:
        return _service(clean_engine, provider, tmp_path).ingest_one(
            request, as_of=datetime(2024, 1, 6, tzinfo=UTC)
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(lambda _: run(), range(2)))

    assert all(result.status is RunStatus.SUCCEEDED for result in results)  # type: ignore[attr-defined]
    assert sorted(result.persistence.inserted for result in results) == [0, 3]  # type: ignore[attr-defined, union-attr]
    assert repository.integrity_summary()["bars"] == 3
    assert repository.integrity_summary()["duplicate_bar_keys"] == 0


@pytest.mark.database
def test_corporate_action_tombstones_respect_exclusive_range_boundaries(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository = MarketDataRepository(clean_engine)
    repository.seed_instruments(STAGE_1_UNIVERSE)
    provider = StaticProvider(
        {
            "SPY": source_batch(
                tuple(
                    source_row(day, dividend="0.50" if day == date(2024, 1, 4) else "0")
                    for day in (
                        date(2024, 1, 2),
                        date(2024, 1, 3),
                        date(2024, 1, 4),
                        date(2024, 1, 5),
                    )
                ),
                end=date(2024, 1, 6),
            )
        }
    )
    service = _service(clean_engine, provider, tmp_path)

    initial = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 6)
        ),
        as_of=datetime(2024, 1, 7, tzinfo=UTC),
    )
    assert initial.status is RunStatus.SUCCEEDED

    provider.batches["SPY"] = source_batch(
        (source_row(date(2024, 1, 2)), source_row(date(2024, 1, 3))),
        end=date(2024, 1, 4),
    )
    boundary = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 4)
        ),
        as_of=datetime(2024, 1, 5, tzinfo=UTC),
    )
    provider.batches["SPY"] = source_batch(
        (source_row(date(2024, 1, 5)),),
        start=date(2024, 1, 5),
        end=date(2024, 1, 6),
    )
    adjacent = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 5), end_date=date(2024, 1, 6)
        ),
        as_of=datetime(2024, 1, 7, tzinfo=UTC),
    )
    with clean_engine.connect() as connection:
        active_after_boundaries = connection.scalar(
            text("SELECT active FROM corporate_actions WHERE effective_date = '2024-01-04'")
        )

    provider.batches["SPY"] = source_batch(
        (source_row(date(2024, 1, 3)), source_row(date(2024, 1, 4))),
        start=date(2024, 1, 3),
        end=date(2024, 1, 5),
    )
    missing_in_overlap = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 3), end_date=date(2024, 1, 5)
        ),
        as_of=datetime(2024, 1, 6, tzinfo=UTC),
    )
    with clean_engine.connect() as connection:
        active_after_missing = connection.scalar(
            text("SELECT active FROM corporate_actions WHERE effective_date = '2024-01-04'")
        )

    provider.batches["SPY"] = source_batch(
        (
            source_row(date(2024, 1, 3)),
            source_row(date(2024, 1, 4), dividend="0.75"),
        ),
        start=date(2024, 1, 3),
        end=date(2024, 1, 5),
    )
    corrected = service.ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 3), end_date=date(2024, 1, 5)
        ),
        as_of=datetime(2024, 1, 6, tzinfo=UTC),
    )
    with clean_engine.connect() as connection:
        action = (
            connection.execute(
                text(
                    "SELECT active, action_value FROM corporate_actions "
                    "WHERE effective_date = '2024-01-04'"
                )
            )
            .mappings()
            .one()
        )

    assert boundary.status is RunStatus.SUCCEEDED
    assert adjacent.status is RunStatus.SUCCEEDED
    assert active_after_boundaries is True
    assert missing_in_overlap.persistence is not None
    assert missing_in_overlap.persistence.actions_updated == 1
    assert active_after_missing is False
    assert corrected.persistence is not None and corrected.persistence.actions_updated == 1
    assert action["active"] is True
    assert str(action["action_value"]) == "0.7500000000"


@pytest.mark.database
def test_repository_recovery_latest_session_and_integrity_summary(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository = MarketDataRepository(clean_engine)
    (instrument,) = repository.seed_instruments(STAGE_1_UNIVERSE[:1])
    old_run_id = uuid4()
    recent_run_id = uuid4()
    for run_id in (old_run_id, recent_run_id):
        repository.create_run(
            run_id=run_id,
            batch_id=uuid4(),
            instrument=instrument,
            requested_start=date(2024, 1, 2),
            requested_end=date(2024, 1, 5),
            interval_code="1d",
            adapter_version="test",
            provider_library_version="test",
            calendar_library_version="test",
            python_version="test",
            code_version="test",
            git_dirty=False,
            request_parameters={},
        )
    with clean_engine.begin() as connection:
        connection.execute(
            text("UPDATE ingestion_runs SET started_at = :started WHERE run_id = :run_id"),
            {"started": datetime.now(UTC) - timedelta(hours=2), "run_id": old_run_id},
        )

    abandoned = repository.abandon_stale_runs(older_than_seconds=3600)
    with clean_engine.connect() as connection:
        statuses = {
            row["run_id"]: row["status"]
            for row in connection.execute(
                text("SELECT run_id, status FROM ingestion_runs")
            ).mappings()
        }

    provider = StaticProvider({"SPY": source_batch(_three_rows())})
    result = _service(clean_engine, provider, tmp_path).ingest_one(
        IngestionRequest(
            canonical_symbol="SPY", start_date=date(2024, 1, 2), end_date=date(2024, 1, 5)
        ),
        as_of=datetime(2024, 1, 6, tzinfo=UTC),
    )
    summary = repository.integrity_summary()

    assert abandoned == 1
    assert statuses[old_run_id] == "abandoned"
    assert statuses[recent_run_id] == "running"
    assert result.status is RunStatus.SUCCEEDED
    assert repository.latest_session(instrument.instrument_id) == date(2024, 1, 4)
    assert summary == {
        "instruments": 1,
        "source_symbols": 1,
        "bars": 3,
        "corporate_actions": 0,
        "ingestion_runs": 3,
        "duplicate_bar_keys": 0,
    }


@pytest.mark.database
def test_all_approved_venue_and_calendar_metadata_round_trips(clean_engine: Engine) -> None:
    repository = MarketDataRepository(clean_engine)
    seeded = repository.seed_instruments(STAGE_1_UNIVERSE)

    assert len(seeded) == 20
    assert {(item.canonical_symbol, item.venue_mic) for item in seeded} == {
        (seed.canonical_symbol, seed.venue_mic) for seed in STAGE_1_UNIVERSE
    }
    assert {item.calendar_code for item in seeded} == {"XNYS"}
