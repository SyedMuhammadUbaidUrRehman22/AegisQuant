"""Raw files served without a network: the same rows, only the asked range, and nothing written."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from data_pipeline.ingestion.errors import NonRetryableProviderError
from data_pipeline.ingestion.offline import OfflineProvider
from data_pipeline.ingestion.snapshots import SnapshotStore
from data_pipeline.schema import IngestionRequest
from tests.factories import instrument, source_batch, source_row

DAYS = tuple(date(2024, 1, day) for day in (2, 3, 4, 5))
BATCH = source_batch(
    tuple(source_row(day, close=f"{100 + number}.5") for number, day in enumerate(DAYS)),
    start=DAYS[0],
    end=date(2024, 1, 6),
)


def _request(start: date, end: date) -> IngestionRequest:
    return IngestionRequest(canonical_symbol="SPY", start_date=start, end_date=end)


def _contents(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_the_whole_range_is_the_batch_that_was_fetched(tmp_path: Path) -> None:
    digest = SnapshotStore(tmp_path).write(BATCH).sha256
    provider = OfflineProvider(tmp_path, BATCH.source_name, {"SPY": digest})
    assert provider.fetch(instrument(), _request(DAYS[0], date(2024, 1, 6))) == BATCH


def test_a_part_has_only_its_own_rows_and_belongs_to_the_same_file(tmp_path: Path) -> None:
    reference = SnapshotStore(tmp_path).write(BATCH)
    before = _contents(tmp_path)
    provider = OfflineProvider(tmp_path, BATCH.source_name, {"SPY": reference.sha256})

    part = provider.fetch(instrument(), _request(DAYS[1], DAYS[3]))

    assert (part.requested_start, part.requested_end) == (DAYS[1], DAYS[3])
    assert part.rows == BATCH.rows[1:3]
    assert part.fetched_at == BATCH.fetched_at
    assert provider.write(part) == reference
    assert _contents(tmp_path) == before


def test_a_file_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A blind run asks for one session at a time, thousands of times."""

    digest = SnapshotStore(tmp_path).write(BATCH).sha256
    provider = OfflineProvider(tmp_path, BATCH.source_name, {"SPY": digest})
    read, reads = provider.read_batch, []
    monkeypatch.setattr(provider, "read_batch", lambda item: reads.append(item) or read(item))
    parts = [provider.fetch(instrument(), _request(day, DAYS[3])).rows for day in DAYS[:3]]
    assert parts == [BATCH.rows[:3], BATCH.rows[1:3], BATCH.rows[2:3]]
    assert len(reads) == 1


@pytest.mark.parametrize(
    ("start", "end"), [(date(2024, 1, 1), DAYS[3]), (DAYS[0], date(2024, 1, 7))]
)
def test_days_that_were_never_fetched_are_refused(tmp_path: Path, start: date, end: date) -> None:
    digest = SnapshotStore(tmp_path).write(BATCH).sha256
    provider = OfflineProvider(tmp_path, BATCH.source_name, {"SPY": digest})
    with pytest.raises(NonRetryableProviderError, match="SPY covers 2024-01-02 to 2024-01-06 only"):
        provider.fetch(instrument(), _request(start, end))


def test_all_missing_files_are_named_at_the_start(tmp_path: Path) -> None:
    digest = SnapshotStore(tmp_path).write(BATCH).sha256
    with pytest.raises(FileNotFoundError, match=r"2 of 3 raw files are missing .*: QQQ, IWM"):
        OfflineProvider(
            tmp_path, BATCH.source_name, {"QQQ": "a" * 64, "SPY": digest, "IWM": "b" * 64}
        )
