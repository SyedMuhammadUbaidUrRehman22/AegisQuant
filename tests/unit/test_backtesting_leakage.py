"""The raw files with another future: only the rows after a date differ, and they are mirrored."""

from __future__ import annotations

import math
from datetime import date
from itertools import pairwise
from pathlib import Path

import pytest

pytest.importorskip("torch")

from backtesting.harness.leakage import ChangedFuture
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.ingestion.normalization import normalize_source_batch
from data_pipeline.ingestion.offline import OfflineProvider
from data_pipeline.ingestion.snapshots import SnapshotStore
from data_pipeline.schema import IngestionRequest, SourceBatch
from tests.factories import instrument, source_batch, source_row

DAYS = tuple(date(2024, 1, day) for day in (2, 3, 4, 5))
END = date(2024, 1, 6)
BATCH = source_batch(
    (
        source_row(DAYS[0], close="99", dividend="0.5"),
        source_row(DAYS[1], close="100", adjusted_close="50", volume="1000", split="2"),
        source_row(
            DAYS[2],
            open_price="80",
            high="125",
            low="50",
            close="100",
            adjusted_close="62.5",
            volume="3000",
            dividend="25",
            split="2",
        ),
        source_row(
            DAYS[3],
            open_price="100",
            high="200",
            low="100",
            close="160",
            adjusted_close="100",
            volume="500",
        ),
    ),
    start=DAYS[0],
    end=END,
)


@pytest.fixture()
def files(tmp_path: Path) -> tuple[OfflineProvider, ChangedFuture]:
    digests = {"SPY": SnapshotStore(tmp_path).write(BATCH).sha256}
    name = BATCH.source_name
    return OfflineProvider(tmp_path, name, digests), ChangedFuture(tmp_path, name, digests, DAYS[1])


def _fetch(files: OfflineProvider, start: date = DAYS[0], end: date = END) -> SourceBatch:
    request = IngestionRequest(canonical_symbol="SPY", start_date=start, end_date=end)
    return files.fetch(instrument(), request)


def test_only_what_comes_after_the_date_is_changed(
    files: tuple[OfflineProvider, ChangedFuture],
) -> None:
    original, changed = (_fetch(item) for item in files)
    assert changed.rows[:2] == original.rows[:2] == BATCH.rows[:2]
    assert original.rows == BATCH.rows
    assert changed.rows[2] == source_row(
        DAYS[2],
        open_price="125",
        high="200",
        low="80",
        close="100",
        adjusted_close="40",
        volume="333",
    )
    assert changed.rows[3] == source_row(
        DAYS[3],
        open_price="100",
        high="100",
        low="50",
        close="62.5",
        adjusted_close="25",
        volume="2000",
    )
    assert changed.model_copy(update={"rows": BATCH.rows}) == BATCH


def test_every_rise_becomes_an_equal_fall(files: tuple[OfflineProvider, ChangedFuture]) -> None:
    def returns(batch: SourceBatch) -> list[float]:
        prices = [float(str(row["Adj Close"])) for row in batch.rows]
        return [math.log(late / early) for early, late in pairwise(prices)]

    original, changed = (returns(_fetch(item)) for item in files)
    assert changed == pytest.approx([original[0], -original[1], -original[2]])


def test_a_later_part_continues_from_the_same_date(
    files: tuple[OfflineProvider, ChangedFuture],
) -> None:
    """An interrupted load goes on in the middle of the changed prices."""

    _, changed = files
    assert _fetch(changed, DAYS[3]).rows == _fetch(changed).rows[3:]


def test_the_changed_prices_pass_the_checks_of_stage_1(
    files: tuple[OfflineProvider, ChangedFuture],
) -> None:
    done = normalize_source_batch(_fetch(files[1]), instrument(), SessionCalendar("XNYS"))
    assert [bar.session_date for bar in done.bars] == list(DAYS)
    assert all(bar.low <= min(bar.open, bar.close) for bar in done.bars)
    assert all(bar.high >= max(bar.open, bar.close) for bar in done.bars)
    assert {action.effective_date for action in done.corporate_actions} == set(DAYS[:2])


def test_columns_that_a_file_does_not_have_are_not_added(tmp_path: Path) -> None:
    rows = tuple({k: v for k, v in row.items() if k != "Capital Gains"} for row in BATCH.rows)
    batch = source_batch(rows, start=DAYS[0], end=END)
    digests = {"SPY": SnapshotStore(tmp_path).write(batch).sha256}
    changed = _fetch(ChangedFuture(tmp_path, batch.source_name, digests, DAYS[1]))
    assert all(set(row) == set(batch.columns) for row in changed.rows)
