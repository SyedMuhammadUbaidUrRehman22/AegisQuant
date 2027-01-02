"""The leakage tests: two more runs, which must do the same as the main run.

- **Blind run.** It starts with an empty database and gets the prices of each session only when it
  reaches it, so it cannot see the future. Everything it does must be the same.
- **Changed future.** Like the main run, it has all prices from the start, but after one decision
  date they are different ones. Everything it does up to that date must be the same.

Each has a database and a folder for its models of its own, and can be interrupted like the main
run. A step that used a price from the future in the main run cannot do the same in these two.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from sqlalchemy import Engine

from backtesting.contracts import Step, StepRecord, first_difference, settings_hash
from backtesting.evaluation import protocol
from backtesting.harness.prices import PriceLoader, load_prices, open_database, raw_files
from backtesting.harness.records import RunRecords
from backtesting.harness.runner import Backtest
from config.settings import Settings
from data_pipeline.ingestion.normalization import session_date
from data_pipeline.ingestion.offline import OfflineProvider
from data_pipeline.schema import IngestionRequest, Instrument, SourceBatch
from portfolio_optimization.evaluation import protocol as stage_6

logger = logging.getLogger(__name__)

# One line of a raw file.
Row = Mapping[str, str | None]


class ChangedFuture(OfflineProvider):
    """The raw files with another future: after ``last``, every rise is an equal fall.

    A price that rose by some factor since ``last`` falls by that factor instead, and the other way
    round. So that nothing stays as it was, volumes are changed in the same way, and there are no
    dividends or splits any more.
    """

    def __init__(self, root: Path, source_name: str, files: Mapping[str, str], last: date) -> None:
        super().__init__(root, source_name, files)
        self.adapter_version = f"changed-after-{last}"
        self._last = last

    def fetch(self, instrument: Instrument, request: IngestionRequest) -> SourceBatch:
        batch = super().fetch(instrument, request)
        turning_point = {"start_date": self._last, "end_date": self._last + timedelta(days=1)}
        (base,) = super().fetch(instrument, request.model_copy(update=turning_point)).rows
        rows = tuple(
            row
            if session_date(row["timestamp"], instrument.timezone) <= self._last
            else _mirrored(row, base)
            for row in batch.rows
        )
        return batch.model_copy(update={"rows": rows})


def _mirrored(row: Row, base: Row) -> dict[str, str | None]:
    """``row`` with everything on the other side of ``base``: twice as much becomes half as much."""

    def mirror(name: str, of: str) -> Decimal:
        return Decimal(str(base[of])) ** 2 / Decimal(str(row[name]))

    changed = {
        "Open": mirror("Open", "Close"),
        # The highest price becomes the lowest.
        "High": mirror("Low", "Close"),
        "Low": mirror("High", "Close"),
        "Close": mirror("Close", "Close"),
        "Adj Close": mirror("Adj Close", "Adj Close"),
        "Volume": mirror("Volume", "Volume").to_integral_value(),
    } | dict.fromkeys(("Dividends", "Stock Splits", "Capital Gains"), Decimal(0))
    return {**row, **{name: f"{value:f}" for name, value in changed.items() if name in row}}


@dataclass(frozen=True)
class Comparison:
    """How many records were compared, and the date and step of the first that differs, if any."""

    records: int
    first_difference: tuple[datetime, Step] | None


def leakage_tests(
    engine: Engine, settings: Settings, *, dates: Sequence[datetime], end: datetime
) -> dict[str, Comparison]:
    """Compare the main run, which is on ``engine``, with the two others.

    Whatever of the three runs is missing is done first.
    """

    main = all_records(Backtest(engine, settings, dates=dates, end=end), engine, settings, end)
    blind = _blind_run(settings, dates, end)
    changed = _changed_future(settings, dates)
    return {
        "blind_run": Comparison(len(blind), first_difference(main, blind)),
        "changed_future": Comparison(len(changed), first_difference(main[: len(changed)], changed)),
    }


def _blind_run(
    settings: Settings, dates: Sequence[datetime], end: datetime
) -> tuple[StepRecord, ...]:
    files = raw_files(settings.data_pipeline)
    with _own_database(settings, "blind", files) as (engine, own):
        load = PriceLoader(engine, files, own.data_pipeline).load
        run = Backtest(engine, own, dates=dates, end=end, load=load)
        return all_records(run, engine, own, end)


def _changed_future(settings: Settings, dates: Sequence[datetime]) -> tuple[StepRecord, ...]:
    pipeline, last = settings.data_pipeline, protocol.CHANGED_AFTER
    files = ChangedFuture(pipeline.raw_data_dir, pipeline.source_name, protocol.RAW_FILES, last)
    known = sum(close.astimezone(UTC).date() <= last for close in dates)
    with _own_database(settings, "changed", files) as (engine, own):
        load_prices(engine, files, pipeline, through=stage_6.LAST_SESSION)
        return Backtest(engine, own, dates=dates[:known], end=dates[known]).run()


def all_records(
    run: Backtest, engine: Engine, settings: Settings, end: datetime
) -> tuple[StepRecord, ...]:
    """The records of ``run``, and one more for what was settled after its last decision date."""

    records = run.run()
    digest = RunRecords(engine, settings_hash(settings)).digest("account", records[-1].as_of, end)
    return (*records, StepRecord(end, "account", "done", digest))


@contextmanager
def _own_database(
    settings: Settings, name: str, files: OfflineProvider
) -> Iterator[tuple[Engine, Settings]]:
    """The database of another run, and ``settings`` with it and with a folder for its models."""

    backtest, learning = settings.backtesting, settings.representation_learning
    changes = {
        "backtesting": backtest.model_copy(
            update={"database_name": f"{backtest.database_name}_{name}"}
        ),
        "representation_learning": learning.model_copy(
            update={"checkpoint_dir": learning.checkpoint_dir / name}
        ),
    }
    own = settings.model_copy(update=changes)
    logger.info("backtest.compare database=%s", own.backtesting.database_name)
    engine = open_database(own, files)
    try:
        yield engine, own
    finally:
        engine.dispose()
