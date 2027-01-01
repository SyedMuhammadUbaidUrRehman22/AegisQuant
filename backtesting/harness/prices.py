"""The prices of a walk-forward run: from the stored raw files into a database of its own."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, create_engine, inspect, select, text

from backtesting.evaluation import protocol
from config.settings import DataPipelineSettings, Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.ingestion.offline import OfflineProvider
from data_pipeline.ingestion.repository import MarketDataRepository
from data_pipeline.ingestion.service import configured_service
from data_pipeline.schema import IngestionRequest, RunStatus
from data_pipeline.schema.tables import ingestion_runs
from data_pipeline.universe import STAGE_1_UNIVERSE
from feature_engineering.access import CanonicalFeatureInput
from feature_engineering.computation import compute_features
from feature_engineering.registry import FeatureRegistry
from monte_carlo.calibration import RETURN_FEATURE, ReturnPanel, build_return_panel
from monte_carlo.service import resolve_instruments
from portfolio_optimization.evaluation import protocol as stage_6

logger = logging.getLogger(__name__)

MIGRATIONS = Path(__file__).resolve().parents[2] / "infra" / "migrations"


def raw_files(settings: DataPipelineSettings) -> OfflineProvider:
    """The raw files that the protocol names; raises if one is missing."""

    return OfflineProvider(settings.raw_data_dir, settings.source_name, protocol.RAW_FILES)


def open_database(settings: Settings, files: OfflineProvider) -> Engine:
    """Connect to the database of the backtest, and create it and its tables if they are missing.

    It is on the same server as the database of the daily commands, which stays untouched. Raises,
    before anything is changed, if the database holds something that is not from ``files``.
    """

    name = settings.backtesting.database_name
    _create_if_missing(settings, name)
    database = settings.database.model_copy(update={"name": name})
    engine = create_engine(database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        with engine.begin() as connection:
            if not _is_empty_or_from(files, connection):
                raise ValueError(f"the database {name} is in use, but not for these raw files")
            migrations = Config()
            migrations.set_main_option("script_location", str(MIGRATIONS))
            migrations.attributes["connection"] = connection
            command.upgrade(migrations, "head")
    except BaseException:
        engine.dispose()
        raise
    return engine


def _is_empty_or_from(files: OfflineProvider, connection: Connection) -> bool:
    tables = inspect(connection).get_table_names()
    if ingestion_runs.name not in tables:
        return not tables
    runs = ingestion_runs.c
    stored = connection.execute(
        select(runs.snapshot_sha256, runs.adapter_version)
        .where(runs.status == RunStatus.SUCCEEDED.value)
        .distinct()
    )
    # The version also shows whether something was changed on the way into the database.
    return all(
        digest in files.digests and version == files.adapter_version for digest, version in stored
    )


def _create_if_missing(settings: Settings, name: str) -> None:
    # Every server has the database postgres. CREATE DATABASE cannot run in a transaction.
    server = settings.database.model_copy(update={"name": "postgres"})
    engine = create_engine(server.sqlalchemy_url(), isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as connection:
            known = connection.scalars(text("SELECT datname FROM pg_database")).all()
            if name not in known:
                quoted = engine.dialect.identifier_preparer.quote_identifier(name)
                connection.exec_driver_sql(f"CREATE DATABASE {quoted}")
    finally:
        engine.dispose()


class PriceLoader:
    """Stores the prices of ``files`` bit by bit, with the ingestion of Stage 1 and all its checks.

    An ETF is stored as a whole or not at all, so an interrupted load can be started again.
    """

    def __init__(
        self, engine: Engine, files: OfflineProvider, settings: DataPipelineSettings
    ) -> None:
        repository = MarketDataRepository(engine)
        self._service = configured_service(
            settings, repository=repository, provider=files, snapshots=files
        )
        self._calendar = SessionCalendar(stage_6.CALENDAR_CODE)
        self._next: dict[str, date] = {}
        for instrument in repository.seed_instruments(STAGE_1_UNIVERSE):
            latest = repository.latest_session(instrument.instrument_id)
            start = settings.historical_start if latest is None else latest + timedelta(days=1)
            self._next[instrument.canonical_symbol] = start

    def load(self, through: date) -> None:
        """Store the prices of every ETF up to the session ``through``, from where they end now.

        Raises if there are later ones already, because whoever asks may not know them yet.
        """

        end = through + timedelta(days=1)
        if max(self._next.values()) > end:
            raise ValueError(f"the database holds prices after {through}, which is not over yet")
        requests = [
            IngestionRequest(canonical_symbol=symbol, start_date=start, end_date=end)
            for symbol, start in self._next.items()
            if start < end
        ]
        done = self._service.ingest_batch(requests, as_of=self._calendar.bounds(through)[1])
        failed = [
            f"{item.canonical_symbol} ({item.error_message})"
            for item in done.results
            if item.status is not RunStatus.SUCCEEDED
        ]
        if failed:
            raise RuntimeError(f"prices were not loaded: {', '.join(failed)}")
        self._next = dict.fromkeys(self._next, end)


def load_prices(
    engine: Engine, files: OfflineProvider, settings: DataPipelineSettings, *, through: date
) -> None:
    """Store the prices of every ETF up to the session ``through`` at once."""

    logger.info("backtest.load through=%s", through)
    PriceLoader(engine, files, settings).load(through)


def check_returns(engine: Engine, symbols: Sequence[str]) -> ReturnPanel:
    """The daily returns behind the stored prices; raises unless they are those of Stages 6 to 8."""

    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    sessions = len(stage_6.protocol_sessions(calendar))
    as_of = calendar.bounds(stage_6.LAST_SESSION)[1]
    panel = read_returns(engine, symbols, calendar, as_of=as_of, sessions=sessions)
    if not panel.data_hash.startswith(protocol.DATA_HASH_PREFIX):
        raise ValueError(
            f"the returns have the data_hash {panel.data_hash[:12]}, but the protocol was fixed "
            f"for {protocol.DATA_HASH_PREFIX}"
        )
    return panel


def read_returns(
    engine: Engine,
    symbols: Sequence[str],
    calendar: SessionCalendar,
    *,
    as_of: datetime,
    sessions: int,
) -> ReturnPanel:
    """The daily returns of the last ``sessions`` up to the close ``as_of``, except for the first.

    They are computed by Stage 2's code, but not stored: that is a step of the run, and it ends with
    the last decision date.
    """

    observations = compute_features(
        CanonicalFeatureInput(engine).bars_as_of(as_of),
        as_of=as_of,
        registry=FeatureRegistry((FeatureRegistry().get(RETURN_FEATURE),)),
    )
    return build_return_panel(
        [asdict(item) for item in observations],
        tuple(resolve_instruments(engine, symbols).values()),
        as_of=as_of,
        # The first session has no return.
        lookback_sessions=sessions - 1,
        calendar=calendar,
    )
