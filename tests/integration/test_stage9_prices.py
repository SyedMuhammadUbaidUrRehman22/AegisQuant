"""Raw files -> a database of its own -> the returns that the protocol was fixed for."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import Engine, create_engine, func, inspect, make_url, select, text

from backtesting import cli
from backtesting.evaluation import protocol
from backtesting.harness.prices import PriceLoader, check_returns, load_prices, open_database
from config import load_settings
from config.settings import Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.ingestion.offline import OfflineProvider
from data_pipeline.ingestion.snapshots import SnapshotStore, snapshot_reference
from data_pipeline.schema.tables import (
    corporate_actions,
    ingestion_runs,
    instruments,
    ohlcv_bars,
)
from data_pipeline.universe import SOURCE_NAME, STAGE_1_UNIVERSE
from feature_engineering.persistence import FeatureRepository
from feature_engineering.service import materialize_features
from monte_carlo.calibration import read_return_panel
from monte_carlo.service import resolve_instruments
from portfolio_optimization.evaluation import protocol as stage_6
from tests.factories import source_batch, source_row

pytestmark = pytest.mark.database
SYMBOLS = tuple(seed.canonical_symbol for seed in STAGE_1_UNIVERSE)
SESSIONS = tuple(date(2024, 1, day) for day in (2, 3, 4, 5, 8, 9))
SETTINGS = load_settings("dev", environ={}).data_pipeline.model_copy(
    update={"historical_start": SESSIONS[0]}
)


@pytest.fixture(autouse=True)
def _known_code_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking Git once per ETF would take most of the time of these tests."""

    monkeypatch.setattr("data_pipeline.ingestion.service._code_state", lambda: ("test", False))


def _row(etf: int, session: int, shift: int = 0) -> dict[str, str | None]:
    close = 50 + 10 * etf + session * (1 if etf % 2 else -1) + shift
    return source_row(
        SESSIONS[session],
        open_price=f"{close - 0.5}",
        high=f"{close + 1}",
        low=f"{close - 1}",
        close=f"{close}",
        adjusted_close=f"{close * 0.75}",
        volume=f"{1000 * (etf + 1) + session}",
        dividend="0.25" if session == 3 and etf % 2 else "0",
        split="2" if session == 4 and etf == 0 else "0",
    )


def _write_raw_files(root: Path, shift: int = 0) -> dict[str, str]:
    """One made-up raw file per ETF. ``shift`` makes other prices."""

    store = SnapshotStore(root)
    return {
        symbol: store.write(
            source_batch(
                tuple(_row(etf, session, shift) for session in range(len(SESSIONS))),
                symbol=symbol,
                start=SESSIONS[0],
                end=date(2024, 1, 10),
            )
        ).sha256
        for etf, symbol in enumerate(SYMBOLS)
    }


def _provider(root: Path, files: Mapping[str, str]) -> OfflineProvider:
    return OfflineProvider(root, SOURCE_NAME, files)


def _contents(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _bars(etf: int) -> list[tuple[Any, ...]]:
    """What must be stored for one ETF, taken from its rows without the code under test."""

    fields = ("Open", "High", "Low", "Close", "Adj Close")
    rows = [_row(etf, session) for session in range(len(SESSIONS))]
    return [
        (SYMBOLS[etf], day, *(Decimal(str(row[name])) for name in fields), int(str(row["Volume"])))
        for day, row in zip(SESSIONS, rows, strict=True)
    ]


ACTIONS = {(SYMBOLS[etf], SESSIONS[3], "dividend", Decimal("0.25")) for etf in range(1, 20, 2)}
ACTIONS.add((SYMBOLS[0], SESSIONS[4], "stock_split", Decimal(2)))


def _stored_bars(engine: Engine) -> list[tuple[Any, ...]]:
    prices = ohlcv_bars.c
    statement = (
        select(
            instruments.c.canonical_symbol,
            prices.session_date,
            prices.open,
            prices.high,
            prices.low,
            prices.close,
            prices.adjusted_close,
            prices.volume,
        )
        .join(instruments, instruments.c.instrument_id == prices.instrument_id)
        .order_by(prices.instrument_id, prices.session_date)
    )
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(statement)]


def _stored_actions(engine: Engine) -> set[tuple[Any, ...]]:
    actions = corporate_actions.c
    statement = select(
        instruments.c.canonical_symbol,
        actions.effective_date,
        actions.action_type,
        actions.action_value,
    ).join(instruments, instruments.c.instrument_id == actions.instrument_id)
    with engine.connect() as connection:
        return {tuple(row) for row in connection.execute(statement.where(actions.active))}


def _runs(engine: Engine, status: str) -> list[tuple[str, str]]:
    runs = ingestion_runs.c
    with engine.connect() as connection:
        found = connection.execute(
            select(runs.source_symbol, runs.snapshot_sha256).where(runs.status == status)
        )
        return [(row.source_symbol, row.snapshot_sha256) for row in found]


@pytest.mark.parametrize(
    "parts",
    [SESSIONS[-1:], (SESSIONS[1], SESSIONS[-1]), SESSIONS],
    ids=["at once", "in two parts", "day by day"],
)
def test_prices_are_the_same_however_they_are_loaded(
    clean_engine: Engine, tmp_path: Path, parts: Sequence[date]
) -> None:
    files = _write_raw_files(tmp_path)
    before = _contents(tmp_path)
    loader = PriceLoader(clean_engine, _provider(tmp_path, files), SETTINGS)
    for through in parts:
        loader.load(through)
        # The next session is not there before it is asked for.
        with clean_engine.connect() as connection:
            assert connection.scalar(select(func.max(ohlcv_bars.c.session_date))) == through

    assert _stored_bars(clean_engine) == [bar for etf in range(20) for bar in _bars(etf)]
    assert _stored_actions(clean_engine) == ACTIONS
    # Every run names the file that its rows came from, and the raw folder is as it was.
    assert sorted(_runs(clean_engine, "succeeded")) == sorted([*files.items()] * len(parts))
    with clean_engine.connect() as connection:
        assert connection.scalar(select(func.sum(ingestion_runs.c.rows_unchanged))) == 0
    assert _contents(tmp_path) == before


def test_an_interrupted_load_goes_on_where_it_stopped(clean_engine: Engine, tmp_path: Path) -> None:
    files = _write_raw_files(tmp_path)
    provider = _provider(tmp_path, files)
    damaged = tmp_path / snapshot_reference(SOURCE_NAME, files["IWM"]).relative_path
    whole = damaged.read_bytes()
    damaged.write_bytes(whole[: len(whole) // 2])

    with pytest.raises(RuntimeError, match=r"prices were not loaded: IWM \("):
        load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[-1])
    others = [bar for etf in range(20) if SYMBOLS[etf] != "IWM" for bar in _bars(etf)]
    assert _stored_bars(clean_engine) == others

    damaged.write_bytes(whole)
    for _ in range(2):
        load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[-1])
    assert _stored_bars(clean_engine) == [bar for etf in range(20) for bar in _bars(etf)]
    # Nothing was loaded a second time.
    assert sorted(_runs(clean_engine, "succeeded")) == sorted(files.items())


def test_prices_that_are_not_known_yet_are_noticed(clean_engine: Engine, tmp_path: Path) -> None:
    """Whoever asks for the prices up to a day may not find later ones."""

    provider = _provider(tmp_path, _write_raw_files(tmp_path))
    load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[3])
    with pytest.raises(ValueError, match="the database holds prices after 2024-01-04"):
        load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[2])


def test_the_file_of_another_etf_is_refused(clean_engine: Engine, tmp_path: Path) -> None:
    files = _write_raw_files(tmp_path)
    files["SPY"] = files["QQQ"]
    with pytest.raises(RuntimeError, match=r"loaded: SPY \(Provider response identity does not"):
        load_prices(clean_engine, _provider(tmp_path, files), SETTINGS, through=SESSIONS[-1])


@pytest.fixture()
def short_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    """The protocol, but for the made-up sessions."""

    monkeypatch.setattr(stage_6, "FIRST_SESSION", SESSIONS[0])
    monkeypatch.setattr(stage_6, "LAST_SESSION", SESSIONS[-1])


@pytest.mark.usefixtures("short_protocol")
def test_only_the_returns_of_the_earlier_stages_are_accepted(
    clean_engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _provider(tmp_path, _write_raw_files(tmp_path))
    load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[-2])
    with pytest.raises(ValueError, match="1 sessions disagree with the XNYS calendar"):
        check_returns(clean_engine, SYMBOLS)
    load_prices(clean_engine, provider, SETTINGS, through=SESSIONS[-1])
    with pytest.raises(ValueError, match="but the protocol was fixed for 2fd4aa194cb7"):
        check_returns(clean_engine, SYMBOLS)

    # The earlier evaluations read what Stage 2 had stored, and hashed that.
    calendar = SessionCalendar("XNYS")
    close = calendar.bounds(SESSIONS[-1])[1]
    materialize_features(clean_engine, as_of=close)
    stored = read_return_panel(
        FeatureRepository(clean_engine),
        tuple(resolve_instruments(clean_engine, SYMBOLS).values()),
        as_of=close,
        lookback_sessions=len(SESSIONS) - 1,
        calendar=calendar,
    )
    monkeypatch.setattr(protocol, "DATA_HASH_PREFIX", stored.data_hash[:12])
    assert check_returns(clean_engine, SYMBOLS).data_hash == stored.data_hash


@pytest.fixture()
def own_settings(database_url: str, tmp_path: Path) -> Iterator[Settings]:
    """Settings for the test server, with the name of a database that does not exist yet."""

    url = make_url(database_url)
    settings = load_settings(
        "dev",
        environ={
            "AEGISQUANT_DATABASE_HOST": str(url.host),
            "AEGISQUANT_DATABASE_PORT": str(url.port or 5432),
            "AEGISQUANT_DATABASE_NAME": str(url.database),
            "AEGISQUANT_DATABASE_USER": str(url.username),
            "AEGISQUANT_DATABASE_PASSWORD": str(url.password),
            "AEGISQUANT_RAW_DATA_DIR": str(tmp_path),
        },
    )
    # Never the shipped name: the database is deleted afterwards.
    name = f"Stage 9 test {uuid4().hex}"
    own = {"backtesting": settings.backtesting.model_copy(update={"database_name": name})}
    yield settings.model_copy(update=own)
    _on_server(database_url, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def _on_server(url: str, statement: str) -> None:
    engine = create_engine(url, isolation_level="AUTOCOMMIT")
    with engine.connect() as connection:
        connection.exec_driver_sql(statement)
    engine.dispose()


@pytest.mark.usefixtures("short_protocol")
def test_the_command_makes_fills_and_checks_a_database_of_its_own(
    clean_engine: Engine,
    own_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pipeline = own_settings.data_pipeline.model_copy(update={"historical_start": SESSIONS[0]})
    settings = own_settings.model_copy(update={"data_pipeline": pipeline})
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(protocol, "RAW_FILES", _write_raw_files(tmp_path))
    monkeypatch.setattr(protocol, "DATA_HASH_PREFIX", "")

    # The second time, everything is there already.
    assert [cli.main(["load"]), cli.main(["load"])] == [0, 0]

    first, second = capsys.readouterr().out.splitlines()
    assert first == second
    printed = json.loads(first)
    assert len(printed.pop("data_hash")) == 64
    assert printed == {
        "database": settings.backtesting.database_name,
        "instruments": 20,
        "returns": 5,
        "first_return": "2024-01-03",
        "last_return": "2024-01-09",
    }
    engine = open_database(settings, _provider(tmp_path, protocol.RAW_FILES))
    assert _stored_bars(engine) == [bar for etf in range(20) for bar in _bars(etf)]
    with engine.connect() as own, clean_engine.connect() as daily:
        version = text("SELECT version_num FROM alembic_version")
        assert own.scalar(version) == daily.scalar(version)
    engine.dispose()
    # The database of the daily commands is on the same server and got nothing.
    assert _stored_bars(clean_engine) == []


def test_a_database_with_other_prices_is_left_alone(own_settings: Settings, tmp_path: Path) -> None:
    files, others = _write_raw_files(tmp_path), _write_raw_files(tmp_path, shift=3)
    engine = open_database(own_settings, _provider(tmp_path, others))
    # A database without prices is as good as a new one.
    open_database(own_settings, _provider(tmp_path, files)).dispose()
    load_prices(engine, _provider(tmp_path, others), SETTINGS, through=SESSIONS[1])
    # As if it came from an older version of the code. It must not be brought up to date.
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = '20260903_01'"))
    before = _stored_bars(engine)

    with pytest.raises(ValueError, match="is in use, but not for these raw files"):
        open_database(own_settings, _provider(tmp_path, files))

    assert _stored_bars(engine) == before
    with engine.connect() as connection:
        found = connection.scalar(text("SELECT version_num FROM alembic_version"))
    assert found == "20260903_01"
    engine.dispose()


def test_a_database_with_another_future_is_only_for_its_own_run(
    own_settings: Settings, tmp_path: Path
) -> None:
    """Its prices come from the same raw files, so the files alone do not tell them apart."""

    pytest.importorskip("torch")
    from backtesting.harness.leakage import ChangedFuture

    files = _write_raw_files(tmp_path)
    changed = ChangedFuture(tmp_path, SOURCE_NAME, files, SESSIONS[2])
    engine = open_database(own_settings, changed)
    load_prices(engine, changed, SETTINGS, through=SESSIONS[-1])
    engine.dispose()

    open_database(own_settings, changed).dispose()
    later = ChangedFuture(tmp_path, SOURCE_NAME, files, SESSIONS[3])
    for other in (_provider(tmp_path, files), later):
        with pytest.raises(ValueError, match="is in use, but not for these raw files"):
            open_database(own_settings, other)


def test_a_database_of_something_else_is_left_alone(
    database_url: str, own_settings: Settings, tmp_path: Path
) -> None:
    name = own_settings.backtesting.database_name
    _on_server(database_url, f'CREATE DATABASE "{name}"')
    url = make_url(database_url).set(database=name).render_as_string(hide_password=False)
    _on_server(url, "CREATE TABLE notes (words text)")

    with pytest.raises(ValueError, match="is in use, but not for these raw files"):
        open_database(own_settings, _provider(tmp_path, _write_raw_files(tmp_path)))

    engine = create_engine(url)
    assert inspect(engine).get_table_names() == ["notes"]
    engine.dispose()
