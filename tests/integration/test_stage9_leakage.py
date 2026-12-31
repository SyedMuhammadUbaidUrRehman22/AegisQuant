"""The leakage tests on PostgreSQL: no step sees the future, and one that does is found."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext, suppress
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine, make_url, select

pytest.importorskip("torch")

from backtesting import cli
from backtesting.contracts import STEPS, Step, StepRecord, first_difference, settings_hash
from backtesting.evaluation import protocol
from backtesting.harness import forecasts, prices, runner
from backtesting.harness.leakage import all_records
from backtesting.harness.records import RunRecords
from config import load_settings
from config.settings import Settings
from data_pipeline.ingestion.snapshots import SnapshotStore
from data_pipeline.schema.tables import ohlcv_bars
from data_pipeline.universe import STAGE_1_UNIVERSE
from execution_engine.service import read_status
from feature_engineering.access import CanonicalFeatureInput
from feature_engineering.computation import FeatureObservation, compute_features
from feature_engineering.persistence import FeatureRepository
from feature_engineering.service import materialize_features
from monte_carlo import calibration
from monte_carlo.calibration import RETURN_FEATURE, CalibratedMarket, ReturnPanel
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.service import Strategy
from regime_detection import service as regimes
from regime_detection.service import (
    FittedRegimeModel,
    WalkForwardConfig,
    build_emission_matrix,
    materialize_regimes,
)
from representation_learning.data import build_windowed_dataset
from representation_learning.evaluation import evaluate_forecasters, rolling_origin_folds
from representation_learning.evaluation.harness import EvaluationReport
from representation_learning.training.trainer import LSTMForecaster
from tests.factories import source_batch, source_row
from tests.integration.conftest import empty_tables
from tests.integration.test_stage5_scenarios import _instruments
from tests.integration.test_stage9_prices import _on_server
from tests.integration.test_stage9_runner import (
    CLOSES,
    DATES,
    DECISIONS,
    END,
    LSTM,
    REGIMES,
    SYMBOLS,
    _backtest,
    _Killed,
    _killed_once_before_every_commit,
    _Market,
    _returns,
    _settings,
)

pytestmark = pytest.mark.database
VOLATILITY = "rolling_annualized_volatility_20d"
Records = tuple[StepRecord, ...]


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return _settings(tmp_path)


def _run(engine: Engine, settings: Settings, *, blind: bool, count: int = len(DATES)) -> Records:
    """A run over the first dates, in empty tables."""

    empty_tables(engine)
    market = _Market(engine, _instruments(engine, *SYMBOLS))
    if not blind:
        market.load(CLOSES[-1].date())
    end = (*DATES, END)[count]
    load = market.load if blind else None
    return _backtest(market, settings, dates=DATES[:count], end=end, load=load).run()


@pytest.fixture(scope="module")
def main_run(migrated_engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> Records:
    """All prices are stored from the start, as in the run on real prices."""

    return _run(migrated_engine, _settings(tmp_path_factory.mktemp("models")), blind=False)


def test_a_blind_run_does_the_same(
    main_run: Records, clean_engine: Engine, settings: Settings
) -> None:
    """Also through the crash, the halt and the recovery."""

    assert first_difference(main_run, _run(clean_engine, settings, blind=True)) is None


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_blind_run_settles_a_session_before_it_gets_the_next_prices(
    main_run: Records, clean_engine: Engine, settings: Settings, interrupted: bool
) -> None:
    """Also if it is stopped before each write, and goes on where it was."""

    market = _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))
    seen: list[tuple[date, datetime | None]] = []

    def load(through: date) -> None:
        account = read_status(clean_engine).account
        now = through, None if account is None else account.session
        if now not in seen:  # A stopped run may ask for the same session again.
            seen.append(now)
        market.load(through)

    records = None
    with _killed_once_before_every_commit(clean_engine) if interrupted else nullcontext():
        while records is None:
            run = _backtest(market, settings, dates=DATES[:2], end=CLOSES[171], load=load)
            with suppress(_Killed):
                records = run.run()

    assert first_difference(main_run[: len(records)], records) is None
    assert seen[0] == (CLOSES[164].date(), None)
    assert seen[1:] == [(CLOSES[item].date(), CLOSES[item - 1]) for item in range(165, 172)]


@pytest.mark.parametrize("count", [1, 2, 5], ids=["start", "crash", "recovery"])
def test_another_future_changes_nothing_before_it(
    main_run: Records, clean_engine: Engine, settings: Settings, count: int
) -> None:
    changed_after = DECISIONS[count - 1]
    market = _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))
    market.changed_after = changed_after
    market.load(CLOSES[-1].date())
    run = _backtest(market, settings, dates=DATES[:count], end=DATES[count], load=None)
    records = run.run()
    assert first_difference(main_run[: len(records)], records) is None
    # The next date is after the change, and nothing there is as it was.
    later = _backtest(market, settings, dates=DATES[: count + 1], end=CLOSES[187], load=None).run()
    assert first_difference(main_run[: len(later)], later) == (DATES[count], "prices")


def test_features_and_regimes_do_not_look_ahead_between_two_dates(
    main_run: Records, clean_engine: Engine, settings: Settings
) -> None:
    """A run calculates those of all sessions since the date before at once, also a blind one.

    So a look ahead within these sessions would be the same in both. Here nobody can: each session
    is done before the prices of the next one are there.
    """

    market = _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))
    before = None
    for close in CLOSES[DECISIONS[0] : DECISIONS[-1] + 1]:
        market.load(close.date())
        materialize_features(clean_engine, as_of=close, start=before)
        done = materialize_regimes(clean_engine, as_of=close, config=REGIMES, symbols=("SPY",))
        assert done.instruments[0].error is None
        before = close

    stored = RunRecords(clean_engine, settings_hash(settings))
    windows = dict(zip(DATES, (None, *DATES[:-1]), strict=True))
    for record in main_run:
        if record.step in ("features", "regimes"):
            digest = stored.digest(record.step, windows[record.as_of], record.as_of)
            assert digest == record.digest, f"{record.step} of {record.as_of}"


def test_the_sessions_after_the_last_date_are_compared_too(
    clean_engine: Engine, settings: Settings
) -> None:
    """They have no decision date and so no record, but the last portfolio is held in them."""

    done = []
    for changed_after in (None, DECISIONS[0]):
        empty_tables(clean_engine)
        market = _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))
        market.changed_after = changed_after
        market.load(CLOSES[-1].date())
        end = CLOSES[166]
        run = _backtest(market, settings, dates=DATES[:1], end=end, load=None)
        done.append(all_records(run, clean_engine, settings, end))
    assert first_difference(*done) == (end, "account")


# The planted leaks. Each is a step of the run that also uses prices from after its date, if they
# are stored. In a blind run, the same code finds none.


def _all_features(engine: Engine) -> tuple[FeatureObservation, ...]:
    """From all prices that are stored, whatever the date is."""

    bars = CanonicalFeatureInput(engine).bars_as_of(CLOSES[-1])
    return compute_features(bars, as_of=CLOSES[-1])


def _next(close: datetime) -> datetime:
    return CLOSES[CLOSES.index(close) + 1]


def _volatility_of_tomorrow(patch: pytest.MonkeyPatch, _: Engine | None = None) -> None:
    """A volatility includes the next session's return."""

    def materialize(engine: Engine, *, as_of: datetime, start: datetime | None) -> None:
        everything = _all_features(engine)
        volatility = {
            (item.instrument_id, item.bar_end_at): item
            for item in everything
            if item.feature_name == VOLATILITY
        }
        leaky = []
        for item in everything:
            if item.bar_end_at > as_of or (start is not None and item.bar_end_at <= start):
                continue
            if item.feature_name == VOLATILITY:
                known = volatility.get((item.instrument_id, _next(item.bar_end_at)), item)
                item = replace(item, value=known.value, missing_reason=known.missing_reason)
            leaky.append(item)
        FeatureRepository(engine).materialize(leaky)

    patch.setattr(runner, "materialize_features", materialize)


def _model_of_all_years(patch: pytest.MonkeyPatch, engine: Engine) -> None:
    """The regime model is trained on the whole history."""

    fit = regimes.fit_regime_model

    def leaky(_: Any, config: WalkForwardConfig) -> FittedRegimeModel:
        rows = [asdict(item) for item in _all_features(engine) if item.instrument_id == 1]
        return fit(build_emission_matrix(rows, 1, config.emission_features).values, config)

    patch.setattr(regimes, "fit_regime_model", leaky)


def _approval_by_all_years(patch: pytest.MonkeyPatch, engine: Engine) -> None:
    """Forecast models are approved by the results of all years, as in Stage 4."""

    def leaky(_: Any, __: Any, settings: Any) -> EvaluationReport | None:
        wanted = {SYMBOLS.index(symbol) + 1 for symbol in settings.instruments}
        dataset = build_windowed_dataset(
            [asdict(item) for item in _all_features(engine) if item.instrument_id in wanted],
            CLOSES[-1],
            feature_names=settings.features,
            sequence_length=settings.sequence_length,
        )
        sizes = {
            "initial_train_sessions": settings.initial_training_sessions,
            "validation_sessions": settings.validation_sessions,
            "test_sessions": settings.test_sessions,
        }
        if len(np.unique(dataset.origins)) < sum(sizes.values()):
            return None
        folds = rolling_origin_folds(dataset, **sizes)
        return evaluate_forecasters(dataset, folds, (lambda: LSTMForecaster(LSTM),))

    patch.setattr(forecasts, "judge_earlier_models", leaky)


def _risk_of_tomorrow(patch: pytest.MonkeyPatch, engine: Engine) -> None:
    """The risk estimate behind the portfolio includes the next session."""

    calibrate, read = Strategy.calibrate, calibration.read_return_panel

    def leaky_read(*arguments: Any, **options: Any) -> ReturnPanel:
        panel = read(*arguments, **options)
        tomorrow = [
            item.value
            for item in _all_features(engine)
            if item.feature_name == RETURN_FEATURE and item.bar_end_at == _next(panel.sessions[-1])
        ]
        if not tomorrow:
            return panel
        return replace(panel, values=np.vstack([panel.values[1:], np.array([tomorrow])]))

    def leaky(self: Strategy, engine: Engine, as_of: datetime) -> CalibratedMarket:
        with pytest.MonkeyPatch.context() as inner:
            inner.setattr(calibration, "read_return_panel", leaky_read)
            return calibrate(self, engine, as_of)

    patch.setattr(Strategy, "calibrate", leaky)


Leak = Callable[[pytest.MonkeyPatch, Engine], None]
LEAKS: Mapping[Step, Leak] = {
    "features": _volatility_of_tomorrow,
    "regimes": _model_of_all_years,
    "forecasts": _approval_by_all_years,
    "portfolio": _risk_of_tomorrow,
}


def test_every_leak_of_the_protocol_is_planted() -> None:
    assert tuple(LEAKS) == protocol.PLANTED_LEAKS


@pytest.mark.parametrize("step", LEAKS)
def test_a_blind_run_finds_a_planted_leak(
    clean_engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch, step: Step
) -> None:
    LEAKS[step](monkeypatch, clean_engine)
    main, blind = (_run(clean_engine, settings, blind=item, count=1) for item in (False, True))
    assert first_difference(main, blind) == (DATES[0], step)


def test_another_future_shows_the_date_of_a_leak(
    clean_engine: Engine, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The leak reaches one session ahead, so it only shows on the last date before the change."""

    _volatility_of_tomorrow(monkeypatch)
    main = _run(clean_engine, settings, blind=False, count=2)
    empty_tables(clean_engine)
    market = _Market(clean_engine, _instruments(clean_engine, *SYMBOLS))
    market.changed_after = DECISIONS[1]
    market.load(CLOSES[-1].date())
    changed = _backtest(market, settings, dates=DATES[:2], end=DATES[2], load=None).run()
    assert first_difference(main, changed) == (DATES[1], "features")


def _raw_files(root: Path) -> dict[str, str]:
    """The made-up market as raw files."""

    closes = np.round(50 * np.exp(np.cumsum(_returns((-0.02, 0.06)), axis=0)), 2)
    days = [close.date() for close in CLOSES]
    files = {}
    for symbol, column in zip(SYMBOLS, closes.T.tolist(), strict=True):
        rows = tuple(
            source_row(
                day,
                open_price=str(before),
                high=str(max(before, close)),
                low=str(min(before, close)),
                close=str(close),
                adjusted_close=str(close),
                volume=str(5_000_000 + number),
            )
            for number, (day, before, close) in enumerate(
                zip(days, [column[0], *column], column, strict=False)
            )
        )
        batch = source_batch(rows, symbol=symbol, start=days[0], end=days[-1] + timedelta(days=1))
        files[symbol] = SnapshotStore(root).write(batch).sha256
    return files


@pytest.fixture()
def command_settings(
    settings: Settings, database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Settings]:
    """Lets the command work through the first two dates of the made-up market."""

    url = make_url(database_url)
    server = {
        "AEGISQUANT_DATABASE_HOST": str(url.host),
        "AEGISQUANT_DATABASE_PORT": str(url.port or 5432),
        "AEGISQUANT_DATABASE_USER": str(url.username),
        "AEGISQUANT_DATABASE_PASSWORD": str(url.password),
    }
    name = f"stage_9_test_{uuid4().hex}"
    regime = {key: value for key, value in vars(REGIMES).items() if key != "emission_features"}
    changes = {
        "database": load_settings("dev", environ=server).database,
        "data_pipeline": settings.data_pipeline.model_copy(
            update={"raw_data_dir": tmp_path / "raw", "historical_start": CLOSES[0].date()}
        ),
        "regime_detection": settings.regime_detection.model_copy(update=regime),
        "backtesting": settings.backtesting.model_copy(update={"database_name": name}),
    }
    own = settings.model_copy(update=changes)
    monkeypatch.setattr(cli, "load_settings", lambda: own)
    monkeypatch.setattr(cli, "_QUIET", ())
    monkeypatch.setattr(runner, "protocol_dates", lambda: (DATES[:2], CLOSES[170]))
    universe = {seed.canonical_symbol: seed for seed in STAGE_1_UNIVERSE}
    monkeypatch.setattr(prices, "STAGE_1_UNIVERSE", [universe[symbol] for symbol in SYMBOLS])
    monkeypatch.setattr(stage_6, "FIRST_SESSION", CLOSES[0].date())
    monkeypatch.setattr(stage_6, "LAST_SESSION", CLOSES[-1].date())
    monkeypatch.setattr(protocol, "RAW_FILES", _raw_files(tmp_path / "raw"))
    monkeypatch.setattr(protocol, "DATA_HASH_PREFIX", "")
    monkeypatch.setattr(protocol, "CHANGED_AFTER", DATES[0].date())
    yield own
    for suffix in ("", "_blind", "_changed"):
        _on_server(database_url, f'DROP DATABASE IF EXISTS "{name}{suffix}" WITH (FORCE)')


def _stored_prices(settings: Settings, suffix: str) -> dict[date, list[Any]]:
    """The close and volume of every ETF by session, from one of the three databases."""

    name = settings.backtesting.database_name + suffix
    engine = create_engine(settings.database.model_copy(update={"name": name}).sqlalchemy_url())
    bars, stored = ohlcv_bars.c, dict[date, list[Any]]()
    with engine.connect() as connection:
        for row in connection.execute(
            select(bars.session_date, bars.close, bars.volume).order_by(bars.instrument_id)
        ):
            stored.setdefault(row.session_date, []).append((row.close, row.volume))
    engine.dispose()
    return stored


def test_the_command_compares_three_runs(
    command_settings: Settings, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["leaks"]) == 0
    printed = json.loads(capsys.readouterr().out)
    # The settlement after the last date counts as one more record. The other future begins after
    # the first date, so only that one can be compared.
    assert printed["leakage_tests"] == {
        "blind_run": {"records": 2 * len(STEPS) + 1, "first_difference": None},
        "changed_future": {"records": len(STEPS), "first_difference": None},
    }

    main, blind, changed = (
        _stored_prices(command_settings, suffix) for suffix in ("", "_blind", "_changed")
    )
    assert len(main) == len(changed) == len(CLOSES)
    known = [close.date() for close in CLOSES[:171]]
    assert blind == {day: main[day] for day in known}
    # Neither can use a model of the main run: each trained its own.
    models = {path.parent.parent.name for path in tmp_path.rglob("*.pt")}
    assert models == {tmp_path.name, "blind", "changed"}
    pairs = {day: zip(main[day], changed[day], strict=True) for day in main}
    same = [day for day in main if any(one == other for one, other in pairs[day])]
    assert same == known[:165]


def test_the_command_fails_if_there_is_a_leak(
    command_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _volatility_of_tomorrow(monkeypatch)
    assert cli.main(["leaks"]) == 1
    found = {"date": DATES[0].date().isoformat(), "step": "features"}
    tests = json.loads(capsys.readouterr().out)["leakage_tests"]
    assert [test["first_difference"] for test in tests.values()] == [found, found]
