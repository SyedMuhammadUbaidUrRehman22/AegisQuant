"""Stage 4 forecast model and forecast persistence against PostgreSQL."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import CheckConstraint, Engine, Table, func, insert, inspect, select, text, update
from sqlalchemy.exc import IntegrityError

from data_pipeline.schema.tables import instruments, metadata
from representation_learning.artifacts import FeatureIdentity, ForecastModelRecord
from representation_learning.persistence import ForecastRepository
from representation_learning.tables import forecast_models, forecasts

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
TABLES = {"forecast_models", "forecasts"}
pytestmark = pytest.mark.database


def _instruments(engine: Engine, *symbols: str) -> list[int]:
    with engine.begin() as connection:
        return [
            int(
                connection.execute(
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
                ).scalar_one()
            )
            for symbol in symbols
        ]


def _record(trained_days: int = 10, **overrides: object) -> ForecastModelRecord:
    fields: dict[str, object] = {
        "model_name": "lstm",
        "model_version": 1,
        "target_name": "log_rms_volatility",
        "horizon_sessions": 5,
        "feature_identities": (FeatureIdentity("momentum_20d", 2, "e" * 64),),
        # 1e16 would come back as an integer, and so hash differently, from a JSONB column.
        "config": {"hidden_size": 32, "learning_rate": 1e-3, "big": 1e16, "layers": [1, 2]},
        "dataset_hash": f"{trained_days:064x}",
        "trained_from": START,
        "trained_through": START + timedelta(days=trained_days),
        "fold_metrics": {2: {"mse": 0.1 + 0.2, "mae": 1e-7}, 1: {"mse": 1.0}},
        "promoted": True,
        "promotion_reason": "beats persistence and linear on held-out MSE",
        "checkpoint_hash": "c" * 64,
        "checkpoint_path": "lstm/weights.pt",
    }
    fields.update(overrides)
    return ForecastModelRecord(**fields)  # type: ignore[arg-type]


def _block(
    ids: list[int], days: range, value: float
) -> tuple[list[int], list[datetime], np.ndarray]:
    pairs = [(item, START + timedelta(days=day)) for day in days for item in ids]
    return [item for item, _ in pairs], [stamp for _, stamp in pairs], np.full(len(pairs), value)


def _count(engine: Engine, table: Table) -> int:
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(table)).scalar_one()


def test_model_and_forecasts_round_trip_and_replay_is_idempotent(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ")
    record = _record()
    block = _block(ids, range(11, 21), -1.7)
    assert repository.save_model_with_forecasts(record, *block, batch_size=3) == (True, 20)
    assert repository.save_model_with_forecasts(record, *block, batch_size=7) == (False, 0)
    assert repository.load_model(record.model_key) == record
    longer = _block(ids, range(11, 23), -1.7)
    assert repository.write_forecasts(record.model_key, *longer, batch_size=5) == 4
    assert _count(clean_engine, forecasts) == 24
    with pytest.raises(KeyError):
        repository.load_model("f" * 64)
    with pytest.raises(KeyError):
        repository.write_forecasts("f" * 64, *block)


def test_failed_save_leaves_neither_model_nor_forecasts(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY")
    # The unknown instrument sorts into a later batch, after the model and earlier rows are sent.
    block = _block([*ids, 999], range(11, 13), -1.0)
    with pytest.raises(IntegrityError):
        repository.save_model_with_forecasts(_record(), *block, batch_size=1)
    assert _count(clean_engine, forecast_models) == 0
    assert _count(clean_engine, forecasts) == 0


def test_changed_model_payload_or_forecast_is_rejected(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY")
    record = _record()
    ids_column, origins, values = _block(ids, range(11, 21), -1.0)
    repository.save_model_with_forecasts(record, ids_column, origins, values)
    for changed in (
        replace(record, promoted=False, promotion_reason="demoted"),
        replace(record, fold_metrics={1: {"mse": 9.0}}),
        replace(record, checkpoint_hash="d" * 64),
    ):
        with pytest.raises(ValueError, match="different"):
            repository.save_model_with_forecasts(changed, ids_column, origins, values)
    altered = np.append(values, -1.0)
    altered[4] = np.nextafter(altered[4], 0.0)
    with pytest.raises(ValueError, match="different value"):
        repository.write_forecasts(
            record.model_key,
            [*ids_column, ids[0]],
            [START + timedelta(days=5), *origins],
            np.roll(altered, 1),
            batch_size=2,
        )
    assert _count(clean_engine, forecasts) == 10
    assert repository.load_model(record.model_key) == record


def test_batch_size_is_bounded(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    block = _block(_instruments(clean_engine, "SPY"), range(11, 12), 0.0)
    for batch_size in (0, 10_001):
        with pytest.raises(ValueError, match="batch size"):
            repository.save_model_with_forecasts(_record(), *block, batch_size=batch_size)


def test_point_in_time_read_is_out_of_sample_and_uses_the_latest_model(
    clean_engine: Engine,
) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ")
    early, late = _record(10), _record(20)
    assert early.family == late.family
    repository.save_model_with_forecasts(early, *_block(ids, range(5, 31), 1.0))
    repository.save_model_with_forecasts(late, *_block(ids, range(5, 26), 2.0))

    rows = repository.read_point_in_time(early.family, START + timedelta(days=28))
    assert all(row["trained_through"] < row["bar_end_at"] for row in rows)
    served = {(row["instrument_id"], (row["bar_end_at"] - START).days): row for row in rows}
    assert len(served) == len(rows)
    # Days up to 10 are in sample for both; the late model takes over after its own cutoff, day 20,
    # until its forecasts end on day 25.
    assert set(served) == {(item, day) for item in ids for day in range(11, 29)}
    for (_, day), row in served.items():
        assert row["forecast"] == (2.0 if 20 < day <= 25 else 1.0)

    only = repository.read_point_in_time(
        early.family, START + timedelta(days=28), instrument_ids=ids[:1]
    )
    assert {row["instrument_id"] for row in only} == {ids[0]}
    # At the late cutoff itself only the early model is out of sample.
    before = repository.read_point_in_time(early.family, START + timedelta(days=20))
    assert {row["model_key"] for row in before} == {early.model_key}
    assert repository.read_point_in_time(early.family, START + timedelta(days=10)) == ()
    with pytest.raises(ValueError, match="timezone-aware"):
        repository.read_point_in_time(early.family, datetime(2024, 2, 1))


def test_family_models_are_listed_in_order_of_training(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    first = _record(10, promoted=False, promotion_reason="no results yet", fold_metrics={})
    second, other = _record(20), _record(15, config={"hidden_size": 64})
    for record in (second, other, first):
        repository.save_model_with_forecasts(record, (), (), np.empty(0))
    day = START + timedelta(days=20)
    assert repository.family_models(first.family, day) == (first, second)
    # A model counts from the close at which its training ended.
    assert repository.family_models(first.family, day - timedelta(seconds=1)) == (first,)
    assert repository.family_models(first.family, START) == ()
    with pytest.raises(ValueError, match="timezone-aware"):
        repository.family_models(first.family, datetime(2024, 2, 1))
    twin = _record(20, dataset_hash="9" * 64)
    repository.save_model_with_forecasts(twin, (), (), np.empty(0))
    with pytest.raises(ValueError, match="ambiguous"):
        repository.family_models(first.family, day)


def test_unpromoted_models_are_served_only_on_request(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY")
    promoted = _record(10)
    rejected = _record(20, promoted=False, promotion_reason="does not beat linear")
    repository.save_model_with_forecasts(promoted, *_block(ids, range(11, 31), 1.0))
    repository.save_model_with_forecasts(rejected, *_block(ids, range(21, 31), 2.0))
    as_of = START + timedelta(days=30)
    served = repository.read_point_in_time(promoted.family, as_of)
    assert {row["model_key"] for row in served} == {promoted.model_key}
    assert len(served) == 20
    research = repository.read_point_in_time(promoted.family, as_of, promoted_only=False)
    assert {row["model_key"] for row in research} == {promoted.model_key, rejected.model_key}


def test_ambiguous_cutoffs_are_rejected_only_among_considered_models(clean_engine: Engine) -> None:
    repository = ForecastRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY")
    record = _record(10)
    block = _block(ids, range(11, 13), 1.0)
    twin = _record(10, dataset_hash="9" * 64, promoted=False, promotion_reason="does not beat")
    repository.save_model_with_forecasts(record, *block)
    repository.save_model_with_forecasts(twin, *block)
    as_of = START + timedelta(days=12)
    assert len(repository.read_point_in_time(record.family, as_of)) == 2
    with pytest.raises(ValueError, match="ambiguous"):
        repository.read_point_in_time(record.family, as_of, promoted_only=False)


@pytest.mark.parametrize(
    "values",
    [
        {"trained_from": START + timedelta(days=400)},
        {"fold_metrics": []},
        {"promotion_reason": " "},
        {"checkpoint_path": None},
        {"checkpoint_path": "../weights.pt"},
        {"config_hash": "nope"},
        {"horizon_sessions": 0},
    ],
)
def test_database_rejects_invalid_models(clean_engine: Engine, values: dict[str, object]) -> None:
    ids = _instruments(clean_engine, "SPY")
    ForecastRepository(clean_engine).save_model_with_forecasts(
        _record(), *_block(ids, range(11, 12), 0.0)
    )
    with pytest.raises(IntegrityError), clean_engine.begin() as connection:
        connection.execute(update(forecast_models).values(values))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_database_rejects_nonfinite_forecasts(clean_engine: Engine, value: float) -> None:
    ids = _instruments(clean_engine, "SPY")
    ForecastRepository(clean_engine).save_model_with_forecasts(
        _record(), *_block(ids, range(11, 12), 0.0)
    )
    with pytest.raises(IntegrityError), clean_engine.begin() as connection:
        connection.execute(update(forecasts).values(forecast=value))


def test_migration_downgrades_and_upgrades_and_matches_metadata(migrated_engine: Engine) -> None:
    configuration = Config("alembic.ini")
    try:
        command.downgrade(configuration, "20261126_05")
        remaining = set(inspect(migrated_engine).get_table_names())
        assert not TABLES & remaining
        assert {"regime_models", "regime_history"} <= remaining
    finally:
        command.upgrade(configuration, "head")
    assert set(inspect(migrated_engine).get_table_names()) >= TABLES
    with migrated_engine.connect() as connection:
        context = MigrationContext.configure(
            connection,
            opts={
                "include_name": lambda name, kind, _parents: kind != "table" or name in TABLES,
                "include_object": lambda item, _name, kind, _reflected, _other: (
                    kind != "table" or item.name in TABLES
                ),
            },
        )
        assert compare_metadata(context, metadata) == []
        # Autogenerate ignores CHECK constraints, so compare their names separately.
        stored = set(
            connection.scalars(
                text(
                    "SELECT conname FROM pg_constraint WHERE contype = 'c' "
                    "AND conrelid IN ('forecast_models'::regclass, 'forecasts'::regclass)"
                )
            )
        )
    declared = {
        str(item.name)
        for table in (forecast_models, forecasts)
        for item in table.constraints
        if isinstance(item, CheckConstraint)
    }
    assert stored == declared
