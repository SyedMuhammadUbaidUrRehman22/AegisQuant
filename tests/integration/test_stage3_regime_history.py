"""Stage 3 regime model and regime_history persistence against PostgreSQL."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import Engine, func, insert, select, text, update
from sqlalchemy.exc import IntegrityError

from data_pipeline.schema.tables import instruments
from regime_detection.artifacts import FeatureIdentity, RegimeModelRecord
from regime_detection.hmm import GaussianHMM, filtered_proba, fit_gaussian_hmm
from regime_detection.persistence import ModelFamily, RegimeRepository
from regime_detection.tables import regime_history, regime_models

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
CONFIG = {"n_states": 2, "seed": 0, "n_restarts": 1}


def _instrument(engine: Engine) -> int:
    with engine.begin() as connection:
        return int(
            connection.scalar(
                insert(instruments)
                .values(
                    canonical_symbol="SPY",
                    name="SPY",
                    asset_class="etf",
                    venue_mic="ARCX",
                    currency="USD",
                    timezone="America/New_York",
                    calendar_code="XNYS",
                )
                .returning(instruments.c.instrument_id)
            )
        )


def _data() -> np.ndarray:
    rng = np.random.default_rng(3)
    scale = np.repeat([1.0, 3.0, 1.0, 3.0], 40)
    return (scale * rng.standard_normal(scale.size))[:, None]


def _stamps(count: int) -> list[datetime]:
    return [START + timedelta(days=offset) for offset in range(count)]


def _record(instrument_id: int, train_end: int, data_hash: str = "d" * 64) -> RegimeModelRecord:
    model = fit_gaussian_hmm(_data()[:train_end], 2, n_restarts=1, seed=0, max_iter=30)
    return RegimeModelRecord(
        model_name="gaussian_hmm",
        model_version=1,
        instrument_id=instrument_id,
        feature_identities=(FeatureIdentity("rolling_annualized_volatility_20d", 2, "e" * 64),),
        config=CONFIG,
        data_hash=data_hash,
        trained_from=START,
        trained_through=START + timedelta(days=train_end - 1),
        model=model,
        standardization_mean=np.zeros(1),
        standardization_std=np.ones(1),
    )


def _family(record: RegimeModelRecord) -> ModelFamily:
    return ModelFamily(
        record.model_name, record.model_version, record.config_hash, record.instrument_id
    )


def _filtered(model: GaussianHMM) -> np.ndarray:
    return filtered_proba(model, _data())


@pytest.mark.database
def test_fresh_migration_creates_regime_tables(migrated_engine: Engine) -> None:
    with migrated_engine.connect() as connection:
        constraints = set(
            connection.scalars(
                text(
                    "SELECT constraint_name FROM information_schema.table_constraints "
                    "WHERE table_schema = 'public' "
                    "AND table_name IN ('regime_models', 'regime_history')"
                )
            )
        )
    assert {
        "pk_regime_models",
        "pk_regime_history",
        "fk_regime_history_model_key_regime_models",
        "fk_regime_models_instrument_id_instruments",
        "ck_regime_history_probability_unit_interval",
        "ck_regime_models_training_window",
    } <= constraints


@pytest.mark.database
def test_model_round_trip_is_idempotent_and_rejects_changed_payload(clean_engine: Engine) -> None:
    repository = RegimeRepository(clean_engine)
    record = _record(_instrument(clean_engine), 80)
    assert repository.save_model(record) is True
    assert repository.save_model(record) is False
    model, mean, std = repository.load_model(record.model_key)
    assert np.array_equal(model.transmat, record.model.transmat)
    assert np.array_equal(model.variances, record.model.variances)
    assert model.bic == record.model.bic
    assert np.array_equal(mean, [0.0]) and np.array_equal(std, [1.0])
    changed = replace(record, model=replace(record.model, log_likelihood=0.0))
    with pytest.raises(ValueError, match="different"):
        repository.save_model(changed)


@pytest.mark.database
def test_probabilities_are_immutable_and_conflicts_roll_back(clean_engine: Engine) -> None:
    repository = RegimeRepository(clean_engine)
    record = _record(_instrument(clean_engine), 80)
    repository.save_model(record)
    probabilities = _filtered(record.model)
    stamps = _stamps(len(probabilities))
    assert repository.write_probabilities(record.model_key, "filtered", stamps, probabilities) == (
        2 * len(stamps)
    )
    assert repository.write_probabilities(record.model_key, "filtered", stamps, probabilities) == 0
    altered = probabilities.copy()
    altered[-1] = altered[-1][::-1]
    extra = np.vstack([altered, [[0.5, 0.5]]])
    with pytest.raises(ValueError, match="different probability"):
        repository.write_probabilities(
            record.model_key, "filtered", [*stamps, START + timedelta(days=500)], extra
        )
    with clean_engine.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(regime_history)) == 2 * len(
            stamps
        )
    with pytest.raises(KeyError):
        repository.write_probabilities("f" * 64, "filtered", stamps, probabilities)


@pytest.mark.database
def test_point_in_time_read_uses_only_models_trained_before_each_bar(clean_engine: Engine) -> None:
    repository = RegimeRepository(clean_engine)
    instrument_id = _instrument(clean_engine)
    early, late = _record(instrument_id, 80), _record(instrument_id, 120)
    stamps = _stamps(len(_data()))
    for record in (early, late):
        repository.save_model(record)
        probabilities = _filtered(record.model)
        repository.write_probabilities(record.model_key, "filtered", stamps, probabilities)
        repository.write_probabilities(record.model_key, "smoothed", stamps, probabilities)

    rows = repository.read_point_in_time(_family(early), stamps[-1])
    by_bar: dict[datetime, set[str]] = {}
    for row in rows:
        by_bar.setdefault(row["bar_end_at"], set()).add(row["model_key"])
        assert row["bar_end_at"] > row["trained_through"]
    assert min(by_bar) == stamps[80]
    assert all(keys == {early.model_key} for bar, keys in by_bar.items() if bar <= stamps[119])
    assert all(keys == {late.model_key} for bar, keys in by_bar.items() if bar > stamps[119])
    assert len(rows) == 2 * (len(stamps) - 80)

    truncated = repository.read_point_in_time(_family(early), stamps[100])
    assert max(row["bar_end_at"] for row in truncated) == stamps[100]


@pytest.mark.database
def test_point_in_time_read_rejects_ambiguous_cutoffs(clean_engine: Engine) -> None:
    repository = RegimeRepository(clean_engine)
    instrument_id = _instrument(clean_engine)
    first = _record(instrument_id, 80)
    second = _record(instrument_id, 80, data_hash="9" * 64)
    repository.save_model(first)
    repository.save_model(second)
    with pytest.raises(ValueError, match="ambiguous"):
        repository.read_point_in_time(_family(first), START + timedelta(days=200))


@pytest.mark.database
@pytest.mark.parametrize(
    ("column", "value"),
    [("probability", 1.5), ("probability", float("nan")), ("probability_kind", "viterbi")],
)
def test_database_rejects_invalid_history_even_when_bypassing_python(
    clean_engine: Engine, column: str, value: object
) -> None:
    repository = RegimeRepository(clean_engine)
    record = _record(_instrument(clean_engine), 80)
    repository.save_model(record)
    probabilities = _filtered(record.model)
    repository.write_probabilities(
        record.model_key, "filtered", _stamps(len(probabilities)), probabilities
    )
    with pytest.raises(IntegrityError), clean_engine.begin() as connection:
        connection.execute(update(regime_history).values({column: value}))


@pytest.mark.database
def test_database_rejects_inverted_training_window(clean_engine: Engine) -> None:
    repository = RegimeRepository(clean_engine)
    record = _record(_instrument(clean_engine), 80)
    repository.save_model(record)
    with pytest.raises(IntegrityError), clean_engine.begin() as connection:
        connection.execute(
            update(regime_models).values(trained_from=record.trained_through + timedelta(days=1))
        )
