"""Stored features -> evaluated LSTM -> stored checkpoints and forecasts, on PostgreSQL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import Engine

pytest.importorskip("torch")

from config.settings import RepresentationLearningSettings
from feature_engineering.service import materialize_features
from representation_learning.persistence import ForecastRepository
from representation_learning.service import load_dataset, run_stage4
from representation_learning.training.checkpoint import load_checkpoint
from representation_learning.training.config import LSTMConfig
from tests.integration.test_stage4_dataset import _bar_end, _seed

SESSIONS = 240
CONFIG = LSTMConfig(hidden_size=4, max_epochs=2)


def _settings(checkpoint_dir: Path) -> RepresentationLearningSettings:
    # model_construct skips the production minimum fold sizes to keep the test small.
    return RepresentationLearningSettings.model_construct(
        instruments=("SPY", "QQQ"),
        features=("adjusted_log_return_1d", "rolling_annualized_volatility_20d", "momentum_20d"),
        sequence_length=20,
        initial_training_sessions=60,
        validation_sessions=40,
        test_sessions=30,
        seed=0,
        checkpoint_dir=checkpoint_dir,
    )


@pytest.mark.database
def test_run_is_stored_replayable_and_extends_with_new_data(
    clean_engine: Engine, tmp_path: Path
) -> None:
    for symbol, seed in (("SPY", 1), ("QQQ", 2)):
        _seed(clean_engine, symbol, seed, SESSIONS)
    as_of = _bar_end(SESSIONS - 1)
    materialize_features(clean_engine, as_of=as_of)
    settings = _settings(tmp_path)
    run = run_stage4(clean_engine, as_of=as_of, settings=settings, model_config=CONFIG)

    folds = len(run.report.folds)
    versus = {item.baseline for item in run.report.comparisons if item.forecaster == "lstm"}
    assert versus == {"persistence", "ridge", "log_linear"}
    assert [item.forecaster for item in run.report.promotions] == ["lstm"]
    assert folds >= 2 and run.models_created == folds
    assert run.forecasts_written == folds * 30 * 2
    assert run.family is not None
    repository = ForecastRepository(clean_engine)
    served = repository.read_point_in_time(run.family, as_of, promoted_only=False)
    assert len(served) == run.forecasts_written
    assert all(row["trained_through"] < row["bar_end_at"] for row in served)
    if not run.promoted:
        assert repository.read_point_in_time(run.family, as_of) == ()

    # A stored checkpoint reproduces the stored forecasts exactly.
    record = repository.load_model(served[0]["model_key"])
    assert record.checkpoint_path is not None
    loaded = load_checkpoint(
        tmp_path / record.checkpoint_path, expected_hash=record.checkpoint_hash
    )
    dataset = load_dataset(clean_engine, as_of, settings)
    own = [row for row in served if row["model_key"] == record.model_key]
    keys = {(row["instrument_id"], row["bar_end_at"].replace(tzinfo=None)) for row in own}
    chosen = np.array(
        [
            index
            for index in range(len(dataset))
            if (
                int(dataset.instrument_ids[index]),
                dataset.origins[index].astype("datetime64[us]").item(),
            )
            in keys
        ]
    )
    np.testing.assert_array_equal(
        loaded.forecaster.predict(dataset.take(chosen)), [row["forecast"] for row in own]
    )

    replay = run_stage4(clean_engine, as_of=as_of, settings=settings, model_config=CONFIG)
    assert (replay.models_created, replay.forecasts_written) == (0, 0)

    # An evaluation at another cutoff is its own family, so it never contradicts stored decisions.
    earlier = _bar_end(SESSIONS - 6)
    other = run_stage4(clean_engine, as_of=earlier, settings=settings, model_config=CONFIG)
    assert other.models_created == len(other.report.folds)
    assert other.family != run.family
