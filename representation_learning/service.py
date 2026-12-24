"""Run the predeclared Stage 4 evaluation and store the LSTM's fold models and forecasts.

Requires the ``ml`` extra. One call is one evaluation: every fold model carries the same promotion
decision, which is made from all folds. The evaluated dataset's hash is part of the stored
configuration, so evaluating again on longer or revised data starts a new model family instead of
contradicting stored, immutable rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy import Engine, RowMapping, select

from config.settings import RepresentationLearningSettings
from data_pipeline.schema.tables import instruments
from feature_engineering.persistence import FeatureRepository
from representation_learning.artifacts import (
    ConfigValue,
    ForecastFamily,
    ForecastModelRecord,
    config_hash,
    dataset_hash,
    feature_identities_from_registry,
    training_window,
    utc_datetimes,
)
from representation_learning.contracts import (
    TARGET_HORIZON_SESSIONS,
    TARGET_NAME,
    Fold,
    WindowedDataset,
)
from representation_learning.data import build_windowed_dataset
from representation_learning.evaluation import evaluate_forecasters, rolling_origin_folds
from representation_learning.evaluation.harness import EvaluationReport
from representation_learning.models.baselines import LogLinearForecaster
from representation_learning.persistence import ForecastRepository
from representation_learning.training.checkpoint import save_checkpoint
from representation_learning.training.config import LSTMConfig
from representation_learning.training.trainer import LSTMForecaster

MODEL_VERSION = 1


@dataclass(frozen=True)
class Stage4Run:
    report: EvaluationReport
    promoted: bool
    family: ForecastFamily | None
    models_created: int
    forecasts_written: int


def load_dataset(
    engine: Engine, as_of: datetime, settings: RepresentationLearningSettings
) -> WindowedDataset:
    """Pool the configured instruments' features as knowable at ``as_of``."""

    with engine.connect() as connection:
        found = {
            row.canonical_symbol: int(row.instrument_id)
            for row in connection.execute(
                select(instruments.c.canonical_symbol, instruments.c.instrument_id).where(
                    instruments.c.canonical_symbol.in_(settings.instruments),
                    instruments.c.active.is_(True),
                )
            )
        }
    unknown = [symbol for symbol in settings.instruments if symbol not in found]
    if unknown:
        raise ValueError(f"unknown or inactive instruments: {unknown}")
    wanted = set(found.values())
    rows: list[RowMapping] = [
        row for row in FeatureRepository(engine).read_as_of(as_of) if row["instrument_id"] in wanted
    ]
    missing = wanted - {row["instrument_id"] for row in rows}
    if missing:
        raise ValueError(f"no stored features for instrument ids {sorted(missing)}")
    return build_windowed_dataset(
        cast(Sequence[Mapping[str, Any]], rows),
        as_of,
        feature_names=settings.features,
        sequence_length=settings.sequence_length,
    )


def run_stage4(
    engine: Engine,
    *,
    as_of: datetime,
    settings: RepresentationLearningSettings,
    model_config: LSTMConfig | None = None,
    persist: bool = True,
) -> Stage4Run:
    """Evaluate the LSTM against the baselines; optionally store its fold models and forecasts."""

    configuration = model_config or replace(LSTMConfig(), seed=settings.seed)
    dataset = load_dataset(engine, as_of, settings)
    folds = rolling_origin_folds(
        dataset,
        initial_train_sessions=settings.initial_training_sessions,
        validation_sessions=settings.validation_sessions,
        test_sessions=settings.test_sessions,
    )
    fitted: list[LSTMForecaster] = []

    def candidate() -> LSTMForecaster:
        fitted.append(LSTMForecaster(configuration))
        return fitted[-1]

    report = evaluate_forecasters(dataset, folds, (candidate,), references=(LogLinearForecaster,))
    promoted = report.promotions[0].promoted
    if not persist:
        return Stage4Run(report, promoted, None, 0, 0)

    fit_config: dict[str, ConfigValue] = {
        **{f"lstm_{name}": value for name, value in configuration.as_json().items()},
        "instruments": list(settings.instruments),
        "sequence_length": settings.sequence_length,
        "initial_training_sessions": settings.initial_training_sessions,
        "validation_sessions": settings.validation_sessions,
        "test_sessions": settings.test_sessions,
        "evaluation_dataset_sha256": report.dataset_sha256,
    }
    repository = ForecastRepository(engine)
    created = written = 0
    for fold, forecaster in zip(folds, fitted, strict=True):
        record = _store_checkpoint(
            dataset, fold, forecaster, fit_config, report, settings.checkpoint_dir, settings
        )
        test = dataset.take(fold.test)
        new, rows = repository.save_model_with_forecasts(
            record, test.instrument_ids, utc_datetimes(test.origins), forecaster.predict(test)
        )
        created += new
        written += rows
    return Stage4Run(report, promoted, record.family, created, written)


def _store_checkpoint(
    dataset: WindowedDataset,
    fold: Fold,
    forecaster: LSTMForecaster,
    fit_config: dict[str, ConfigValue],
    report: EvaluationReport,
    checkpoint_dir: Path,
    settings: RepresentationLearningSettings,
) -> ForecastModelRecord:
    train, validation = dataset.take(fold.train), dataset.take(fold.validation)
    data_hash = dataset_hash(train, validation)
    relative = f"{config_hash(fit_config)[:16]}/fold_{fold.number:02d}.pt"
    path = checkpoint_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = save_checkpoint(forecaster, path, dataset_hash=data_hash)
    started, through = training_window(train, validation)
    decision = report.promotions[0]
    return ForecastModelRecord(
        model_name=forecaster.name,
        model_version=MODEL_VERSION,
        target_name=TARGET_NAME,
        horizon_sessions=TARGET_HORIZON_SESSIONS,
        feature_identities=feature_identities_from_registry(settings.features),
        config=fit_config,
        dataset_hash=data_hash,
        trained_from=started,
        trained_through=through,
        fold_metrics=_fold_metrics(report, forecaster.name),
        promoted=decision.promoted,
        promotion_reason=(
            f"pooled test MSE: lstm {report.result('lstm').pooled.mse:.6f}, "
            f"persistence {report.result('persistence').pooled.mse:.6f}, "
            f"ridge {report.result('ridge').pooled.mse:.6f}"
        ),
        checkpoint_hash=checkpoint_hash,
        checkpoint_path=relative,
    )


def _fold_metrics(report: EvaluationReport, name: str) -> dict[int, dict[str, float]]:
    metrics: dict[int, dict[str, float]] = {}
    for position, fold in enumerate(report.folds):
        own = report.result(name).folds[position]
        metrics[fold.number] = {
            "mse": own.mse,
            "mae": own.mae,
            "persistence_mse": report.result("persistence").folds[position].mse,
            "ridge_mse": report.result("ridge").folds[position].mse,
        }
    return metrics
