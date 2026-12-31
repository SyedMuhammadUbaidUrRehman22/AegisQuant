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
from typing import Any, cast

from sqlalchemy import Engine, RowMapping, select

from config.settings import RepresentationLearningSettings
from data_pipeline.schema.tables import instruments
from feature_engineering.persistence import FeatureRepository
from feature_engineering.registry import FeatureRegistry
from representation_learning.artifacts import (
    ConfigValue,
    ForecastFamily,
    ForecastModelRecord,
    config_hash,
    dataset_hash,
    feature_identities_from_registry,
    feature_set_hash,
    training_window,
    utc_datetimes,
)
from representation_learning.contracts import (
    TARGET_HORIZON_SESSIONS,
    TARGET_NAME,
    WindowedDataset,
)
from representation_learning.data import RETURN_FEATURE, build_windowed_dataset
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
    engine: Engine,
    as_of: datetime,
    settings: RepresentationLearningSettings,
    *,
    start: datetime | None = None,
    labelled: bool = True,
) -> WindowedDataset:
    """Pool the configured instruments' features as knowable at ``as_of``.

    ``start`` leaves out earlier sessions. ``labelled`` is that of ``build_windowed_dataset``.
    """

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
    needed = dict.fromkeys((*settings.features, RETURN_FEATURE))
    registry = FeatureRegistry(tuple(FeatureRegistry().get(name) for name in needed))
    rows: list[RowMapping] = [
        row
        for row in FeatureRepository(engine).read_as_of(as_of, registry=registry, start=start)
        if row["instrument_id"] in wanted
    ]
    missing = wanted - {row["instrument_id"] for row in rows}
    if missing:
        raise ValueError(f"no stored features for instrument ids {sorted(missing)}")
    return build_windowed_dataset(
        cast(Sequence[Mapping[str, Any]], rows),
        as_of,
        feature_names=settings.features,
        sequence_length=settings.sequence_length,
        labelled=labelled,
    )


def fit_config(
    settings: RepresentationLearningSettings, model_config: LSTMConfig
) -> dict[str, ConfigValue]:
    """Everything besides its data that decides what a model learns."""

    return {
        **{f"lstm_{name}": value for name, value in model_config.as_json().items()},
        "instruments": list(settings.instruments),
        "sequence_length": settings.sequence_length,
        "initial_training_sessions": settings.initial_training_sessions,
        "validation_sessions": settings.validation_sessions,
        "test_sessions": settings.test_sessions,
    }


def model_family(
    settings: RepresentationLearningSettings, config: Mapping[str, ConfigValue]
) -> ForecastFamily:
    """The family of all models that ``save_model`` describes with this configuration."""

    return ForecastFamily(
        model_name=LSTMForecaster.name,
        model_version=MODEL_VERSION,
        target_name=TARGET_NAME,
        horizon_sessions=TARGET_HORIZON_SESSIONS,
        feature_set_hash=feature_set_hash(feature_identities_from_registry(settings.features)),
        config_hash=config_hash(config),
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

    config = fit_config(settings, configuration)
    config["evaluation_dataset_sha256"] = report.dataset_sha256
    repository = ForecastRepository(engine)
    created = written = 0
    for fold, forecaster in zip(folds, fitted, strict=True):
        record = save_model(
            forecaster,
            dataset.take(fold.train),
            dataset.take(fold.validation),
            report,
            settings=settings,
            config=config,
            file_name=f"fold_{fold.number:02d}",
        )
        test = dataset.take(fold.test)
        new, rows = repository.save_model_with_forecasts(
            record, test.instrument_ids, utc_datetimes(test.origins), forecaster.predict(test)
        )
        created += new
        written += rows
    return Stage4Run(report, promoted, record.family, created, written)


def save_model(
    forecaster: LSTMForecaster,
    train: WindowedDataset,
    validation: WindowedDataset,
    report: EvaluationReport | None,
    *,
    settings: RepresentationLearningSettings,
    config: Mapping[str, ConfigValue],
    file_name: str,
) -> ForecastModelRecord:
    """Write the checkpoint of a fitted model and return the record to store.

    ``report`` holds the results that decide whether the model may be used. Without any, it may not.
    """

    data_hash = dataset_hash(train, validation)
    relative = f"{config_hash(config)[:16]}/{file_name}.pt"
    path = settings.checkpoint_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = save_checkpoint(forecaster, path, dataset_hash=data_hash)
    started, through = training_window(train, validation)
    metrics: dict[int, dict[str, float]] = {}
    reason = "no results of earlier models yet"
    if report is not None:
        metrics = _fold_metrics(report, forecaster.name)
        reason = (
            f"pooled test MSE: lstm {report.result('lstm').pooled.mse:.6f}, "
            f"persistence {report.result('persistence').pooled.mse:.6f}, "
            f"ridge {report.result('ridge').pooled.mse:.6f}"
        )
    return ForecastModelRecord(
        model_name=forecaster.name,
        model_version=MODEL_VERSION,
        target_name=TARGET_NAME,
        horizon_sessions=TARGET_HORIZON_SESSIONS,
        feature_identities=feature_identities_from_registry(settings.features),
        config=config,
        dataset_hash=data_hash,
        trained_from=started,
        trained_through=through,
        fold_metrics=metrics,
        promoted=report is not None and report.promotions[0].promoted,
        promotion_reason=reason,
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
