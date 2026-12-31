"""Volatility forecasts as they would have been made at the time, for the step ``forecasts``.

Stage 4 trained one model per test year and approved all of them with the results of all years.
Nobody knew those at the time. Here, a close only sees what was known by then:

- **Training.** A model is trained at the close before its first session, on the same samples as
  Stage 4's model of that year.
- **Approval.** The rule is Stage 4's, but it judges what the earlier models forecast at the time,
  as far as the five sessions of a forecast are over. The first model has none before it, so it is
  never approved.
- **Use.** A model forecasts for ``test_sessions`` sessions. At the last of these closes the next
  model is trained.

Models and forecasts are stored in Stage 4's tables, as a family of their own. Rows are only added,
so an interrupted run goes on where it stopped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from sqlalchemy import Engine

from config.settings import RepresentationLearningSettings
from representation_learning.artifacts import ForecastModelRecord, dataset_hash, utc_datetimes
from representation_learning.contracts import FloatArray, TimeArray, WindowedDataset
from representation_learning.data import RETURN_FEATURE, SESSIONS_PER_YEAR
from representation_learning.evaluation import evaluate_forecasters, rolling_origin_folds
from representation_learning.evaluation.harness import EvaluationReport
from representation_learning.persistence import ForecastRepository
from representation_learning.service import fit_config, load_dataset, model_family, save_model
from representation_learning.training.checkpoint import load_checkpoint
from representation_learning.training.config import LSTMConfig
from representation_learning.training.trainer import LSTMForecaster

# A stored forecast, as ``ForecastRepository.read_point_in_time`` returns it.
Row = Mapping[Any, Any]


@dataclass(frozen=True)
class VolatilityForecast:
    """What the model in use forecast at a close, if it is approved.

    ``daily_variances`` are the variances of a daily return by instrument id, already multiplied by
    ``correction``. Without an approved model both are None, and ``reason`` says why.
    """

    daily_variances: Mapping[int, float] | None = None
    correction: float | None = None
    reason: str | None = None


class ForecastHistory:
    """The models and forecasts of one run, brought up to date close by close."""

    def __init__(
        self,
        engine: Engine,
        settings: RepresentationLearningSettings,
        model_config: LSTMConfig | None = None,
    ) -> None:
        self._engine, self._settings = engine, settings
        self._lstm = model_config or replace(LSTMConfig(), seed=settings.seed)
        # The added entry keeps these models apart from those of Stage 4's own evaluation.
        self._config = {**fit_config(settings, self._lstm), "approved_by": "earlier_models"}
        self._repository = ForecastRepository(engine)
        self.family = model_family(settings, self._config)

    def forecast(self, as_of: datetime) -> VolatilityForecast:
        """Do all that was due up to the close ``as_of``, and return the forecast made there.

        What is stored does not depend on whether this is called for every close or only for some.
        """

        self._catch_up(as_of)
        rows = self._repository.read_point_in_time(self.family, as_of, promoted_only=False)
        if not rows:
            sessions = self._settings.initial_training_sessions + self._settings.validation_sessions
            return VolatilityForecast(reason=f"no model yet: the first needs {sessions} sessions")
        latest = [row for row in rows if row["bar_end_at"] == as_of]
        if not latest:
            raise ValueError(f"no stored session closes at {as_of.isoformat()}")
        if not latest[0]["promoted"]:
            model = self._repository.load_model(latest[0]["model_key"])
            return VolatilityForecast(reason=f"model not approved: {model.promotion_reason}")
        correction = self._correction(rows, as_of)
        daily = correction / SESSIONS_PER_YEAR
        return VolatilityForecast(
            {row["instrument_id"]: daily * math.exp(2.0 * row["forecast"]) for row in latest},
            correction,
        )

    def _catch_up(self, as_of: datetime) -> None:
        settings = self._settings
        while True:
            models = self._repository.family_models(self.family, as_of)
            if models:
                sessions = self._use(models[-1], as_of)
                needed = settings.test_sessions
            else:
                known = load_dataset(self._engine, as_of, settings, labelled=False)
                sessions = np.unique(known.origins)
                needed = settings.initial_training_sessions + settings.validation_sessions
            if len(sessions) < needed:
                return
            self._train(utc_datetimes(sessions[needed - 1 : needed])[0], number=len(models))

    def _use(self, model: ForecastModelRecord, as_of: datetime) -> TimeArray:
        """Store the forecasts of ``model`` up to ``as_of``. Return the closes they are made at."""

        settings = self._settings
        trained = _datetime64(model.trained_through)
        windows = load_dataset(
            self._engine,
            as_of,
            settings,
            start=model.trained_through - _enough_days(settings.sequence_length),
            labelled=False,
        )
        if trained not in windows.origins:
            raise ValueError(f"no complete window at {model.trained_through.isoformat()}")
        windows = windows.take(np.flatnonzero(windows.origins > trained))
        sessions = np.unique(windows.origins)[: settings.test_sessions]
        # A session is stored for all instruments or for none, so one shows which are stored.
        stored = self._repository.read_point_in_time(
            self.family,
            as_of,
            instrument_ids=windows.instrument_ids[:1].tolist(),
            promoted_only=False,
        )
        done = _datetime64(stored[-1]["bar_end_at"]) if stored else trained
        pending = windows.take(np.flatnonzero(np.isin(windows.origins, sessions[sessions > done])))
        if len(pending):
            assert model.checkpoint_path is not None
            forecaster = load_checkpoint(
                settings.checkpoint_dir / model.checkpoint_path,
                expected_hash=model.checkpoint_hash,
            ).forecaster
            # Each session is a batch of its own. In a larger one, the last digits could differ.
            values = [
                forecaster.predict(pending.take(np.flatnonzero(pending.origins == session)))
                for session in np.unique(pending.origins)
            ]
            self._repository.write_forecasts(
                model.model_key,
                pending.instrument_ids,
                utc_datetimes(pending.origins),
                np.concatenate(values),
            )
        return sessions

    def _train(self, trained_at: datetime, *, number: int) -> None:
        """Fit the model after ``number`` earlier ones, and decide whether it may act."""

        settings = self._settings
        dataset = load_dataset(self._engine, trained_at, settings)
        earlier = self._repository.read_point_in_time(self.family, trained_at, promoted_only=False)
        report = judge_earlier_models(dataset, earlier, settings)
        # The split of Stage 4. No label ends after ``trained_at``, so none reaches the test year.
        start = settings.initial_training_sessions + number * settings.test_sessions
        validation_start = np.unique(dataset.origins)[start]
        train = dataset.take(np.flatnonzero(dataset.label_ends < validation_start))
        validation = dataset.take(np.flatnonzero(dataset.origins >= validation_start))
        forecaster = LSTMForecaster(self._lstm)
        forecaster.fit(train, validation)
        record = save_model(
            forecaster,
            train,
            validation,
            report,
            settings=settings,
            config=self._config,
            # Runs on other data write other files.
            file_name=dataset_hash(train, validation)[:16],
        )
        if record.trained_through != trained_at:
            raise ValueError(f"the data of the model trained at {trained_at} do not end there")
        self._repository.save_model_with_forecasts(record, (), (), np.empty(0))

    def _correction(self, forecasts: Sequence[Row], as_of: datetime) -> float:
        """The average of ``exp(2 * error)`` over all forecasts whose five sessions are over.

        The models forecast a logarithm, so a variance computed from it is too low on average. This
        is the factor that would have corrected it so far (Duan, 1983).
        """

        returns = self._settings.model_copy(
            update={"features": (RETURN_FEATURE,), "sequence_length": 1}
        )
        start = forecasts[0]["bar_end_at"] - _enough_days(returns.sequence_length)
        known = load_dataset(self._engine, as_of, returns, start=start)
        realized = dict(zip(_keys(known), known.targets.tolist(), strict=True))
        last = utc_datetimes(known.origins[-1:])[0]
        errors = [
            realized[row["instrument_id"], row["bar_end_at"]] - row["forecast"]
            for row in forecasts
            if row["bar_end_at"] <= last
        ]
        return float(np.mean(np.exp(2.0 * np.array(errors))))


def judge_earlier_models(
    dataset: WindowedDataset, forecasts: Sequence[Row], settings: RepresentationLearningSettings
) -> EvaluationReport | None:
    """Stage 4's evaluation of the models so far, None if there are none.

    ``dataset`` ends when the next model is trained, so it only has labels that were known by then.
    """

    if not forecasts:
        return None
    folds = rolling_origin_folds(
        dataset,
        initial_train_sessions=settings.initial_training_sessions,
        validation_sessions=settings.validation_sessions,
        test_sessions=settings.test_sessions,
        # The last five sessions of the latest test year have no label yet.
        keep_incomplete=True,
    )
    return evaluate_forecasters(dataset, folds, (lambda: _RecordedForecasts(forecasts),))


class _RecordedForecasts:
    """The forecasts that the models made at the time, as a ``Forecaster`` to be scored."""

    name = LSTMForecaster.name

    def __init__(self, rows: Sequence[Row]) -> None:
        self._values = {(row["instrument_id"], row["bar_end_at"]): row["forecast"] for row in rows}

    def fit(self, train: WindowedDataset, validation: WindowedDataset) -> None:
        del train, validation

    def predict(self, windows: WindowedDataset) -> FloatArray:
        return np.array([self._values[key] for key in _keys(windows)], dtype=np.float64)


def _keys(windows: WindowedDataset) -> Iterable[tuple[int, datetime]]:
    return zip(windows.instrument_ids.tolist(), utc_datetimes(windows.origins), strict=True)


def _datetime64(time: datetime) -> np.datetime64:
    return np.datetime64(time.astimezone(UTC).replace(tzinfo=None), "ns")


def _enough_days(sequence_length: int) -> timedelta:
    """Calendar days that contain a full window and five returns, whatever the holidays."""

    return timedelta(days=2 * sequence_length + 10)
