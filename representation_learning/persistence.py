"""Immutable persistence and point-in-time reads for Stage 4 forecast models and forecasts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import ColumnElement, Connection, Engine, Row, RowMapping, and_, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from representation_learning.artifacts import FeatureIdentity, ForecastFamily, ForecastModelRecord
from representation_learning.contracts import FloatArray, IntArray
from representation_learning.tables import forecast_models, forecasts

DEFAULT_WRITE_BATCH_SIZE = 1_000
MAX_WRITE_BATCH_SIZE = 10_000  # Four bound fields per row; stay below 65,535 parameters.


def _forecast_rows(
    model_key: str,
    trained_from: datetime,
    instrument_ids: Sequence[int] | IntArray,
    origins: Sequence[datetime],
    values: FloatArray,
) -> list[dict[str, object]]:
    """Validate one forecast block and return its rows ordered by ``(origin, instrument)``."""

    forecast = np.asarray(values, dtype=np.float64)
    if forecast.shape != (len(origins),) or len(instrument_ids) != len(origins):
        raise ValueError("instrument ids, origins and forecasts must be aligned 1-D sequences")
    if not np.all(np.isfinite(forecast)):
        raise ValueError("forecasts must be finite")
    if any(origin != origin or origin.utcoffset() is None for origin in origins):
        raise ValueError("forecast origins must be timezone-aware")
    if any(origin < trained_from for origin in origins):
        raise ValueError("forecasts cannot precede the model's training window")
    ordered = sorted(
        (origin, int(instrument_id), float(value))
        for origin, instrument_id, value in zip(origins, instrument_ids, forecast, strict=True)
    )
    if len({(origin, instrument_id) for origin, instrument_id, _ in ordered}) != len(ordered):
        raise ValueError("each instrument may have only one forecast per origin")
    return [
        {
            "model_key": model_key,
            "instrument_id": instrument_id,
            "bar_end_at": origin,
            "forecast": value,
        }
        for origin, instrument_id, value in ordered
    ]


def _require_batch_size(batch_size: int) -> None:
    if batch_size < 1 or batch_size > MAX_WRITE_BATCH_SIZE:
        raise ValueError(f"batch size must be positive and at most {MAX_WRITE_BATCH_SIZE}")


def _in_family(family: ForecastFamily) -> ColumnElement[bool]:
    return and_(
        forecast_models.c.model_name == family.model_name,
        forecast_models.c.model_version == family.model_version,
        forecast_models.c.target_name == family.target_name,
        forecast_models.c.horizon_sessions == family.horizon_sessions,
        forecast_models.c.feature_set_hash == family.feature_set_hash,
        forecast_models.c.config_hash == family.config_hash,
    )


def _record(row: Row[Any]) -> ForecastModelRecord:
    """Rebuild a stored record and verify that its content still hashes to its key."""

    record = ForecastModelRecord(
        model_name=row.model_name,
        model_version=row.model_version,
        target_name=row.target_name,
        horizon_sessions=row.horizon_sessions,
        feature_identities=tuple(FeatureIdentity(**item) for item in row.feature_identities),
        config=row.config,
        dataset_hash=row.dataset_hash,
        trained_from=row.trained_from,
        trained_through=row.trained_through,
        fold_metrics={item["fold"]: item["metrics"] for item in row.fold_metrics},
        promoted=row.promoted,
        promotion_reason=row.promotion_reason,
        checkpoint_hash=row.checkpoint_hash,
        checkpoint_path=row.checkpoint_path,
    )
    if record.model_key != row.model_key:
        raise ValueError(f"stored forecast model {row.model_key} does not match its identity")
    return record


class ForecastRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save_model_with_forecasts(
        self,
        record: ForecastModelRecord,
        instrument_ids: Sequence[int] | IntArray,
        origins: Sequence[datetime],
        values: FloatArray,
        *,
        batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ) -> tuple[bool, int]:
        """Insert a model and its forecasts in one transaction: both persist or neither does.

        Returns whether the model row was new and how many forecast rows were inserted. Replaying
        identical rows is a no-op; a changed payload under an existing key raises.
        """

        _require_batch_size(batch_size)
        rows = _forecast_rows(
            record.model_key, record.trained_from, instrument_ids, origins, values
        )
        with self._engine.begin() as connection:
            created = self._insert_model(connection, record)
            return created, self._insert_forecasts(connection, record.model_key, rows, batch_size)

    def write_forecasts(
        self,
        model_key: str,
        instrument_ids: Sequence[int] | IntArray,
        origins: Sequence[datetime],
        values: FloatArray,
        *,
        batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ) -> int:
        """Add forecasts for a stored model atomically; return the number of new rows."""

        _require_batch_size(batch_size)
        with self._engine.begin() as connection:
            trained_from: datetime | None = connection.scalar(
                select(forecast_models.c.trained_from).where(
                    forecast_models.c.model_key == model_key
                )
            )
            if trained_from is None:
                raise KeyError(f"unknown forecast model: {model_key}")
            rows = _forecast_rows(model_key, trained_from, instrument_ids, origins, values)
            return self._insert_forecasts(connection, model_key, rows, batch_size)

    @staticmethod
    def _insert_model(connection: Connection, record: ForecastModelRecord) -> bool:
        row = {
            "model_key": record.model_key,
            "model_name": record.model_name,
            "model_version": record.model_version,
            "target_name": record.target_name,
            "horizon_sessions": record.horizon_sessions,
            "feature_identities": record.feature_identities_json,
            "feature_set_hash": record.feature_set_hash,
            "config": record.config_json,
            "config_hash": record.config_hash,
            "dataset_hash": record.dataset_hash,
            "trained_from": record.trained_from,
            "trained_through": record.trained_through,
            "fold_metrics": record.fold_metrics_json,
            "promoted": record.promoted,
            "promotion_reason": record.promotion_reason,
            "checkpoint_hash": record.checkpoint_hash,
            "checkpoint_path": record.checkpoint_path,
        }
        inserted = connection.execute(
            pg_insert(forecast_models)
            .values(row)
            .on_conflict_do_nothing(index_elements=(forecast_models.c.model_key,))
            .returning(forecast_models.c.model_key)
        ).all()
        if inserted:
            return True
        stored = connection.execute(
            select(*(forecast_models.c[name] for name in row)).where(
                forecast_models.c.model_key == record.model_key
            )
        ).one()
        mismatched = sorted(name for name in row if stored._mapping[name] != row[name])
        if mismatched:
            raise ValueError(f"model {record.model_key} already stored with different {mismatched}")
        return False

    @staticmethod
    def _insert_forecasts(
        connection: Connection, model_key: str, rows: list[dict[str, object]], batch_size: int
    ) -> int:
        inserted = 0
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset : offset + batch_size]
            created = len(
                connection.execute(
                    pg_insert(forecasts)
                    .values(batch)
                    .on_conflict_do_nothing()
                    .returning(forecasts.c.instrument_id)
                ).all()
            )
            inserted += created
            if created == len(batch):
                continue
            # Rows are ordered by origin, so this reads back only the batch's own time range.
            stored = {
                (item.instrument_id, item.bar_end_at): item.forecast
                for item in connection.execute(
                    select(
                        forecasts.c.instrument_id, forecasts.c.bar_end_at, forecasts.c.forecast
                    ).where(
                        forecasts.c.model_key == model_key,
                        forecasts.c.bar_end_at.between(
                            batch[0]["bar_end_at"], batch[-1]["bar_end_at"]
                        ),
                    )
                )
            }
            for row in batch:
                if stored.get((row["instrument_id"], row["bar_end_at"])) != row["forecast"]:
                    raise ValueError(
                        f"forecast of {model_key} for instrument {row['instrument_id']} at "
                        f"{row['bar_end_at']} already stored with a different value"
                    )
        return inserted

    def load_model(self, model_key: str) -> ForecastModelRecord:
        """Rebuild a stored record and verify that its content still hashes to its key."""

        with self._engine.connect() as connection:
            row = connection.execute(
                select(forecast_models).where(forecast_models.c.model_key == model_key)
            ).one_or_none()
        if row is None:
            raise KeyError(f"unknown forecast model: {model_key}")
        return _record(row)

    def family_models(
        self, family: ForecastFamily, as_of: datetime
    ) -> tuple[ForecastModelRecord, ...]:
        """The family's models with ``trained_through <= as_of``, in this order.

        Two models that share a ``trained_through`` raise, as in ``read_point_in_time``.
        """

        if as_of != as_of or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        with self._engine.connect() as connection:
            rows = connection.execute(
                select(forecast_models)
                .where(_in_family(family), forecast_models.c.trained_through <= as_of)
                .order_by(forecast_models.c.trained_through)
            ).all()
        if len({row.trained_through for row in rows}) != len(rows):
            raise ValueError("ambiguous model family: several models share trained_through")
        return tuple(_record(row) for row in rows)

    def read_point_in_time(
        self,
        family: ForecastFamily,
        as_of: datetime,
        *,
        instrument_ids: Sequence[int] | None = None,
        promoted_only: bool = True,
    ) -> tuple[RowMapping, ...]:
        """Out-of-sample forecasts with ``trained_through < bar_end_at <= as_of``.

        When several models of the family qualify for an instrument and origin, the one with the
        latest cutoff wins. Unpromoted models are ignored unless ``promoted_only`` is False, which
        is for research only. Rows are ordered by ``(bar_end_at, instrument_id)``.
        """

        if as_of != as_of or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        eligible_models = and_(_in_family(family), forecast_models.c.trained_through < as_of)
        if promoted_only:
            eligible_models = and_(eligible_models, forecast_models.c.promoted.is_(True))
        statement = (
            select(
                forecasts.c.instrument_id,
                forecasts.c.bar_end_at,
                forecasts.c.forecast,
                forecasts.c.model_key,
                forecast_models.c.trained_through,
                forecast_models.c.promoted,
            )
            .join(forecast_models, forecast_models.c.model_key == forecasts.c.model_key)
            .where(
                eligible_models,
                forecasts.c.bar_end_at > forecast_models.c.trained_through,
                forecasts.c.bar_end_at <= as_of,
            )
            .distinct(forecasts.c.bar_end_at, forecasts.c.instrument_id)
            .order_by(
                forecasts.c.bar_end_at,
                forecasts.c.instrument_id,
                forecast_models.c.trained_through.desc(),
            )
        )
        if instrument_ids is not None:
            statement = statement.where(forecasts.c.instrument_id.in_(tuple(instrument_ids)))
        with self._engine.connect() as connection:
            duplicate = connection.execute(
                select(forecast_models.c.trained_through)
                .where(eligible_models)
                .group_by(forecast_models.c.trained_through)
                .having(func.count() > 1)
            ).first()
            if duplicate is not None:
                raise ValueError(
                    "ambiguous model family: several models share trained_through "
                    f"{duplicate.trained_through}"
                )
            return tuple(connection.execute(statement).mappings())
