"""Immutable persistence and point-in-time reads for Stage 3 regime models and probabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

import numpy as np
from sqlalchemy import ColumnElement, Connection, Engine, RowMapping, and_, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert as pg_insert

from data_pipeline.schema.tables import instruments
from regime_detection.artifacts import RegimeModelRecord, model_from_parameters
from regime_detection.hmm.gaussian import FloatArray, GaussianHMM
from regime_detection.tables import PROBABILITY_KINDS, regime_history, regime_models

DEFAULT_WRITE_BATCH_SIZE = 1_000
MAX_WRITE_BATCH_SIZE = 10_000  # Five bound fields per row; stay below 65,535 parameters.
_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ModelFamily:
    """Models comparable over time: same name, version, fit configuration and instrument."""

    model_name: str
    model_version: int
    config_hash: str
    instrument_id: int


@dataclass(frozen=True)
class StoredRegimeModel:
    """One persisted fit of a model family, rebuilt from its stored parameters."""

    model_key: str
    trained_from: datetime
    trained_through: datetime
    data_hash: str
    model: GaussianHMM
    standardization_mean: FloatArray
    standardization_std: FloatArray


def _in_family(family: ModelFamily) -> ColumnElement[bool]:
    return and_(
        regime_models.c.model_name == family.model_name,
        regime_models.c.model_version == family.model_version,
        regime_models.c.config_hash == family.config_hash,
        regime_models.c.instrument_id == family.instrument_id,
    )


def _probability_rows(
    model_key: str,
    kind: str,
    timestamps: Sequence[datetime],
    probabilities: FloatArray,
    n_states: int,
    trained_from: datetime,
) -> list[dict[str, object]]:
    if kind not in PROBABILITY_KINDS:
        raise ValueError(f"probability kind must be one of {PROBABILITY_KINDS}")
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape != (len(timestamps), n_states):
        raise ValueError(f"probabilities must have shape ({len(timestamps)}, {n_states})")
    if values.size == 0:
        return []
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("probabilities must be finite and within [0, 1]")
    if np.any(np.abs(values.sum(axis=1) - 1.0) > _SUM_TOLERANCE):
        raise ValueError("each row of probabilities must sum to 1")
    if any(stamp.utcoffset() is None for stamp in timestamps):
        raise ValueError("timestamps must be timezone-aware")
    if any(later <= earlier for earlier, later in pairwise(timestamps)):
        raise ValueError("timestamps must be strictly increasing")
    if timestamps[0] < trained_from:
        raise ValueError("probabilities cannot precede the model's training sequence")
    return [
        {
            "model_key": model_key,
            "probability_kind": kind,
            "bar_end_at": stamp,
            "state": state,
            "probability": float(values[row, state]),
        }
        for row, stamp in enumerate(timestamps)
        for state in range(n_states)
    ]


def _require_batch_size(batch_size: int) -> None:
    if batch_size < 1 or batch_size > MAX_WRITE_BATCH_SIZE:
        raise ValueError(f"batch size must be positive and at most {MAX_WRITE_BATCH_SIZE}")


class RegimeRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save_model(self, record: RegimeModelRecord) -> bool:
        """Insert an immutable model row; return False if an identical row already exists.

        A different payload under the same key means a supposedly deterministic fit changed, so
        it raises instead of overwriting.
        """

        with self._engine.begin() as connection:
            return self._insert_model(connection, record)

    def save_model_with_probabilities(
        self,
        record: RegimeModelRecord,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: FloatArray,
        *,
        batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ) -> tuple[bool, int]:
        """Insert a model and its probabilities in one transaction: both persist or neither does.

        Returns whether the model row was new and how many probability rows were inserted.
        """

        _require_batch_size(batch_size)
        with self._engine.begin() as connection:
            created = self._insert_model(connection, record)
            written = self._insert_probabilities(
                connection, record.model_key, kind, timestamps, probabilities, batch_size
            )
        return created, written

    @staticmethod
    def _insert_model(connection: Connection, record: RegimeModelRecord) -> bool:
        row = {
            "model_key": record.model_key,
            "model_name": record.model_name,
            "model_version": record.model_version,
            "config_hash": record.config_hash,
            "data_hash": record.data_hash,
            "instrument_id": record.instrument_id,
            "feature_identities": record.feature_identities_json,
            "n_states": record.model.n_states,
            "trained_from": record.trained_from,
            "trained_through": record.trained_through,
            "n_observations": record.model.n_observations,
            "log_likelihood": record.model.log_likelihood,
            "bic": record.model.bic,
            "converged": record.model.converged,
            "parameters": record.parameters,
        }
        inserted = connection.execute(
            pg_insert(regime_models)
            .values(row)
            .on_conflict_do_nothing(index_elements=(regime_models.c.model_key,))
            .returning(regime_models.c.model_key)
        ).all()
        if inserted:
            return True
        stored = connection.execute(
            select(*(regime_models.c[name] for name in row)).where(
                regime_models.c.model_key == record.model_key
            )
        ).one()
        mismatched = sorted(name for name in row if stored._mapping[name] != row[name])
        if mismatched:
            raise ValueError(f"model {record.model_key} already stored with different {mismatched}")
        return False

    def write_probabilities(
        self,
        model_key: str,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: FloatArray,
        *,
        batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ) -> int:
        """Insert probabilities for a stored model; return the number of new rows.

        Rows are immutable. Rewriting an existing row with a different value raises and rolls
        back the whole call, because a stored model's outputs must not change.
        """

        _require_batch_size(batch_size)
        with self._engine.begin() as connection:
            return self._insert_probabilities(
                connection, model_key, kind, timestamps, probabilities, batch_size
            )

    @classmethod
    def _insert_probabilities(
        cls,
        connection: Connection,
        model_key: str,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: FloatArray,
        batch_size: int,
    ) -> int:
        model = connection.execute(
            select(regime_models.c.n_states, regime_models.c.trained_from).where(
                regime_models.c.model_key == model_key
            )
        ).one_or_none()
        if model is None:
            raise KeyError(f"unknown regime model: {model_key}")
        rows = _probability_rows(
            model_key, kind, timestamps, probabilities, model.n_states, model.trained_from
        )
        if not rows:
            return 0
        inserted = 0
        for offset in range(0, len(rows), batch_size):
            result = connection.execute(
                pg_insert(regime_history)
                .values(rows[offset : offset + batch_size])
                .on_conflict_do_nothing()
                .returning(regime_history.c.state)
            )
            inserted += len(result.all())
        if inserted < len(rows):
            cls._require_identical(connection, model_key, kind, timestamps, rows)
        return inserted

    @staticmethod
    def _require_identical(
        connection: Connection,
        model_key: str,
        kind: str,
        timestamps: Sequence[datetime],
        rows: list[dict[str, object]],
    ) -> None:
        stored = {
            (item.bar_end_at, item.state): item.probability
            for item in connection.execute(
                select(
                    regime_history.c.bar_end_at,
                    regime_history.c.state,
                    regime_history.c.probability,
                ).where(
                    regime_history.c.model_key == model_key,
                    regime_history.c.probability_kind == kind,
                    regime_history.c.bar_end_at.between(timestamps[0], timestamps[-1]),
                )
            )
        }
        for row in rows:
            if stored.get((row["bar_end_at"], row["state"])) != row["probability"]:
                raise ValueError(
                    f"regime_history for {model_key} at {row['bar_end_at']} already stored with a "
                    "different probability"
                )

    def load_model(self, model_key: str) -> tuple[GaussianHMM, FloatArray, FloatArray]:
        """Rebuild a stored model and its training standardization."""

        with self._engine.connect() as connection:
            row = connection.execute(
                select(
                    regime_models.c.parameters,
                    regime_models.c.log_likelihood,
                    regime_models.c.converged,
                    regime_models.c.n_observations,
                ).where(regime_models.c.model_key == model_key)
            ).one_or_none()
        if row is None:
            raise KeyError(f"unknown regime model: {model_key}")
        return model_from_parameters(
            row.parameters,
            log_likelihood=row.log_likelihood,
            converged=row.converged,
            n_observations=row.n_observations,
        )

    def read_point_in_time(self, family: ModelFamily, as_of: datetime) -> tuple[RowMapping, ...]:
        """Filtered probabilities that were knowable at each bar, up to ``as_of``.

        A row qualifies only if its model was trained strictly before the bar
        (``trained_through < bar_end_at``), so in-sample fits never appear as live signal. When
        several models qualify for one bar, the one with the latest cutoff wins, and every state
        for that bar comes from that single model. Smoothed rows are never returned.
        """

        if as_of != as_of or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        in_family = and_(
            regime_models.c.model_name == family.model_name,
            regime_models.c.model_version == family.model_version,
            regime_models.c.config_hash == family.config_hash,
            regime_models.c.instrument_id == family.instrument_id,
        )
        with self._engine.connect() as connection:
            duplicate_cutoffs = connection.execute(
                select(regime_models.c.trained_through)
                .where(in_family)
                .group_by(regime_models.c.trained_through)
                .having(func.count() > 1)
            ).first()
            if duplicate_cutoffs is not None:
                raise ValueError(
                    "ambiguous model family: several models share trained_through "
                    f"{duplicate_cutoffs.trained_through}"
                )
            eligible = and_(
                in_family,
                regime_history.c.probability_kind == "filtered",
                regime_history.c.bar_end_at > regime_models.c.trained_through,
                regime_history.c.bar_end_at <= as_of,
            )
            chosen = (
                select(regime_history.c.bar_end_at, regime_history.c.model_key)
                .join(regime_models, regime_models.c.model_key == regime_history.c.model_key)
                .where(eligible)
                .distinct(regime_history.c.bar_end_at)
                .order_by(regime_history.c.bar_end_at, regime_models.c.trained_through.desc())
                .subquery()
            )
            statement = (
                select(
                    regime_history.c.bar_end_at,
                    regime_history.c.state,
                    regime_history.c.probability,
                    regime_history.c.model_key,
                    regime_models.c.trained_through,
                )
                .join(regime_models, regime_models.c.model_key == regime_history.c.model_key)
                .where(
                    regime_history.c.probability_kind == "filtered",
                    tuple_(regime_history.c.bar_end_at, regime_history.c.model_key).in_(
                        select(chosen.c.bar_end_at, chosen.c.model_key)
                    ),
                )
                .order_by(regime_history.c.bar_end_at, regime_history.c.state)
            )
            return tuple(connection.execute(statement).mappings())

    def family_models(self, family: ModelFamily) -> tuple[StoredRegimeModel, ...]:
        """Every stored fit of a family, rebuilt, in ascending ``trained_through`` order.

        Two fits sharing a cutoff make the family ambiguous, as in ``read_point_in_time``.
        """

        with self._engine.connect() as connection:
            rows = connection.execute(
                select(
                    regime_models.c.model_key,
                    regime_models.c.trained_from,
                    regime_models.c.trained_through,
                    regime_models.c.data_hash,
                    regime_models.c.parameters,
                    regime_models.c.log_likelihood,
                    regime_models.c.converged,
                    regime_models.c.n_observations,
                )
                .where(_in_family(family))
                .order_by(regime_models.c.trained_through, regime_models.c.model_key)
            ).all()
        cutoffs = [row.trained_through for row in rows]
        if len(set(cutoffs)) != len(cutoffs):
            raise ValueError("ambiguous model family: several models share trained_through")
        stored: list[StoredRegimeModel] = []
        for row in rows:
            model, mean, std = model_from_parameters(
                row.parameters,
                log_likelihood=row.log_likelihood,
                converged=row.converged,
                n_observations=row.n_observations,
            )
            stored.append(
                StoredRegimeModel(
                    row.model_key,
                    row.trained_from,
                    row.trained_through,
                    row.data_hash,
                    model,
                    mean,
                    std,
                )
            )
        return tuple(stored)

    def latest_bar(self, family: ModelFamily, kind: str = "filtered") -> datetime | None:
        """Latest ``bar_end_at`` written for any model of the family, or None if none."""

        if kind not in PROBABILITY_KINDS:
            raise ValueError(f"probability kind must be one of {PROBABILITY_KINDS}")
        statement = (
            select(func.max(regime_history.c.bar_end_at))
            .select_from(
                regime_history.join(
                    regime_models, regime_models.c.model_key == regime_history.c.model_key
                )
            )
            .where(_in_family(family), regime_history.c.probability_kind == kind)
        )
        with self._engine.connect() as connection:
            latest: datetime | None = connection.scalar(statement)
        return latest

    def resolve_instruments(self, symbols: Sequence[str]) -> dict[str, int]:
        """Map canonical symbols to active instrument ids; unknown symbols are left out."""

        if not symbols:
            return {}
        with self._engine.connect() as connection:
            rows = connection.execute(
                select(instruments.c.canonical_symbol, instruments.c.instrument_id).where(
                    instruments.c.canonical_symbol.in_(tuple(symbols)),
                    instruments.c.active.is_(True),
                )
            ).all()
        resolved: dict[str, int] = {}
        for row in rows:
            if row.canonical_symbol in resolved:
                raise ValueError(f"several active instruments share symbol {row.canonical_symbol}")
            resolved[row.canonical_symbol] = int(row.instrument_id)
        return resolved
