"""Scenario summaries, their immutable persistence and point-in-time reads for Stage 5."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from monte_carlo.artifacts import ScenarioRecord, parameters_from_json, parameters_json
from monte_carlo.contracts import ScenarioSet, SimulationConfig
from monte_carlo.tables import scenario_runs, scenario_summaries

DEFAULT_WRITE_BATCH_SIZE = 1_000
MAX_WRITE_BATCH_SIZE = 5_000  # Seven bound fields per row; stay below 65,535 parameters.


def _ascending(values: Sequence[float]) -> bool:
    return all(low < high for low, high in pairwise(values))


@dataclass(frozen=True)
class ScenarioSummary:
    """Distribution of one instrument's cumulative simple return after ``horizon_sessions``."""

    instrument_id: int
    horizon_sessions: int
    mean: float
    standard_deviation: float
    quantile_levels: tuple[float, ...]
    quantile_values: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.horizon_sessions < 1:
            raise ValueError("horizon_sessions must be positive")
        levels = self.quantile_levels
        if not levels or not all(0 < level < 1 for level in levels) or not _ascending(levels):
            raise ValueError("quantile levels must be strictly increasing between 0 and 1")
        if len(self.quantile_values) != len(levels):
            raise ValueError("quantile levels and values must have the same length")
        values = (self.mean, self.standard_deviation, *self.quantile_values)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("summary statistics must be finite")


def summarize_scenarios(
    scenarios: ScenarioSet, horizons: Sequence[int], quantiles: Sequence[float]
) -> tuple[ScenarioSummary, ...]:
    """Summarize ``exp(sum of log returns through h) - 1`` for each horizon and instrument.

    The mean and standard deviation (divisor ``n_paths``) describe the simulated distribution; the
    latter is not the sampling error of the mean. Quantiles interpolate linearly between ordered
    paths. The result is ordered by horizon, then by the scenario set's instrument order.
    """

    steps = [int(horizon) for horizon in horizons]
    if not steps or steps[0] < 1 or steps[-1] > scenarios.config.n_steps or not _ascending(steps):
        raise ValueError("horizons must be strictly increasing between 1 and n_steps")
    levels = tuple(float(level) for level in quantiles)
    summaries: list[ScenarioSummary] = []
    cumulative = np.zeros((scenarios.config.n_paths, len(scenarios.instrument_ids)))
    previous = 0
    for step in steps:
        cumulative += scenarios.log_returns[:, previous:step].sum(axis=1)
        previous = step
        with np.errstate(over="ignore"):  # ScenarioSummary rejects nonfinite statistics.
            returns = np.expm1(cumulative)
        if not np.all(np.isfinite(returns)):
            raise ValueError("cumulative returns must be finite")
        means, deviations = returns.mean(axis=0), returns.std(axis=0)
        values = np.quantile(returns, levels, axis=0)
        summaries.extend(
            ScenarioSummary(
                int(instrument_id),
                step,
                float(means[column]),
                float(deviations[column]),
                levels,
                tuple(values[:, column].tolist()),
            )
            for column, instrument_id in enumerate(scenarios.instrument_ids)
        )
    return tuple(summaries)


def _run_row(record: ScenarioRecord) -> dict[str, Any]:
    return {
        "scenario_key": record.scenario_key,
        "family_key": record.family_key,
        "simulator_name": record.simulator_name,
        "simulator_version": record.simulator_version,
        "instrument_ids": list(record.instrument_ids),
        "parameters": parameters_json(record.parameters),
        **record.simulation_json,
        "calibration_config": record.calibration_json,
        "input_hash": record.input_hash,
        "as_of": record.as_of,
        "fallback_reason": record.fallback_reason,
        "paths_hash": record.paths_hash,
        "path_file": record.path_file,
    }


def _summary_rows(
    record: ScenarioRecord, scenario_key: str, summaries: Sequence[ScenarioSummary]
) -> list[dict[str, Any]]:
    """Require one summary for every instrument at every horizon, and return ordered rows."""

    ordered = sorted(summaries, key=lambda item: (item.horizon_sessions, item.instrument_id))
    horizons = sorted({item.horizon_sessions for item in ordered})
    expected = [(step, item) for step in horizons for item in sorted(record.instrument_ids)]
    if not ordered or [(s.horizon_sessions, s.instrument_id) for s in ordered] != expected:
        raise ValueError("summaries must cover every instrument exactly once at every horizon")
    if horizons[-1] > record.simulation.n_steps:
        raise ValueError("summary horizons must not exceed n_steps")
    return [
        {
            "scenario_key": scenario_key,
            "instrument_id": item.instrument_id,
            "horizon_sessions": item.horizon_sessions,
            "mean": item.mean,
            "standard_deviation": item.standard_deviation,
            "quantile_levels": list(item.quantile_levels),
            "quantile_values": list(item.quantile_values),
        }
        for item in ordered
    ]


class ScenarioRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save(
        self,
        record: ScenarioRecord,
        summaries: Sequence[ScenarioSummary],
        *,
        batch_size: int = DEFAULT_WRITE_BATCH_SIZE,
    ) -> tuple[bool, int]:
        """Insert a run and its summaries in one transaction: both persist or neither does.

        Returns whether the run was new and how many summary rows were inserted. Replaying an
        identical run is a no-op, and a replay may add horizons. Different content under an existing
        key raises. ``path_file`` keeps its first value and is not compared, because a run may be
        repeated with or without storing paths; ``paths_hash`` is compared.
        """

        if not 1 <= batch_size <= MAX_WRITE_BATCH_SIZE:
            raise ValueError(f"batch size must be positive and at most {MAX_WRITE_BATCH_SIZE}")
        if record.paths_hash is None:
            raise ValueError("a run needs the paths_hash of its simulated paths before saving")
        run = _run_row(record)
        rows = _summary_rows(record, run["scenario_key"], summaries)
        with self._engine.begin() as connection:
            created = self._insert_run(connection, run)
            return created, self._insert_summaries(connection, rows, batch_size)

    @staticmethod
    def _insert_run(connection: Connection, row: dict[str, Any]) -> bool:
        inserted = connection.execute(
            pg_insert(scenario_runs)
            .values(row)
            .on_conflict_do_nothing(index_elements=(scenario_runs.c.scenario_key,))
            .returning(scenario_runs.c.scenario_key)
        ).all()
        if inserted:
            return True
        compared = [name for name in row if name != "path_file"]
        stored = connection.execute(
            select(*(scenario_runs.c[name] for name in compared)).where(
                scenario_runs.c.scenario_key == row["scenario_key"]
            )
        ).one()
        mismatched = sorted(name for name in compared if stored._mapping[name] != row[name])
        if mismatched:
            raise ValueError(
                f"scenario run {row['scenario_key']} already stored with different {mismatched}"
            )
        return False

    @staticmethod
    def _insert_summaries(
        connection: Connection, rows: list[dict[str, Any]], batch_size: int
    ) -> int:
        inserted = 0
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset : offset + batch_size]
            created = len(
                connection.execute(
                    pg_insert(scenario_summaries)
                    .values(batch)
                    .on_conflict_do_nothing()
                    .returning(scenario_summaries.c.instrument_id)
                ).all()
            )
            inserted += created
            if created == len(batch):
                continue
            # Rows are ordered by horizon, so this reads back only the batch's own horizons.
            stored = {
                (item["horizon_sessions"], item["instrument_id"]): dict(item)
                for item in connection.execute(
                    select(*(scenario_summaries.c[name] for name in batch[0])).where(
                        scenario_summaries.c.scenario_key == batch[0]["scenario_key"],
                        scenario_summaries.c.horizon_sessions.between(
                            batch[0]["horizon_sessions"], batch[-1]["horizon_sessions"]
                        ),
                    )
                ).mappings()
            }
            for row in batch:
                if stored.get((row["horizon_sessions"], row["instrument_id"])) != row:
                    raise ValueError(
                        f"summary of {row['scenario_key']} for instrument {row['instrument_id']} "
                        f"at horizon {row['horizon_sessions']} already stored with different values"
                    )
        return inserted

    def load(self, scenario_key: str) -> ScenarioRecord:
        """Rebuild a stored run and verify that its content still hashes to its keys."""

        with self._engine.connect() as connection:
            row = connection.execute(
                select(scenario_runs).where(scenario_runs.c.scenario_key == scenario_key)
            ).one_or_none()
        if row is None:
            raise KeyError(f"unknown scenario run: {scenario_key}")
        try:
            record = ScenarioRecord(
                simulator_name=row.simulator_name,
                simulator_version=row.simulator_version,
                parameters=parameters_from_json(row.parameters, tuple(row.instrument_ids)),
                simulation=SimulationConfig(
                    n_paths=row.n_paths,
                    n_steps=row.n_steps,
                    seed=row.seed,
                    antithetic=row.antithetic,
                ),
                calibration_config=row.calibration_config,
                input_hash=row.input_hash,
                as_of=row.as_of,
                fallback_reason=row.fallback_reason,
                paths_hash=row.paths_hash,
                path_file=row.path_file,
            )
            verified = record.scenario_key == scenario_key and record.family_key == row.family_key
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"stored scenario run {scenario_key} is invalid: {error}") from error
        if not verified:
            raise ValueError(f"stored scenario run {scenario_key} does not match its identity")
        return record

    def load_summaries(self, scenario_key: str) -> tuple[ScenarioSummary, ...]:
        """Summaries of a stored run, ordered by ``(horizon_sessions, instrument_id)``."""

        with self._engine.connect() as connection:
            rows = connection.execute(
                select(scenario_summaries)
                .where(scenario_summaries.c.scenario_key == scenario_key)
                .order_by(scenario_summaries.c.horizon_sessions, scenario_summaries.c.instrument_id)
            ).all()
        if not rows:
            raise KeyError(f"unknown scenario run: {scenario_key}")
        return tuple(
            ScenarioSummary(
                row.instrument_id,
                row.horizon_sessions,
                row.mean,
                row.standard_deviation,
                tuple(row.quantile_levels),
                tuple(row.quantile_values),
            )
            for row in rows
        )

    def latest_run(self, family_key: str, as_of: datetime) -> ScenarioRecord | None:
        """The family's run with the latest cutoff at or before ``as_of``, or None.

        Runs calibrated on later data are never returned. Callers decide whether the returned
        ``as_of`` is recent enough and whether a ``fallback_reason`` is acceptable. Two runs that
        share the winning cutoff, for example after a price revision, raise as ambiguous.
        """

        if as_of != as_of or as_of.utcoffset() is None:
            raise ValueError("as_of must be timezone-aware")
        latest = (
            select(func.max(scenario_runs.c.as_of))
            .where(scenario_runs.c.family_key == family_key, scenario_runs.c.as_of <= as_of)
            .scalar_subquery()
        )
        with self._engine.connect() as connection:
            keys = connection.scalars(
                select(scenario_runs.c.scenario_key)
                .where(scenario_runs.c.family_key == family_key, scenario_runs.c.as_of == latest)
                .order_by(scenario_runs.c.scenario_key)
            ).all()
        if len(keys) > 1:
            raise ValueError(f"ambiguous scenario family: runs {list(keys)} share the same as_of")
        return self.load(keys[0]) if keys else None
