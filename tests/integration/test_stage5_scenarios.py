"""Stage 5 scenario run and summary persistence against PostgreSQL."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import CheckConstraint, Engine, Table, func, insert, inspect, select, text, update
from sqlalchemy.exc import IntegrityError

from data_pipeline.schema.tables import instruments, metadata
from monte_carlo.artifacts import ScenarioRecord, parameters_json
from monte_carlo.contracts import (
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.paths import attach_paths, load_paths
from monte_carlo.persistence import ScenarioRepository, ScenarioSummary, summarize_scenarios
from monte_carlo.tables import scenario_runs, scenario_summaries

AS_OF = datetime(2026, 12, 1, 21, tzinfo=UTC)
CONFIG = SimulationConfig(n_paths=50, n_steps=3, seed=2**62)
TABLES = {"scenario_runs", "scenario_summaries"}
pytestmark = pytest.mark.database


def _instruments(engine: Engine, *symbols: str) -> tuple[int, ...]:
    with engine.begin() as connection:
        return tuple(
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
        )


def _run(
    ids: tuple[int, ...], day: int = 0, *, regime: bool = False, **overrides: object
) -> tuple[ScenarioRecord, ScenarioSet]:
    rng = np.random.default_rng(day)
    root = rng.normal(0, 0.01, (len(ids), len(ids) + 2))
    market = MarketParameters(ids, rng.normal(0, 1e-4, len(ids)), root @ root.T)
    calm = replace(market, covariance=market.covariance / 3)
    parameters = (
        RegimeParameters(
            np.array([1 / 3, 2 / 3]), np.array([[0.9, 0.1], [0.2, 0.8]]), (calm, market)
        )
        if regime
        else market
    )
    fields: dict[str, object] = {
        "simulator_name": "gbm",
        "simulator_version": 1,
        "parameters": parameters,
        "simulation": CONFIG,
        # 1e16 would come back as an integer, and so hash differently, from a JSONB column.
        "calibration_config": {"lookback_sessions": 756, "big": 1e16, "regimes": True},
        "input_hash": f"{day:064x}",
        "as_of": AS_OF + timedelta(days=day),
    }
    record = ScenarioRecord(**(fields | overrides))  # type: ignore[arg-type]
    scenarios = ScenarioSet(
        ids,
        rng.normal(0, 0.01, (50, 3, len(ids))),
        CONFIG,
        rng.integers(0, 2, (50, 3)) if regime else None,
    )
    return attach_paths(record, scenarios), scenarios


def _summaries(
    scenarios: ScenarioSet, horizons: Sequence[int] = (1, 3)
) -> tuple[ScenarioSummary, ...]:
    return summarize_scenarios(scenarios, horizons, (0.05, 0.5, 0.95))


def _count(engine: Engine, table: Table) -> int:
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(table)).scalar_one()


@pytest.mark.parametrize("regime", [False, True])
def test_run_round_trips_with_its_paths_and_replay_is_idempotent(
    clean_engine: Engine, tmp_path: Path, regime: bool
) -> None:
    repository = ScenarioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ")[::-1]
    record, scenarios = _run(ids, regime=regime)
    record = attach_paths(record, scenarios, tmp_path)
    summaries = _summaries(scenarios)
    assert repository.save(record, summaries, batch_size=3) == (True, 4)
    assert repository.save(record, summaries, batch_size=1) == (False, 0)

    loaded = repository.load(record.scenario_key)
    assert loaded.scenario_key == record.scenario_key
    assert loaded.instrument_ids == ids
    assert parameters_json(loaded.parameters) == parameters_json(record.parameters)
    assert loaded.simulation == CONFIG
    assert loaded.as_of == record.as_of
    assert (loaded.paths_hash, loaded.path_file) == (record.paths_hash, record.path_name)
    paths = load_paths(loaded, tmp_path)
    np.testing.assert_array_equal(paths.log_returns, scenarios.log_returns)
    # Exact equality: a loaded set reproduces the stored summaries bit for bit.
    assert set(repository.load_summaries(record.scenario_key)) == set(_summaries(paths))
    with pytest.raises(KeyError):
        repository.load("f" * 64)
    with pytest.raises(KeyError):
        repository.load_summaries("f" * 64)


def test_replay_may_add_horizons_and_ignores_path_storage(
    clean_engine: Engine, tmp_path: Path
) -> None:
    repository = ScenarioRepository(clean_engine)
    record, scenarios = _run(_instruments(clean_engine, "SPY"))
    repository.save(record, _summaries(scenarios, (3,)))
    stored = attach_paths(record, scenarios, tmp_path)
    assert repository.save(stored, _summaries(scenarios, (1, 2, 3))) == (False, 2)
    loaded = repository.load(record.scenario_key)
    assert loaded.path_file is None
    np.testing.assert_array_equal(load_paths(loaded, tmp_path).log_returns, scenarios.log_returns)
    horizons = [item.horizon_sessions for item in repository.load_summaries(record.scenario_key)]
    assert horizons == [1, 2, 3]


def test_failed_save_leaves_neither_run_nor_summaries(clean_engine: Engine) -> None:
    ids = (*_instruments(clean_engine, "SPY"), 999)
    record, scenarios = _run(ids)
    # The unknown instrument sorts into a later batch, after the run and an earlier row are sent.
    with pytest.raises(IntegrityError):
        ScenarioRepository(clean_engine).save(record, _summaries(scenarios), batch_size=1)
    assert _count(clean_engine, scenario_runs) == 0
    assert _count(clean_engine, scenario_summaries) == 0


def test_changed_content_under_the_same_key_is_rejected(clean_engine: Engine) -> None:
    repository = ScenarioRepository(clean_engine)
    record, scenarios = _run(_instruments(clean_engine, "SPY", "QQQ"))
    summaries = _summaries(scenarios, (1, 3))
    repository.save(record, summaries)
    for changed in (
        replace(record, paths_hash="d" * 64),
        replace(record, fallback_reason="no regime model"),
    ):
        assert changed.scenario_key == record.scenario_key
        with pytest.raises(ValueError, match="different"):
            repository.save(changed, summaries)
    # The new horizon 2 is sent before the conflict and must be rolled back with it.
    altered = list(_summaries(scenarios, (1, 2, 3)))
    altered[-1] = replace(altered[-1], mean=float(np.nextafter(altered[-1].mean, 1.0)))
    with pytest.raises(ValueError, match="different values"):
        repository.save(record, altered, batch_size=1)
    with pytest.raises(ValueError, match="different values"):
        repository.save(record, summarize_scenarios(scenarios, (1, 3), (0.5,)))
    assert set(repository.load_summaries(record.scenario_key)) == set(summaries)
    assert repository.load(record.scenario_key).fallback_reason is None


@pytest.mark.parametrize(
    "values",
    [
        {"input_hash": "9" * 64},
        {"seed": 1},
        {"as_of": AS_OF + timedelta(days=1)},
        {"family_key": "9" * 64},
        {"calibration_config": {"lookback_sessions": 1}},
        {"parameters": {"kind": "market", "log_mean": [0.0], "covariance": [[1.0]]}},
        {"parameters": {"kind": "market", "log_mean": [0.0], "covariance": [[-1.0]]}},
        {"parameters": {"kind": "market"}},
    ],
)
def test_load_detects_tampered_rows(clean_engine: Engine, values: dict[str, object]) -> None:
    repository = ScenarioRepository(clean_engine)
    record, scenarios = _run(_instruments(clean_engine, "SPY"))
    repository.save(record, _summaries(scenarios))
    with clean_engine.begin() as connection:
        connection.execute(update(scenario_runs).values(values))
    with pytest.raises(ValueError, match=r"does not match its identity|is invalid"):
        repository.load(record.scenario_key)


def test_latest_run_is_point_in_time(clean_engine: Engine) -> None:
    repository = ScenarioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ")
    conditioned, early_paths = _run(ids, 0, regime=True)
    fallback, late_paths = _run(ids, 10, fallback_reason="regime state is 9 sessions old")
    other, other_paths = _run(ids, 5, calibration_config={"lookback_sessions": 100})
    assert conditioned.family_key == fallback.family_key != other.family_key
    # Saved newest first: insertion order must not matter.
    repository.save(fallback, _summaries(late_paths))
    repository.save(conditioned, _summaries(early_paths))
    repository.save(other, _summaries(other_paths))

    def latest(as_of: datetime) -> ScenarioRecord | None:
        return repository.latest_run(conditioned.family_key, as_of)

    instant = timedelta(microseconds=1)
    assert latest(conditioned.as_of - instant) is None
    for as_of, expected in (
        (conditioned.as_of, conditioned),
        (fallback.as_of - instant, conditioned),
        (fallback.as_of, fallback),
        (fallback.as_of + timedelta(days=99), fallback),
    ):
        found = latest(as_of)
        assert found is not None and found.scenario_key == expected.scenario_key
        assert found.fallback_reason == expected.fallback_reason
    assert repository.latest_run("f" * 64, fallback.as_of) is None


def test_runs_sharing_the_winning_cutoff_are_ambiguous(clean_engine: Engine) -> None:
    repository = ScenarioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY")
    record, scenarios = _run(ids)
    revised, revised_paths = _run(ids, input_hash="9" * 64)
    later, later_paths = _run(ids, 1)
    for item, paths in ((record, scenarios), (revised, revised_paths), (later, later_paths)):
        repository.save(item, _summaries(paths))
    with pytest.raises(ValueError, match="ambiguous"):
        repository.latest_run(record.family_key, record.as_of)
    found = repository.latest_run(record.family_key, later.as_of)
    assert found is not None and found.scenario_key == later.scenario_key


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"family_key": "nope"}, "family_key_format"),
        ({"paths_hash": "nope"}, "paths_hash_format"),
        ({"simulator_version": 0}, "version_positive"),
        ({"instrument_ids": []}, "instrument_ids_nonempty"),
        ({"n_steps": 0}, "simulation_ranges"),
        ({"n_paths": 51}, "antithetic_even"),
        ({"parameters": {}}, "parameters_kind"),
        ({"parameters": [1]}, "parameters_kind"),
        ({"calibration_config": [1]}, "calibration_object"),
        ({"fallback_reason": " "}, "fallback_regime_free"),
        ({"fallback_reason": "stale", "parameters": {"kind": "regime"}}, "fallback_regime_free"),
        ({"path_file": "../weights.npz"}, "path_file_name"),
    ],
)
def test_database_rejects_invalid_runs(
    clean_engine: Engine, values: dict[str, object], constraint: str
) -> None:
    record, scenarios = _run(_instruments(clean_engine, "SPY"))
    ScenarioRepository(clean_engine).save(record, _summaries(scenarios))
    with (
        pytest.raises(IntegrityError, match=f"ck_scenario_runs_{constraint}"),
        clean_engine.begin() as connection,
    ):
        connection.execute(update(scenario_runs).values(values))


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"mean": float("nan")}, "mean_range"),
        ({"mean": -1.5}, "mean_range"),
        ({"standard_deviation": -0.1}, "standard_deviation_range"),
        ({"standard_deviation": float("inf")}, "standard_deviation_range"),
        ({"quantile_levels": [], "quantile_values": []}, "quantiles_aligned"),
        ({"quantile_levels": [0.5]}, "quantiles_aligned"),
        ({"quantile_levels": [0.05, 0.5, 1.0]}, "quantile_levels_range"),
        ({"quantile_levels": [0.05, 0.5, float("nan")]}, "quantile_levels_range"),
        ({"quantile_levels": [0.05, 0.5, None]}, "quantile_levels_range"),
        ({"quantile_values": [0.0, 0.0, float("nan")]}, "quantile_values_range"),
        ({"quantile_values": [0.0, 0.0, float("inf")]}, "quantile_values_range"),
        ({"quantile_values": [-1.1, 0.0, 0.0]}, "quantile_values_range"),
        ({"quantile_values": [None, 0.0, 0.0]}, "quantile_values_range"),
    ],
)
def test_database_rejects_invalid_summaries(
    clean_engine: Engine, values: dict[str, object], constraint: str
) -> None:
    record, scenarios = _run(_instruments(clean_engine, "SPY"))
    ScenarioRepository(clean_engine).save(record, _summaries(scenarios))
    with (
        pytest.raises(IntegrityError, match=f"ck_scenario_summaries_{constraint}"),
        clean_engine.begin() as connection,
    ):
        connection.execute(update(scenario_summaries).values(values))


def test_referenced_runs_and_instruments_cannot_be_deleted(clean_engine: Engine) -> None:
    record, scenarios = _run(_instruments(clean_engine, "SPY"))
    ScenarioRepository(clean_engine).save(record, _summaries(scenarios))
    for table in (scenario_runs, instruments):
        with pytest.raises(IntegrityError), clean_engine.begin() as connection:
            connection.execute(table.delete())


def test_migration_downgrades_and_upgrades_and_matches_metadata(migrated_engine: Engine) -> None:
    configuration = Config("alembic.ini")
    try:
        command.downgrade(configuration, "20261224_06")
        remaining = set(inspect(migrated_engine).get_table_names())
        assert not TABLES & remaining
        assert {"forecast_models", "forecasts"} <= remaining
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
                    "AND conrelid IN ('scenario_runs'::regclass, 'scenario_summaries'::regclass)"
                )
            )
        )
    declared = {
        str(item.name)
        for table in (scenario_runs, scenario_summaries)
        for item in table.constraints
        if isinstance(item, CheckConstraint)
    }
    assert stored == declared
