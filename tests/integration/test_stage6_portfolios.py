"""Stage 6 portfolio persistence against PostgreSQL."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import CheckConstraint, Engine, inspect, text, update
from sqlalchemy.exc import IntegrityError

from data_pipeline.schema.tables import instruments, metadata
from portfolio_optimization.artifacts import PortfolioRecord, problem_json
from portfolio_optimization.contracts import FloatArray, PortfolioProblem, RegimeStatus
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.tables import portfolio_runs, portfolio_weights
from tests.integration.test_stage5_scenarios import _count, _instruments

AS_OF = datetime(2026, 12, 4, 21, tzinfo=UTC)
TABLES = {"portfolio_runs", "portfolio_weights"}
pytestmark = pytest.mark.database


def _record(
    ids: tuple[int, ...], day: int = 0, *, previous: FloatArray | None = None, **changes: Any
) -> PortfolioRecord:
    """A real solve; every day has other data."""

    rng = np.random.default_rng(day)
    root = rng.normal(0, 0.03, (len(ids), len(ids) + 2))
    problem = PortfolioProblem(
        instrument_ids=ids,
        expected_returns=rng.normal(0.005, 0.002, len(ids)),
        covariance=root @ root.T,
        risk_aversion=5.0,
        max_weight=0.6,
        cost_per_side=0.0005,
        previous_weights=previous,
    )
    values: dict[str, Any] = {
        "optimizer_name": "mean_variance",
        "optimizer_version": 1,
        "problem": problem,
        "target": optimize_mean_variance(problem),
        "regimes": RegimeStatus(None, 0, 17, "regime"),
        # 1e16 would come back as an integer, and so hash differently, from a JSONB column.
        "settings": {"risk_aversion": 5.0, "big": 1e16},
        "calibration_config": {"lookback_sessions": 1260},
        "input_hash": f"{day:064x}",
        "as_of": AS_OF + timedelta(days=day),
    }
    return PortfolioRecord(**(values | changes))


@pytest.mark.parametrize("previous", [None, np.array([0.2, 0.5, 0.3]), np.array([0.2, 0.4, 0.1])])
def test_portfolio_round_trips_and_saving_it_again_adds_nothing(
    clean_engine: Engine, previous: FloatArray | None
) -> None:
    repository = PortfolioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ", "TLT")[::-1]
    record = _record(ids, previous=previous)
    assert repository.save(record) is True
    assert repository.save(_record(ids, previous=previous)) is False
    assert (_count(clean_engine, portfolio_runs), _count(clean_engine, portfolio_weights)) == (1, 3)

    loaded = repository.load(record.portfolio_key)
    assert loaded.portfolio_key == record.portfolio_key
    assert loaded.target.instrument_ids == ids
    assert loaded.target.weights.tobytes() == record.target.weights.tobytes()
    assert (loaded.target.cash_weight, loaded.target.turnover) == (
        record.target.cash_weight,
        record.target.turnover,
    )
    assert problem_json(loaded.problem) == problem_json(record.problem)
    assert loaded.regimes == record.regimes
    assert loaded.as_of == record.as_of
    with pytest.raises(KeyError):
        repository.load("f" * 64)


def test_failed_save_leaves_neither_run_nor_weights(clean_engine: Engine) -> None:
    ids = (*_instruments(clean_engine, "SPY", "QQQ"), 999)
    with pytest.raises(IntegrityError):
        PortfolioRepository(clean_engine).save(_record(ids))
    assert _count(clean_engine, portfolio_runs) == 0
    assert _count(clean_engine, portfolio_weights) == 0


def test_other_weights_under_the_same_key_are_rejected(clean_engine: Engine) -> None:
    repository = PortfolioRepository(clean_engine)
    record = _record(_instruments(clean_engine, "SPY", "QQQ", "TLT"))
    repository.save(record)
    # Still within rounding of the best weights, as after a solver upgrade.
    first, second = np.argsort(-record.target.weights)[:2]
    weights = record.target.weights.copy()
    weights[first], weights[second] = weights[first] - 1e-10, weights[second] + 1e-10
    changed = replace(record, target=replace(record.target, weights=weights))
    assert changed.portfolio_key == record.portfolio_key
    with pytest.raises(ValueError, match="different weights"):
        repository.save(changed)
    stored = repository.load(record.portfolio_key).target.weights
    assert stored.tobytes() == record.target.weights.tobytes()


@pytest.mark.parametrize(
    "values",
    [
        {"family_key": "9" * 64},
        {"optimizer_version": 2},
        {"settings": {"risk_aversion": 6.0}},
        {"calibration_config": {"lookback_sessions": 1}},
        {"problem": {}},
        {"input_hash": "9" * 64},
        {"as_of": AS_OF + timedelta(days=1)},
        {"risk_estimate": "normal"},
        {"regime_model_age_sessions": 16},
        {"risk_estimate": "normal", "fallback_reason": "stale", "regime_signal_age_sessions": 3},
        {"cash_weight": 5e-7},
        {"turnover": 0.5},
    ],
)
def test_load_detects_edited_runs(clean_engine: Engine, values: dict[str, Any]) -> None:
    repository = PortfolioRepository(clean_engine)
    record = _record(_instruments(clean_engine, "SPY", "QQQ", "TLT"))
    repository.save(record)
    with clean_engine.begin() as connection:
        connection.execute(update(portfolio_runs).values(values))
    with pytest.raises(ValueError, match=r"does not match its identity|is invalid"):
        repository.load(record.portfolio_key)


def test_load_detects_edited_weights(clean_engine: Engine) -> None:
    repository = PortfolioRepository(clean_engine)
    *ids, other = _instruments(clean_engine, "SPY", "QQQ", "TLT")
    record = _record((*ids, other))
    table, key = portfolio_weights, record.portfolio_key
    for edit, message in (
        (update(table).values(weight=1 / 3), "could be better"),
        (table.delete().where(table.c.instrument_id == other), "do not cover"),
    ):
        repository.save(record)
        with clean_engine.begin() as connection:
            connection.execute(edit)
        with pytest.raises(ValueError, match=message):
            repository.load(key)
        with pytest.raises(ValueError, match=message):  # Saving again must not hide the edit.
            repository.save(record)
        with clean_engine.begin() as connection:
            connection.execute(table.delete())
            connection.execute(portfolio_runs.delete())


def test_latest_run_is_point_in_time(clean_engine: Engine) -> None:
    repository = PortfolioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ", "TLT")
    early = _record(ids, 0)
    late = _record(ids, 10, regimes=RegimeStatus("stale: 3 sessions", 3, 17))
    other = _record(ids, 5, settings={"risk_aversion": 4.0})
    assert early.family_key == late.family_key != other.family_key
    for record in (late, early, other):  # Insertion order must not matter.
        repository.save(record)

    instant = timedelta(microseconds=1)
    assert repository.latest_run(early.family_key, early.as_of - instant) is None
    for as_of, expected in (
        (early.as_of, early),
        (late.as_of - instant, early),
        (late.as_of, late),
        (late.as_of + timedelta(days=99), late),
    ):
        found = repository.latest_run(early.family_key, as_of)
        assert found is not None and found.portfolio_key == expected.portfolio_key
        assert found.regimes == expected.regimes
    assert repository.latest_run("f" * 64, late.as_of) is None


def test_runs_sharing_the_winning_cutoff_are_ambiguous(clean_engine: Engine) -> None:
    repository = PortfolioRepository(clean_engine)
    ids = _instruments(clean_engine, "SPY", "QQQ", "TLT")
    record, revised, later = _record(ids), _record(ids, input_hash="9" * 64), _record(ids, 1)
    for item in (record, revised, later):
        repository.save(item)
    with pytest.raises(ValueError, match="ambiguous"):
        repository.latest_run(record.family_key, record.as_of)
    found = repository.latest_run(record.family_key, later.as_of)
    assert found is not None and found.portfolio_key == later.portfolio_key


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"family_key": "nope"}, "family_key_format"),
        ({"input_hash": "nope"}, "input_hash_format"),
        ({"optimizer_name": ""}, "optimizer_name_nonempty"),
        ({"optimizer_version": 0}, "version_positive"),
        ({"instrument_ids": []}, "instrument_ids_nonempty"),
        ({"instrument_ids": [1, None]}, "instrument_ids_nonempty"),
        ({"problem": [1]}, "json_objects"),
        ({"settings": [1]}, "json_objects"),
        ({"calibration_config": [1]}, "json_objects"),
        ({"fallback_reason": " ", "risk_estimate": "normal"}, "fallback_reason_nonblank"),
        ({"regime_model_age_sessions": None}, "regime_ages"),
        (
            {
                "regime_signal_age_sessions": -1,
                "fallback_reason": "stale",
                "risk_estimate": "normal",
            },
            "regime_ages",
        ),
        ({"regime_model_age_sessions": 0}, "regime_ages"),
        ({"regime_signal_age_sessions": 3}, "old_signal_explained"),
        ({"risk_estimate": "ewma"}, "risk_estimate_known"),
        ({"fallback_reason": "stale"}, "risk_estimate_known"),
        (
            {"regime_signal_age_sessions": None, "regime_model_age_sessions": None},
            "risk_estimate_known",
        ),
        ({"cash_weight": -1e-9}, "cash_weight_range"),
        ({"cash_weight": 2e-6}, "cash_weight_range"),
        ({"cash_weight": float("nan")}, "cash_weight_range"),
        ({"turnover": 1.1}, "turnover_range"),
        ({"turnover": float("nan")}, "turnover_range"),
    ],
)
def test_database_rejects_invalid_runs(
    clean_engine: Engine, values: dict[str, Any], constraint: str
) -> None:
    PortfolioRepository(clean_engine).save(_record(_instruments(clean_engine, "SPY", "QQQ")))
    with (
        pytest.raises(IntegrityError, match=f"ck_portfolio_runs_{constraint}"),
        clean_engine.begin() as connection,
    ):
        connection.execute(update(portfolio_runs).values(values))


@pytest.mark.parametrize("weight", [-1e-9, 1.1, float("nan")])
def test_database_rejects_invalid_weights(clean_engine: Engine, weight: float) -> None:
    PortfolioRepository(clean_engine).save(_record(_instruments(clean_engine, "SPY", "QQQ")))
    with (
        pytest.raises(IntegrityError, match="ck_portfolio_weights_weight_range"),
        clean_engine.begin() as connection,
    ):
        connection.execute(update(portfolio_weights).values(weight=weight))


def test_referenced_runs_and_instruments_cannot_be_deleted(clean_engine: Engine) -> None:
    PortfolioRepository(clean_engine).save(_record(_instruments(clean_engine, "SPY", "QQQ")))
    for table in (portfolio_runs, instruments):
        with pytest.raises(IntegrityError), clean_engine.begin() as connection:
            connection.execute(table.delete())


def test_migration_downgrades_and_upgrades_and_matches_metadata(migrated_engine: Engine) -> None:
    configuration = Config("alembic.ini")
    try:
        command.downgrade(configuration, "20261224_07")
        remaining = set(inspect(migrated_engine).get_table_names())
        assert not TABLES & remaining
        assert {"scenario_runs", "scenario_summaries"} <= remaining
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
                    "AND conrelid IN ('portfolio_runs'::regclass, 'portfolio_weights'::regclass)"
                )
            )
        )
    declared = {
        str(item.name)
        for table in (portfolio_runs, portfolio_weights)
        for item in table.constraints
        if isinstance(item, CheckConstraint)
    }
    assert stored == declared
