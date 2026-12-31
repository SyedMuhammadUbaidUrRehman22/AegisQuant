"""Stage 7 risk decisions and kill switch events against PostgreSQL."""

from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import (
    CheckConstraint,
    Engine,
    NullPool,
    Table,
    create_engine,
    insert,
    inspect,
    select,
    text,
    update,
)
from sqlalchemy.exc import IntegrityError

from data_pipeline.schema.tables import metadata
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.contracts import RegimeStatus
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.tables import portfolio_runs
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.contracts import RiskMeasure
from risk_engine.evaluation import protocol
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.limits import judge
from risk_engine.persistence import RiskRepository, TradingStateRepository
from risk_engine.tables import (
    kill_switch_resets,
    kill_switch_trips,
    risk_checks,
    risk_decisions,
    risk_measures,
)
from tests.integration.test_stage5_scenarios import _count, _instruments
from tests.integration.test_stage6_portfolios import AS_OF
from tests.integration.test_stage6_portfolios import _record as _solve

SYMBOLS = ("SPY", "QQQ", "TLT")
SPREAD = dict.fromkeys(("SPY", "QQQ", "TLT", "IEF", "GLD"), 0.2)
# 1 / 30 and 1 / 24 have no exact decimal form, so every bit must survive.
PROPOSED = (
    RiskMeasure("scaled_historical", 1, 1 / 30, 1 / 24),
    RiskMeasure("historical", 1, 0.025, 0.04),
    RiskMeasure("parametric", 1, 0.02, 0.023),
    RiskMeasure("parametric", 21, 0.09, 0.1),
    RiskMeasure("monte_carlo", 1, 0.021, 0.024),
    RiskMeasure("monte_carlo", 21, 0.08, 0.09),
)
RISKIER = (RiskMeasure("scaled_historical", 1, 0.04, 0.05),)
SAFE = (RiskMeasure("scaled_historical", 1, 0.01, 0.013),)
SETTINGS = {"risk_engine": protocol.LIMITS.model_dump(), "refit_interval_sessions": 63}
STRATEGY = "b" * 64
TABLES = {
    table.name: table
    for table in (
        risk_decisions,
        risk_measures,
        risk_checks,
        kill_switch_trips,
        kill_switch_resets,
    )
}
pytestmark = pytest.mark.database


def _portfolio(engine: Engine) -> PortfolioRecord:
    """A stored Stage 6 portfolio of three ETFs, so one of them is far above 25%."""

    record = _solve(_instruments(engine, *SYMBOLS))
    PortfolioRepository(engine).save(record)
    return record


def _judge(portfolio: PortfolioRecord, **changes: Any) -> DecisionRecord:
    values: dict[str, Any] = {
        "weights": dict(zip(SYMBOLS, map(float, portfolio.target.weights), strict=True)),
        "proposed": PROPOSED,
        "held": RISKIER,
        "switch": KillSwitch(0.88),
        "regimes": portfolio.regimes,
        "data_changed": False,
    }
    values |= changes
    decision = judge(
        values.pop("weights"), **values, settings=protocol.LIMITS, refit_interval_sessions=63
    )
    return DecisionRecord(portfolio.portfolio_key, 1, SETTINGS, decision)


def _trip(day: int = 0, **changes: Any) -> TripRecord:
    values: dict[str, Any] = {
        "family_key": STRATEGY,
        "engine_version": 1,
        "trip": Trip(AS_OF + timedelta(days=day), 1 / 6),
        "max_drawdown": 0.15,
        "data_hash": "c" * 64,
    }
    return TripRecord(**(values | changes))


def _reset(trip: TripRecord, day: int, **changes: Any) -> ResetRecord:
    values = {"person": "A. Person", "reason": "Losses reviewed"} | changes
    return ResetRecord(trip, AS_OF + timedelta(days=day), **values)


def _save_reset(engine: Engine, record: ResetRecord) -> bool:
    """Store a reset without the conditions of a recovery, which have their own tests."""

    with TradingStateRepository(engine).locked() as locked:
        return locked.save_reset(record)


def _without_indexes(engine: Engine) -> Engine:
    """Rows then come back as they lie in the table. An index would sort them by chance."""

    options = "-c enable_indexscan=off -c enable_bitmapscan=off"
    return create_engine(engine.url, connect_args={"options": options}, poolclass=NullPool)


def _edit(engine: Engine, statement: Any) -> None:
    """Change stored rows as only the owner of the table can: with the trigger switched off."""

    table = statement.table.name
    with engine.begin() as connection:
        connection.execute(text(f"ALTER TABLE {table} DISABLE TRIGGER keep_rows"))
        connection.execute(statement)
        connection.execute(text(f"ALTER TABLE {table} ENABLE TRIGGER keep_rows"))


@pytest.mark.parametrize(
    ("changes", "outcome"),
    [
        ({}, "vetoed"),
        # A first portfolio without regimes: nothing is held, and two rules have nothing to measure.
        ({"held": (), "regimes": RegimeStatus()}, "vetoed"),
        ({"weights": SPREAD}, "accepted_reducing_risk"),
        ({"weights": SPREAD, "proposed": SAFE}, "accepted"),
    ],
)
def test_decision_round_trips_and_saving_it_again_adds_nothing(
    clean_engine: Engine, changes: dict[str, Any], outcome: str
) -> None:
    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    with pytest.raises(KeyError, match="has not been judged"):
        repository.load_decision(portfolio.portfolio_key)
    assert repository.is_accepted(portfolio.portfolio_key) is None
    record = _judge(portfolio, **changes)
    assert repository.save_decision(record) is True
    assert repository.save_decision(_judge(portfolio, **changes)) is False
    decision = record.decision
    assert _count(clean_engine, risk_decisions) == 1
    assert _count(clean_engine, risk_measures) == len(decision.proposed) + len(decision.held)
    assert _count(clean_engine, risk_checks) == 9

    loaded = repository.load_decision(portfolio.portfolio_key)
    assert loaded.decision_key == record.decision_key
    assert loaded.decision == decision  # Compares every number exactly.
    assert loaded.decision.outcome == outcome
    assert loaded.settings_json == record.settings_json
    assert repository.is_accepted(portfolio.portfolio_key) is (outcome != "vetoed")


def test_a_veto_can_be_read_with_its_limits_values_and_reasons(clean_engine: Engine) -> None:
    portfolio = _portfolio(clean_engine)
    record = _judge(portfolio, switch=KillSwitch(0.8, 1.0, Trip(AS_OF, 0.2)))
    RiskRepository(clean_engine).save_decision(record)
    columns = (risk_checks.c[name] for name in ("rule", "measured", "limit_value", "reason"))
    with clean_engine.connect() as connection:
        rows = connection.execute(
            select(*columns).where(risk_checks.c.result == "breached").order_by("position")
        ).all()
    largest = float(portfolio.target.weights.max())
    assert [tuple(row)[:3] for row in rows] == [
        ("value_at_risk", 1 / 30, 0.025),
        ("instrument_weight", largest, 0.25),
        ("kill_switch", pytest.approx(0.2), 0.15),
    ]
    assert rows[0].reason == "one-day VaR at 99% is 3.33%, limit 2.50%"
    assert rows[2].reason == "tripped on 2026-12-04 at a drawdown of 20.00% and not reset since"


def test_the_order_of_stored_rows_does_not_matter(clean_engine: Engine) -> None:
    """An updated row moves to the end of the table, even if nothing in it changed."""

    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    record = _judge(portfolio)
    repository.save_decision(record)
    checks, measures = risk_checks.c, risk_measures.c
    _edit(clean_engine, update(risk_checks).values(reason=checks.reason).where(checks.position < 3))
    _edit(clean_engine, update(risk_measures).values(var=measures.var).where(measures.var > 0.03))
    loaded = RiskRepository(_without_indexes(clean_engine)).load_decision(portfolio.portfolio_key)
    assert loaded.decision == record.decision


def test_a_decision_is_final(clean_engine: Engine) -> None:
    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    veto = _judge(portfolio)
    repository.save_decision(veto)
    with pytest.raises(ValueError, match="already judged as vetoed, and a decision is final"):
        repository.save_decision(_judge(portfolio, weights=SPREAD, proposed=SAFE))
    assert repository.load_decision(portfolio.portfolio_key).decision == veto.decision
    assert _count(clean_engine, risk_checks) == 9


def test_a_failed_save_leaves_nothing(clean_engine: Engine) -> None:
    repository = RiskRepository(clean_engine)
    unsaved = _solve(_instruments(clean_engine, *SYMBOLS))
    with pytest.raises(IntegrityError, match="fk_risk_decisions_portfolio_key_portfolio_runs"):
        repository.save_decision(_judge(unsaved))
    PortfolioRepository(clean_engine).save(unsaved)
    # The database refuses the last check, after everything else was inserted.
    decision = _judge(unsaved).decision
    checks = (*decision.checks[:-1], replace(decision.checks[-1], subject=" "))
    record = replace(_judge(unsaved), decision=replace(decision, checks=checks))
    with pytest.raises(IntegrityError, match="ck_risk_checks_subject_nonblank"):
        repository.save_decision(record)
    for table in (risk_decisions, risk_measures, risk_checks):
        assert _count(clean_engine, table) == 0


@pytest.mark.parametrize(
    ("table", "values"),
    [
        (risk_decisions, {"decision_key": "9" * 64}),
        (risk_decisions, {"engine_version": 2}),
        (risk_decisions, {"settings": SETTINGS | {"refit_interval_sessions": 64}}),
        (risk_decisions, {"outcome": "accepted"}),
        (risk_measures, {"holdings": "held"}),
        (risk_measures, {"method": "historical"}),
        (risk_measures, {"horizon_sessions": 2}),
        (risk_measures, {"var": 0.08}),
        (risk_measures, {"cvar": 0.11}),
        (risk_checks, {"position": 99}),
        (risk_checks, {"rule": "kill_switch"}),
        (risk_checks, {"subject": "QQQ"}),
        (risk_checks, {"result": "warning", "measured": 0.2}),
        (risk_checks, {"measured": 0.3}),
        (risk_checks, {"limit_value": 0.24}),
        (risk_checks, {"reason": "fine"}),
    ],
)
def test_edited_decisions_are_refused(
    clean_engine: Engine, table: Table, values: dict[str, Any]
) -> None:
    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    record = _judge(portfolio)
    repository.save_decision(record)
    edit = update(table).values(values)
    if table is risk_measures:
        edit = edit.where(table.c.method == "parametric", table.c.horizon_sessions == 21)
    if table is risk_checks:
        edit = edit.where(table.c.rule == "instrument_weight")
    _edit(clean_engine, edit)
    with pytest.raises(ValueError, match=r"does not match its identity|is invalid"):
        repository.load_decision(portfolio.portfolio_key)
    with pytest.raises(ValueError):  # Saving again must not hide the edit.
        repository.save_decision(record)


@pytest.mark.parametrize(
    "edit",
    [
        risk_measures.delete().where(risk_measures.c.method == "historical"),
        risk_measures.delete().where(risk_measures.c.holdings == "held"),
        risk_checks.delete().where(risk_checks.c.rule == "instrument_weight"),
        risk_checks.delete().where(risk_checks.c.subject == "bond"),
        insert(risk_measures).from_select(
            ["portfolio_key", "holdings", "method", "horizon_sessions", "var", "cvar"],
            select(
                risk_measures.c.portfolio_key,
                risk_measures.c.holdings,
                risk_measures.c.method,
                risk_measures.c.horizon_sessions + 1,
                risk_measures.c.var,
                risk_measures.c.cvar,
            ),
        ),
    ],
)
def test_removed_or_added_rows_are_noticed(clean_engine: Engine, edit: Any) -> None:
    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    repository.save_decision(_judge(portfolio))
    _edit(clean_engine, edit)
    with pytest.raises(ValueError, match=r"does not match its identity|is invalid"):
        repository.load_decision(portfolio.portfolio_key)


def test_trips_and_resets_alternate(clean_engine: Engine) -> None:
    repository = RiskRepository(clean_engine)
    first, second = _trip(0), _trip(20)
    reset = _reset(first, 7)
    assert repository.latest_event(STRATEGY, AS_OF) is None
    assert repository.save_trip(first) is True
    assert repository.save_trip(_trip(0)) is False
    for other in (_trip(-1), _trip(1), _trip(0, data_hash="d" * 64)):
        with pytest.raises(ValueError, match="already tripped on 2026-12-04 and is not reset"):
            repository.save_trip(other)

    assert _save_reset(clean_engine, reset) is True
    assert _save_reset(clean_engine, _reset(first, 7)) is False
    with pytest.raises(ValueError, match=r"trip of 2026-12-04 was already reset by A\. Person"):
        _save_reset(clean_engine, _reset(first, 7, person="B. Person"))
    for day in (-1, 7):
        with pytest.raises(ValueError, match="was reset on 2026-12-11, so a trip on"):
            repository.save_trip(_trip(day))
    assert repository.save_trip(first) is False
    assert repository.save_trip(second) is True
    assert _count(clean_engine, kill_switch_trips) == 2
    assert _count(clean_engine, kill_switch_resets) == 1

    # Each close knows only what had happened by then.
    instant = timedelta(microseconds=1)
    for as_of, expected in (
        (first.session - instant, None),
        (first.session, first),
        (reset.session - instant, first),
        (reset.session, reset),
        (second.session - instant, reset),
        (second.session, second),
        (second.session + timedelta(days=99), second),
    ):
        assert repository.latest_event(STRATEGY, as_of) == expected


def test_strategies_have_separate_switches(clean_engine: Engine) -> None:
    repository, other = RiskRepository(clean_engine), "d" * 64
    trip = _trip()
    repository.save_trip(trip)
    assert repository.latest_event(other, AS_OF) is None
    assert repository.save_trip(_trip(family_key=other)) is True
    _save_reset(clean_engine, _reset(trip, 0))
    assert repository.latest_event(STRATEGY, AS_OF) == _reset(trip, 0)
    assert repository.latest_event(other, AS_OF) == _trip(family_key=other)


def test_the_trips_of_all_strategies_are_open_until_they_are_reset(clean_engine: Engine) -> None:
    repository = RiskRepository(_without_indexes(clean_engine))
    trips = tuple(_trip(day, family_key=str(day) * 64) for day in range(6))
    assert repository.open_trips(AS_OF + timedelta(days=9)) == ()
    # So many trips in the wrong order do not come back in the right one by chance.
    for trip in reversed(trips):
        repository.save_trip(trip)
    for day in range(-1, 6):
        assert repository.open_trips(AS_OF + timedelta(days=day)) == trips[: day + 1]
    _save_reset(clean_engine, _reset(trips[5], 6))
    _save_reset(clean_engine, _reset(trips[0], 8))
    for day, still_open in ((5, trips), (6, trips[:5]), (7, trips[:5]), (8, trips[1:5])):
        assert repository.open_trips(AS_OF + timedelta(days=day)) == still_open


def test_a_reset_needs_a_stored_trip(clean_engine: Engine) -> None:
    with pytest.raises(IntegrityError, match="fk_kill_switch_resets_trip_key"):
        _save_reset(clean_engine, _reset(_trip(), 1))


def test_an_open_trip_blocks_even_if_a_later_one_was_reset(clean_engine: Engine) -> None:
    """Two runs at the same moment could get past the checks in ``save_trip``."""

    repository, late = RiskRepository(clean_engine), _trip(5)
    repository.save_trip(late)
    _save_reset(clean_engine, _reset(late, 6))
    early = _trip(1)
    values = {"trip_key": early.trip_key, "session": early.session}
    copied = ["family_key", "engine_version", "drawdown", "max_drawdown", "data_hash"]
    with clean_engine.begin() as connection:
        row = connection.execute(select(*(kill_switch_trips.c[name] for name in copied))).one()
        connection.execute(insert(kill_switch_trips).values(**values, **row._mapping))
    assert repository.latest_event(STRATEGY, AS_OF + timedelta(days=9)) == early
    _save_reset(clean_engine, _reset(early, 8))
    # The early trip was stored last, but the latest event is still the later one.
    repository = RiskRepository(_without_indexes(clean_engine))
    assert repository.latest_event(STRATEGY, AS_OF + timedelta(days=9)) == _reset(late, 6)


@pytest.mark.parametrize(
    ("table", "values"),
    [
        (kill_switch_trips, {"trip_key": "9" * 64}),
        (kill_switch_trips, {"engine_version": 2}),
        (kill_switch_trips, {"session": AS_OF - timedelta(days=1)}),
        (kill_switch_trips, {"drawdown": 0.17}),
        (kill_switch_trips, {"max_drawdown": 0.16}),
        (kill_switch_trips, {"data_hash": "9" * 64}),
        (kill_switch_resets, {"reset_key": "9" * 64}),
        (kill_switch_resets, {"session": AS_OF + timedelta(days=6)}),
        (kill_switch_resets, {"session": AS_OF - timedelta(days=1)}),
        (kill_switch_resets, {"person": "B. Person"}),
        (kill_switch_resets, {"reason": "None"}),
    ],
)
def test_edited_events_are_refused(
    clean_engine: Engine, table: Table, values: dict[str, Any]
) -> None:
    repository, trip = RiskRepository(clean_engine), _trip()
    repository.save_trip(trip)
    if table is kill_switch_resets:  # A reset would notice an edited trip, so test it without one.
        _save_reset(clean_engine, _reset(trip, 7))
    _edit(clean_engine, update(table).values(values))
    with pytest.raises(ValueError, match=r"does not match its identity|is invalid"):
        repository.latest_event(STRATEGY, AS_OF + timedelta(days=9))


@pytest.mark.parametrize(
    ("table", "values", "constraint"),
    [
        (risk_decisions, {"decision_key": "nope"}, "decision_key_format"),
        (risk_decisions, {"engine_version": 0}, "version_positive"),
        (risk_decisions, {"settings": [1]}, "settings_object"),
        (risk_decisions, {"outcome": "allowed"}, "outcome_known"),
        (risk_measures, {"holdings": "other"}, "holdings_known"),
        (risk_measures, {"method": "guess"}, "method_known"),
        (risk_measures, {"horizon_sessions": 0}, "horizon_positive"),
        (risk_measures, {"var": -1.0}, "loss_range"),
        (risk_measures, {"cvar": 3.0}, "loss_range"),
        (risk_measures, {"cvar": float("nan")}, "loss_range"),
        (risk_measures, {"cvar": 0.001}, "cvar_not_below_var"),
        (risk_checks, {"position": -1}, "position_nonnegative"),
        (risk_checks, {"rule": "luck"}, "rule_known"),
        (risk_checks, {"result": "ignored", "measured": 0.1}, "result_known"),
        (risk_checks, {"subject": " "}, "subject_nonblank"),
        (risk_checks, {"reason": " "}, "reason_nonblank"),
        (risk_checks, {"measured": None}, "measured_present"),
        (risk_checks, {"measured": float("inf")}, "measured_finite"),
        (risk_checks, {"measured": float("nan")}, "measured_finite"),
        (risk_checks, {"limit_value": float("inf")}, "limit_finite"),
        (risk_checks, {"limit_value": float("nan")}, "limit_finite"),
        (risk_checks, {"result": "warning"}, "breach_recorded"),
        (kill_switch_trips, {"trip_key": "nope"}, "trip_key_format"),
        (kill_switch_trips, {"family_key": "nope"}, "family_key_format"),
        (kill_switch_trips, {"data_hash": "nope"}, "data_hash_format"),
        (kill_switch_trips, {"engine_version": 0}, "version_positive"),
        (kill_switch_trips, {"drawdown": 0.15}, "drawdown_above_limit"),
        (kill_switch_trips, {"drawdown": 1.5}, "drawdown_above_limit"),
        (kill_switch_trips, {"drawdown": float("nan")}, "drawdown_above_limit"),
        (kill_switch_trips, {"max_drawdown": 0.0}, "drawdown_above_limit"),
        (kill_switch_resets, {"reset_key": "nope"}, "reset_key_format"),
        (kill_switch_resets, {"person": " "}, "person_nonblank"),
        (kill_switch_resets, {"reason": " "}, "reason_nonblank"),
    ],
)
def test_database_rejects_invalid_rows(
    clean_engine: Engine, table: Table, values: dict[str, Any], constraint: str
) -> None:
    repository = RiskRepository(clean_engine)
    repository.save_decision(_judge(_portfolio(clean_engine), held=(), proposed=PROPOSED[:1]))
    repository.save_trip(_trip())
    if table is not kill_switch_trips:  # A trip with a reset cannot change its key at all.
        _save_reset(clean_engine, _reset(_trip(), 7))
    edit = update(table).values(values)
    if table is risk_checks:
        edit = edit.where(table.c.rule == "instrument_weight")
    with pytest.raises(IntegrityError, match=f"ck_{table.name}_{constraint}"):
        _edit(clean_engine, edit)


def test_a_strategy_trips_once_per_close(clean_engine: Engine) -> None:
    repository = RiskRepository(clean_engine)
    repository.save_trip(_trip(0, family_key="d" * 64))
    repository.save_trip(_trip(0))
    with pytest.raises(IntegrityError, match="uq_kill_switch_trips_family_key_session"):
        _edit(clean_engine, update(kill_switch_trips).values(family_key=STRATEGY))


def test_what_was_judged_or_reset_cannot_be_deleted(clean_engine: Engine) -> None:
    repository = RiskRepository(clean_engine)
    repository.save_decision(_judge(_portfolio(clean_engine)))
    repository.save_trip(_trip())
    _save_reset(clean_engine, _reset(_trip(), 7))
    with pytest.raises(IntegrityError), clean_engine.begin() as connection:
        connection.execute(portfolio_runs.delete())
    # The foreign keys refuse it even without the trigger.
    for table in (risk_decisions, kill_switch_trips):
        with pytest.raises(IntegrityError, match="violates foreign key constraint"):
            _edit(clean_engine, table.delete())


@pytest.mark.parametrize("table", TABLES.values(), ids=TABLES)
def test_no_row_can_be_changed_or_deleted(clean_engine: Engine, table: Table) -> None:
    repository = RiskRepository(clean_engine)
    repository.save_decision(_judge(_portfolio(clean_engine)))
    repository.save_trip(_trip())
    _save_reset(clean_engine, _reset(_trip(), 7))
    stored = _count(clean_engine, table)
    assert stored > 0
    for statement in (update(table).values(created_at=AS_OF), table.delete()):
        with (
            pytest.raises(IntegrityError, match=f"rows of {table.name} are only added"),
            clean_engine.begin() as connection,
        ):
            connection.execute(statement)
    assert _count(clean_engine, table) == stored


def test_the_rule_on_changed_data_survives_a_downgrade(clean_engine: Engine) -> None:
    """Code from before revision 10 can still read the decision, but not store such a check."""

    repository, portfolio = RiskRepository(clean_engine), _portfolio(clean_engine)
    record = _judge(portfolio, data_changed=True)
    repository.save_decision(record)
    configuration = Config("alembic.ini")
    try:
        command.downgrade(configuration, "20261228_09")
        assert repository.load_decision(portfolio.portfolio_key).decision == record.decision
        with (
            pytest.raises(IntegrityError, match="ck_risk_checks_rule_known"),
            clean_engine.begin() as connection,
        ):
            connection.execute(update(risk_checks).values(rule="input_data"))
    finally:
        command.upgrade(configuration, "head")
    assert repository.load_decision(portfolio.portfolio_key).decision == record.decision


def test_migration_downgrades_and_upgrades_and_matches_metadata(migrated_engine: Engine) -> None:
    configuration = Config("alembic.ini")
    try:
        command.downgrade(configuration, "20261228_08")
        remaining = set(inspect(migrated_engine).get_table_names())
        assert not TABLES.keys() & remaining
        assert {"portfolio_runs", "portfolio_weights"} <= remaining
    finally:
        command.upgrade(configuration, "head")
    assert set(inspect(migrated_engine).get_table_names()) >= TABLES.keys()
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
                    "SELECT conname FROM pg_constraint JOIN pg_class ON pg_class.oid = conrelid "
                    "WHERE contype = 'c' AND relname = ANY(:names)"
                ),
                {"names": list(TABLES)},
            )
        )
    declared = {
        str(item.name)
        for table in TABLES.values()
        for item in table.constraints
        if isinstance(item, CheckConstraint)
    }
    assert stored == declared
