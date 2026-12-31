"""SQLAlchemy metadata for risk decisions, kill switch events and the trading state."""

from typing import get_args

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)

from data_pipeline.schema.tables import metadata
from portfolio_optimization.tables import portfolio_runs
from risk_engine.contracts import Method, Outcome, Result, Rule
from risk_engine.trading_state import BY_A_PERSON, Cause, State


def one_of(column: str, names: tuple[str, ...]) -> str:
    """Only names of the contract are allowed. Adding one there needs a new migration."""

    return f"{column} IN ({', '.join(repr(name) for name in names)})"


risk_decisions = Table(
    "risk_decisions",
    metadata,
    # The portfolio is the primary key, so it can be judged only once.
    Column(
        "portfolio_key",
        String(64),
        ForeignKey(portfolio_runs.c.portfolio_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("decision_key", String(64), nullable=False),
    Column("engine_version", Integer, nullable=False),
    # JSON, not JSONB: JSONB rewrites numbers, which would break recomputing the identity.
    Column("settings", JSON, nullable=False),
    Column("outcome", String(32), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("decision_key ~ '^[0-9a-f]{64}$'", name="decision_key_format"),
    CheckConstraint("engine_version > 0", name="version_positive"),
    CheckConstraint("json_typeof(settings) = 'object'", name="settings_object"),
    CheckConstraint(one_of("outcome", get_args(Outcome)), name="outcome_known"),
)

risk_measures = Table(
    "risk_measures",
    metadata,
    Column(
        "portfolio_key",
        String(64),
        ForeignKey(risk_decisions.c.portfolio_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("holdings", String(16), primary_key=True),
    Column("method", String(32), primary_key=True),
    Column("horizon_sessions", Integer, primary_key=True),
    Column("var", Float(precision=53), nullable=False),
    Column("cvar", Float(precision=53), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("holdings IN ('proposed', 'held')", name="holdings_known"),
    CheckConstraint(one_of("method", get_args(Method)), name="method_known"),
    CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
    # PostgreSQL orders NaN above every number, so the upper bounds also reject NaN.
    CheckConstraint("var > -1 AND var < 1 AND cvar > -1 AND cvar < 1", name="loss_range"),
    CheckConstraint("cvar >= var - 1e-12", name="cvar_not_below_var"),
)

risk_checks = Table(
    "risk_checks",
    metadata,
    Column(
        "portfolio_key",
        String(64),
        ForeignKey(risk_decisions.c.portfolio_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("position", Integer, primary_key=True),
    Column("rule", String(32), nullable=False),
    Column("subject", Text, nullable=True),
    Column("result", String(16), nullable=False),
    Column("measured", Float(precision=53), nullable=True),
    Column("limit_value", Float(precision=53), nullable=False),
    Column("reason", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("position >= 0", name="position_nonnegative"),
    CheckConstraint(one_of("rule", get_args(Rule)), name="rule_known"),
    CheckConstraint(one_of("result", get_args(Result)), name="result_known"),
    CheckConstraint("length(btrim(subject)) > 0", name="subject_nonblank"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
    CheckConstraint(
        "measured IS NOT NULL OR rule IN ('regime_signal', 'regime_model')", name="measured_present"
    ),
    CheckConstraint("measured > '-Infinity' AND measured < 'Infinity'", name="measured_finite"),
    CheckConstraint("limit_value > '-Infinity' AND limit_value < 'Infinity'", name="limit_finite"),
    CheckConstraint(
        "result = 'breached' OR measured <= limit_value + 1e-12", name="breach_recorded"
    ),
)

kill_switch_trips = Table(
    "kill_switch_trips",
    metadata,
    Column("trip_key", String(64), primary_key=True),
    # The strategy, as in portfolio_runs. It is not unique there, so it cannot be a foreign key.
    Column("family_key", String(64), nullable=False),
    Column("engine_version", Integer, nullable=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("drawdown", Float(precision=53), nullable=False),
    Column("max_drawdown", Float(precision=53), nullable=False),
    Column("data_hash", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("family_key", "session"),
    CheckConstraint("trip_key ~ '^[0-9a-f]{64}$'", name="trip_key_format"),
    CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
    CheckConstraint("data_hash ~ '^[0-9a-f]{64}$'", name="data_hash_format"),
    CheckConstraint("engine_version > 0", name="version_positive"),
    CheckConstraint(
        "max_drawdown > 0 AND drawdown > max_drawdown AND drawdown <= 1",
        name="drawdown_above_limit",
    ),
)

kill_switch_resets = Table(
    "kill_switch_resets",
    metadata,
    # The trip is the primary key, so it can be reset only once.
    Column(
        "trip_key",
        String(64),
        ForeignKey(kill_switch_trips.c.trip_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("reset_key", String(64), nullable=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("person", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("reset_key ~ '^[0-9a-f]{64}$'", name="reset_key_format"),
    CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
)

trading_state_events = Table(
    "trading_state_events",
    metadata,
    # A trigger demands the next position and a change that TRANSITIONS allows.
    Column("position", Integer, primary_key=True, autoincrement=False),
    Column("state", String(16), nullable=False),
    Column("cause", String(32), nullable=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("reason", Text, nullable=False),
    Column("person", Text, nullable=True),
    Column(
        "trip_key",
        String(64),
        ForeignKey(kill_switch_trips.c.trip_key, ondelete="RESTRICT"),
        nullable=True,
    ),
    Column("event_key", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("position >= 0", name="position_nonnegative"),
    CheckConstraint(one_of("state", get_args(State)), name="state_known"),
    CheckConstraint(one_of("cause", get_args(Cause)), name="cause_known"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
    CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
    CheckConstraint(
        f"person IS NOT NULL OR NOT ({one_of('cause', tuple(sorted(BY_A_PERSON)))})",
        name="person_present",
    ),
    CheckConstraint("cause <> 'kill_switch' OR trip_key IS NOT NULL", name="trip_present"),
    CheckConstraint("event_key ~ '^[0-9a-f]{64}$'", name="event_key_format"),
)
