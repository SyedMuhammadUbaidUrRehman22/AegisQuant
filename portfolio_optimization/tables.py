"""SQLAlchemy metadata for Stage 6 portfolio runs and their weights."""

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY

from data_pipeline.schema.tables import metadata

portfolio_runs = Table(
    "portfolio_runs",
    metadata,
    Column("portfolio_key", String(64), primary_key=True),
    Column("family_key", String(64), nullable=False),
    Column("optimizer_name", String(64), nullable=False),
    Column("optimizer_version", Integer, nullable=False),
    Column("instrument_ids", ARRAY(BigInteger), nullable=False),
    # JSON, not JSONB: JSONB rewrites numbers, which would break recomputing the identity.
    Column("problem", JSON, nullable=False),
    Column("settings", JSON, nullable=False),
    Column("calibration_config", JSON, nullable=False),
    Column("input_hash", String(64), nullable=False),
    Column("as_of", DateTime(timezone=True), nullable=False),
    Column("risk_estimate", String(16), nullable=False),
    Column("fallback_reason", Text, nullable=True),
    Column("regime_signal_age_sessions", Integer, nullable=True),
    Column("regime_model_age_sessions", Integer, nullable=True),
    # Rounding left over by the solver, not a cash position. Stage 8 must not trade it.
    Column("cash_weight", Float(precision=53), nullable=False),
    Column("turnover", Float(precision=53), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("portfolio_key ~ '^[0-9a-f]{64}$'", name="portfolio_key_format"),
    CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
    CheckConstraint("input_hash ~ '^[0-9a-f]{64}$'", name="input_hash_format"),
    CheckConstraint("length(optimizer_name) > 0", name="optimizer_name_nonempty"),
    CheckConstraint("optimizer_version > 0", name="version_positive"),
    CheckConstraint(
        "cardinality(instrument_ids) > 0 AND array_position(instrument_ids, NULL) IS NULL",
        name="instrument_ids_nonempty",
    ),
    CheckConstraint(
        "json_typeof(problem) = 'object' AND json_typeof(settings) = 'object' "
        "AND json_typeof(calibration_config) = 'object'",
        name="json_objects",
    ),
    CheckConstraint("length(btrim(fallback_reason)) > 0", name="fallback_reason_nonblank"),
    # IS NULL tests come first, because a CHECK accepts an expression that is null.
    CheckConstraint(
        "(regime_signal_age_sessions IS NULL) = (regime_model_age_sessions IS NULL) "
        "AND (regime_signal_age_sessions IS NULL OR (regime_signal_age_sessions >= 0 "
        "AND regime_model_age_sessions > regime_signal_age_sessions))",
        name="regime_ages",
    ),
    CheckConstraint(
        "fallback_reason IS NOT NULL OR coalesce(regime_signal_age_sessions, 0) = 0",
        name="old_signal_explained",
    ),
    CheckConstraint(
        "risk_estimate = 'normal' OR (risk_estimate = 'regime' "
        "AND fallback_reason IS NULL AND regime_signal_age_sessions IS NOT NULL)",
        name="risk_estimate_known",
    ),
    CheckConstraint("cash_weight >= 0 AND cash_weight <= 0.000001", name="cash_weight_range"),
    CheckConstraint("turnover >= 0 AND turnover <= 1", name="turnover_range"),
)

Index("ix_portfolio_runs_family_as_of", portfolio_runs.c.family_key, portfolio_runs.c.as_of)

portfolio_weights = Table(
    "portfolio_weights",
    metadata,
    Column(
        "portfolio_key",
        String(64),
        ForeignKey("portfolio_runs.portfolio_key", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey("instruments.instrument_id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("weight", Float(precision=53), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # PostgreSQL orders NaN above every number, so the upper bound also rejects NaN.
    CheckConstraint("weight >= 0 AND weight <= 1", name="weight_range"),
)

Index("ix_portfolio_weights_instrument", portfolio_weights.c.instrument_id)
