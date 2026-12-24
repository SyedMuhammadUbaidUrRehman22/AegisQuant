"""SQLAlchemy metadata for versioned Stage 4 forecast models and their forecasts."""

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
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
from sqlalchemy.dialects.postgresql import JSONB

from data_pipeline.schema.tables import metadata
from representation_learning.artifacts import CHECKPOINT_PATH_PATTERN

forecast_models = Table(
    "forecast_models",
    metadata,
    Column("model_key", String(64), primary_key=True),
    Column("model_name", String(64), nullable=False),
    Column("model_version", Integer, nullable=False),
    Column("target_name", String(64), nullable=False),
    Column("horizon_sessions", Integer, nullable=False),
    Column("feature_identities", JSONB, nullable=False),
    Column("feature_set_hash", String(64), nullable=False),
    # JSON, not JSONB: JSONB rewrites numbers (1e+16 becomes an integer), which would break
    # recomputing config_hash from the stored value.
    Column("config", JSON, nullable=False),
    Column("config_hash", String(64), nullable=False),
    Column("dataset_hash", String(64), nullable=False),
    Column("trained_from", DateTime(timezone=True), nullable=False),
    Column("trained_through", DateTime(timezone=True), nullable=False),
    Column("fold_metrics", JSONB, nullable=False),
    Column("promoted", Boolean, nullable=False),
    Column("promotion_reason", Text, nullable=False),
    Column("checkpoint_hash", String(64), nullable=True),
    Column("checkpoint_path", String(255), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("model_key ~ '^[0-9a-f]{64}$'", name="model_key_format"),
    CheckConstraint("feature_set_hash ~ '^[0-9a-f]{64}$'", name="feature_set_hash_format"),
    CheckConstraint("config_hash ~ '^[0-9a-f]{64}$'", name="config_hash_format"),
    CheckConstraint("dataset_hash ~ '^[0-9a-f]{64}$'", name="dataset_hash_format"),
    CheckConstraint("checkpoint_hash ~ '^[0-9a-f]{64}$'", name="checkpoint_hash_format"),
    CheckConstraint("length(model_name) > 0 AND length(target_name) > 0", name="names_nonempty"),
    CheckConstraint("model_version > 0", name="version_positive"),
    CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
    CheckConstraint("trained_from < trained_through", name="training_window"),
    CheckConstraint(
        "jsonb_typeof(feature_identities) = 'array' AND jsonb_array_length(feature_identities) > 0",
        name="feature_identities_nonempty",
    ),
    CheckConstraint("json_typeof(config) = 'object'", name="config_object"),
    CheckConstraint("jsonb_typeof(fold_metrics) = 'array'", name="fold_metrics_array"),
    CheckConstraint("length(btrim(promotion_reason)) > 0", name="promotion_reason_nonempty"),
    CheckConstraint(
        "NOT promoted OR fold_metrics <> '[]'::jsonb", name="promotion_requires_metrics"
    ),
    CheckConstraint(
        "(checkpoint_hash IS NULL) = (checkpoint_path IS NULL)", name="checkpoint_complete"
    ),
    CheckConstraint(
        f"checkpoint_path ~ '^{CHECKPOINT_PATH_PATTERN}$'", name="checkpoint_path_relative"
    ),
)

Index(
    "ix_forecast_models_family_trained_through",
    forecast_models.c.model_name,
    forecast_models.c.model_version,
    forecast_models.c.config_hash,
    forecast_models.c.trained_through,
)

forecasts = Table(
    "forecasts",
    metadata,
    Column(
        "model_key",
        String(64),
        ForeignKey("forecast_models.model_key", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey("instruments.instrument_id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("bar_end_at", DateTime(timezone=True), primary_key=True),
    Column("forecast", Float(precision=53), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # PostgreSQL orders NaN above Infinity, so the upper bound also rejects NaN.
    CheckConstraint(
        "forecast > '-Infinity'::float8 AND forecast < 'Infinity'::float8", name="forecast_finite"
    ),
)

Index("ix_forecasts_instrument_time", forecasts.c.instrument_id, forecasts.c.bar_end_at)
