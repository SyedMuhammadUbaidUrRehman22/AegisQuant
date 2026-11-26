"""SQLAlchemy metadata for versioned Stage 3 regime models and their probabilities."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Table,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from data_pipeline.schema.tables import metadata

MAX_STATES = 10
PROBABILITY_KINDS = ("filtered", "smoothed")

regime_models = Table(
    "regime_models",
    metadata,
    Column("model_key", String(64), primary_key=True),
    Column("model_name", String(64), nullable=False),
    Column("model_version", Integer, nullable=False),
    Column("config_hash", String(64), nullable=False),
    Column("data_hash", String(64), nullable=False),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey("instruments.instrument_id", ondelete="RESTRICT"),
        nullable=False,
    ),
    Column("feature_identities", JSONB, nullable=False),
    Column("n_states", SmallInteger, nullable=False),
    Column("trained_from", DateTime(timezone=True), nullable=False),
    Column("trained_through", DateTime(timezone=True), nullable=False),
    Column("n_observations", Integer, nullable=False),
    Column("log_likelihood", Float(precision=53), nullable=False),
    Column("bic", Float(precision=53), nullable=False),
    Column("converged", Boolean, nullable=False),
    Column("parameters", JSONB, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("model_key ~ '^[0-9a-f]{64}$'", name="model_key_format"),
    CheckConstraint("config_hash ~ '^[0-9a-f]{64}$'", name="config_hash_format"),
    CheckConstraint("data_hash ~ '^[0-9a-f]{64}$'", name="data_hash_format"),
    CheckConstraint("length(model_name) > 0", name="name_nonempty"),
    CheckConstraint("model_version > 0", name="version_positive"),
    CheckConstraint(f"n_states BETWEEN 1 AND {MAX_STATES}", name="n_states_range"),
    CheckConstraint("trained_from <= trained_through", name="training_window"),
    CheckConstraint("n_observations > 0", name="observations_positive"),
    CheckConstraint(
        "log_likelihood > '-Infinity'::float8 AND log_likelihood < 'Infinity'::float8 "
        "AND bic > '-Infinity'::float8 AND bic < 'Infinity'::float8",
        name="scores_finite",
    ),
    CheckConstraint(
        "jsonb_typeof(feature_identities) = 'array' AND jsonb_array_length(feature_identities) > 0",
        name="feature_identities_nonempty",
    ),
    CheckConstraint("jsonb_typeof(parameters) = 'object'", name="parameters_object"),
)

Index(
    "ix_regime_models_family_trained_through",
    regime_models.c.model_name,
    regime_models.c.model_version,
    regime_models.c.config_hash,
    regime_models.c.instrument_id,
    regime_models.c.trained_through,
)

regime_history = Table(
    "regime_history",
    metadata,
    Column(
        "model_key",
        String(64),
        ForeignKey("regime_models.model_key", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("probability_kind", String(16), primary_key=True),
    Column("bar_end_at", DateTime(timezone=True), primary_key=True),
    Column("state", SmallInteger, primary_key=True),
    Column("probability", Float(precision=53), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(
        "probability_kind IN ('filtered', 'smoothed')", name="probability_kind_supported"
    ),
    CheckConstraint(f"state >= 0 AND state < {MAX_STATES}", name="state_range"),
    # PostgreSQL orders NaN above every number, so this also rejects NaN.
    CheckConstraint("probability >= 0 AND probability <= 1", name="probability_unit_interval"),
)

Index(
    "ix_regime_history_kind_time",
    regime_history.c.probability_kind,
    regime_history.c.bar_end_at,
)
