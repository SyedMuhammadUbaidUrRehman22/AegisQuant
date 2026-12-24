"""SQLAlchemy metadata for Stage 5 scenario runs and their distribution summaries."""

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
from sqlalchemy.dialects.postgresql import ARRAY

from data_pipeline.schema.tables import metadata

scenario_runs = Table(
    "scenario_runs",
    metadata,
    Column("scenario_key", String(64), primary_key=True),
    Column("family_key", String(64), nullable=False),
    Column("simulator_name", String(64), nullable=False),
    Column("simulator_version", Integer, nullable=False),
    Column("instrument_ids", ARRAY(BigInteger), nullable=False),
    # JSON, not JSONB: JSONB rewrites numbers, which would break recomputing the identity.
    Column("parameters", JSON, nullable=False),
    Column("n_paths", Integer, nullable=False),
    Column("n_steps", Integer, nullable=False),
    Column("seed", BigInteger, nullable=False),
    Column("antithetic", Boolean, nullable=False),
    Column("calibration_config", JSON, nullable=False),
    Column("input_hash", String(64), nullable=False),
    Column("as_of", DateTime(timezone=True), nullable=False),
    Column("fallback_reason", Text, nullable=True),
    Column("paths_hash", String(64), nullable=False),
    Column("path_file", String(255), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("scenario_key ~ '^[0-9a-f]{64}$'", name="scenario_key_format"),
    CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
    CheckConstraint("input_hash ~ '^[0-9a-f]{64}$'", name="input_hash_format"),
    CheckConstraint("paths_hash ~ '^[0-9a-f]{64}$'", name="paths_hash_format"),
    CheckConstraint("length(simulator_name) > 0", name="simulator_name_nonempty"),
    CheckConstraint("simulator_version > 0", name="version_positive"),
    CheckConstraint(
        "cardinality(instrument_ids) > 0 AND array_position(instrument_ids, NULL) IS NULL",
        name="instrument_ids_nonempty",
    ),
    CheckConstraint("n_paths > 0 AND n_steps > 0 AND seed >= 0", name="simulation_ranges"),
    CheckConstraint("NOT antithetic OR mod(n_paths, 2) = 0", name="antithetic_even"),
    CheckConstraint(
        "json_typeof(parameters) = 'object' "
        "AND coalesce(parameters ->> 'kind', '') IN ('market', 'regime')",
        name="parameters_kind",
    ),
    CheckConstraint("json_typeof(calibration_config) = 'object'", name="calibration_object"),
    CheckConstraint(
        "fallback_reason IS NULL "
        "OR (length(btrim(fallback_reason)) > 0 AND parameters ->> 'kind' = 'market')",
        name="fallback_regime_free",
    ),
    CheckConstraint("path_file = scenario_key || '.npz'", name="path_file_name"),
)

Index("ix_scenario_runs_family_as_of", scenario_runs.c.family_key, scenario_runs.c.as_of)

scenario_summaries = Table(
    "scenario_summaries",
    metadata,
    Column(
        "scenario_key",
        String(64),
        ForeignKey("scenario_runs.scenario_key", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey("instruments.instrument_id", ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("horizon_sessions", Integer, primary_key=True, autoincrement=False),
    Column("mean", Float(precision=53), nullable=False),
    Column("standard_deviation", Float(precision=53), nullable=False),
    Column("quantile_levels", ARRAY(Float(precision=53)), nullable=False),
    Column("quantile_values", ARRAY(Float(precision=53)), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
    # PostgreSQL orders NaN above Infinity, so the upper bounds also reject NaN.
    CheckConstraint("mean >= -1 AND mean < 'Infinity'::float8", name="mean_range"),
    CheckConstraint(
        "standard_deviation >= 0 AND standard_deviation < 'Infinity'::float8",
        name="standard_deviation_range",
    ),
    CheckConstraint(
        "cardinality(quantile_levels) > 0 AND array_ndims(quantile_levels) = 1 "
        "AND cardinality(quantile_levels) = cardinality(quantile_values)",
        name="quantiles_aligned",
    ),
    # ALL over an array with a null element is null, which a CHECK would accept.
    CheckConstraint(
        "array_position(quantile_levels, NULL) IS NULL "
        "AND 0 < ALL (quantile_levels) AND 1 > ALL (quantile_levels)",
        name="quantile_levels_range",
    ),
    CheckConstraint(
        "array_position(quantile_values, NULL) IS NULL "
        "AND -1 <= ALL (quantile_values) AND 'Infinity'::float8 > ALL (quantile_values)",
        name="quantile_values_range",
    ),
)

Index("ix_scenario_summaries_instrument", scenario_summaries.c.instrument_id)
