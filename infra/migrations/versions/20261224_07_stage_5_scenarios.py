"""Create Stage 5 scenario run and scenario summary tables.

Revision ID: 20261224_07
Revises: 20261224_06
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261224_07"
down_revision: str | Sequence[str] | None = "20261224_06"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "scenario_runs",
        sa.Column("scenario_key", sa.String(length=64), nullable=False),
        sa.Column("family_key", sa.String(length=64), nullable=False),
        sa.Column("simulator_name", sa.String(length=64), nullable=False),
        sa.Column("simulator_version", sa.Integer(), nullable=False),
        sa.Column("instrument_ids", postgresql.ARRAY(sa.BigInteger()), nullable=False),
        sa.Column("parameters", sa.JSON(), nullable=False),
        sa.Column("n_paths", sa.Integer(), nullable=False),
        sa.Column("n_steps", sa.Integer(), nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("antithetic", sa.Boolean(), nullable=False),
        sa.Column("calibration_config", sa.JSON(), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("paths_hash", sa.String(length=64), nullable=False),
        sa.Column("path_file", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("scenario_key ~ '^[0-9a-f]{64}$'", name="scenario_key_format"),
        sa.CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
        sa.CheckConstraint("input_hash ~ '^[0-9a-f]{64}$'", name="input_hash_format"),
        sa.CheckConstraint("paths_hash ~ '^[0-9a-f]{64}$'", name="paths_hash_format"),
        sa.CheckConstraint("length(simulator_name) > 0", name="simulator_name_nonempty"),
        sa.CheckConstraint("simulator_version > 0", name="version_positive"),
        sa.CheckConstraint(
            "cardinality(instrument_ids) > 0 AND array_position(instrument_ids, NULL) IS NULL",
            name="instrument_ids_nonempty",
        ),
        sa.CheckConstraint("n_paths > 0 AND n_steps > 0 AND seed >= 0", name="simulation_ranges"),
        sa.CheckConstraint("NOT antithetic OR mod(n_paths, 2) = 0", name="antithetic_even"),
        sa.CheckConstraint(
            "json_typeof(parameters) = 'object' "
            "AND coalesce(parameters ->> 'kind', '') IN ('market', 'regime')",
            name="parameters_kind",
        ),
        sa.CheckConstraint("json_typeof(calibration_config) = 'object'", name="calibration_object"),
        sa.CheckConstraint(
            "fallback_reason IS NULL "
            "OR (length(btrim(fallback_reason)) > 0 AND parameters ->> 'kind' = 'market')",
            name="fallback_regime_free",
        ),
        sa.CheckConstraint("path_file = scenario_key || '.npz'", name="path_file_name"),
        sa.PrimaryKeyConstraint("scenario_key", name="pk_scenario_runs"),
    )
    op.create_index("ix_scenario_runs_family_as_of", "scenario_runs", ["family_key", "as_of"])
    op.create_table(
        "scenario_summaries",
        sa.Column("scenario_key", sa.String(length=64), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("horizon_sessions", sa.Integer(), nullable=False),
        sa.Column("mean", sa.Float(precision=53), nullable=False),
        sa.Column("standard_deviation", sa.Float(precision=53), nullable=False),
        sa.Column("quantile_levels", postgresql.ARRAY(sa.Float(precision=53)), nullable=False),
        sa.Column("quantile_values", postgresql.ARRAY(sa.Float(precision=53)), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
        sa.CheckConstraint("mean >= -1 AND mean < 'Infinity'::float8", name="mean_range"),
        sa.CheckConstraint(
            "standard_deviation >= 0 AND standard_deviation < 'Infinity'::float8",
            name="standard_deviation_range",
        ),
        sa.CheckConstraint(
            "cardinality(quantile_levels) > 0 AND array_ndims(quantile_levels) = 1 "
            "AND cardinality(quantile_levels) = cardinality(quantile_values)",
            name="quantiles_aligned",
        ),
        sa.CheckConstraint(
            "array_position(quantile_levels, NULL) IS NULL "
            "AND 0 < ALL (quantile_levels) AND 1 > ALL (quantile_levels)",
            name="quantile_levels_range",
        ),
        sa.CheckConstraint(
            "array_position(quantile_values, NULL) IS NULL "
            "AND -1 <= ALL (quantile_values) AND 'Infinity'::float8 > ALL (quantile_values)",
            name="quantile_values_range",
        ),
        sa.ForeignKeyConstraint(
            ["scenario_key"],
            ["scenario_runs.scenario_key"],
            name="fk_scenario_summaries_scenario_key_scenario_runs",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_scenario_summaries_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "scenario_key",
            "instrument_id",
            "horizon_sessions",
            name="pk_scenario_summaries",
        ),
    )
    op.create_index("ix_scenario_summaries_instrument", "scenario_summaries", ["instrument_id"])


def downgrade() -> None:
    op.drop_index("ix_scenario_summaries_instrument", table_name="scenario_summaries")
    op.drop_table("scenario_summaries")
    op.drop_index("ix_scenario_runs_family_as_of", table_name="scenario_runs")
    op.drop_table("scenario_runs")
