"""Create versioned Stage 4 forecast model and forecast tables.

Revision ID: 20261224_06
Revises: 20261126_05
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261224_06"
down_revision: str | Sequence[str] | None = "20261126_05"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "forecast_models",
        sa.Column("model_key", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.Integer(), nullable=False),
        sa.Column("target_name", sa.String(length=64), nullable=False),
        sa.Column("horizon_sessions", sa.Integer(), nullable=False),
        sa.Column("feature_identities", postgresql.JSONB(), nullable=False),
        sa.Column("feature_set_hash", sa.String(length=64), nullable=False),
        sa.Column("config", sa.JSON(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("dataset_hash", sa.String(length=64), nullable=False),
        sa.Column("trained_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("trained_through", sa.DateTime(timezone=True), nullable=False),
        sa.Column("fold_metrics", postgresql.JSONB(), nullable=False),
        sa.Column("promoted", sa.Boolean(), nullable=False),
        sa.Column("promotion_reason", sa.Text(), nullable=False),
        sa.Column("checkpoint_hash", sa.String(length=64), nullable=True),
        sa.Column("checkpoint_path", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("model_key ~ '^[0-9a-f]{64}$'", name="model_key_format"),
        sa.CheckConstraint("feature_set_hash ~ '^[0-9a-f]{64}$'", name="feature_set_hash_format"),
        sa.CheckConstraint("config_hash ~ '^[0-9a-f]{64}$'", name="config_hash_format"),
        sa.CheckConstraint("dataset_hash ~ '^[0-9a-f]{64}$'", name="dataset_hash_format"),
        sa.CheckConstraint("checkpoint_hash ~ '^[0-9a-f]{64}$'", name="checkpoint_hash_format"),
        sa.CheckConstraint(
            "length(model_name) > 0 AND length(target_name) > 0", name="names_nonempty"
        ),
        sa.CheckConstraint("model_version > 0", name="version_positive"),
        sa.CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
        sa.CheckConstraint("trained_from < trained_through", name="training_window"),
        sa.CheckConstraint(
            "jsonb_typeof(feature_identities) = 'array' "
            "AND jsonb_array_length(feature_identities) > 0",
            name="feature_identities_nonempty",
        ),
        sa.CheckConstraint("json_typeof(config) = 'object'", name="config_object"),
        sa.CheckConstraint("jsonb_typeof(fold_metrics) = 'array'", name="fold_metrics_array"),
        sa.CheckConstraint("length(btrim(promotion_reason)) > 0", name="promotion_reason_nonempty"),
        sa.CheckConstraint(
            "NOT promoted OR fold_metrics <> '[]'::jsonb", name="promotion_requires_metrics"
        ),
        sa.CheckConstraint(
            "(checkpoint_hash IS NULL) = (checkpoint_path IS NULL)", name="checkpoint_complete"
        ),
        sa.CheckConstraint(
            "checkpoint_path ~ "
            "'^[A-Za-z0-9_=-][A-Za-z0-9._=-]*(/[A-Za-z0-9_=-][A-Za-z0-9._=-]*)*$'",
            name="checkpoint_path_relative",
        ),
        sa.PrimaryKeyConstraint("model_key", name="pk_forecast_models"),
    )
    op.create_index(
        "ix_forecast_models_family_trained_through",
        "forecast_models",
        ["model_name", "model_version", "config_hash", "trained_through"],
    )
    op.create_table(
        "forecasts",
        sa.Column("model_key", sa.String(length=64), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("bar_end_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("forecast", sa.Float(precision=53), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "forecast > '-Infinity'::float8 AND forecast < 'Infinity'::float8",
            name="forecast_finite",
        ),
        sa.ForeignKeyConstraint(
            ["model_key"],
            ["forecast_models.model_key"],
            name="fk_forecasts_model_key_forecast_models",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_forecasts_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("model_key", "instrument_id", "bar_end_at", name="pk_forecasts"),
    )
    op.create_index("ix_forecasts_instrument_time", "forecasts", ["instrument_id", "bar_end_at"])


def downgrade() -> None:
    op.drop_index("ix_forecasts_instrument_time", table_name="forecasts")
    op.drop_table("forecasts")
    op.drop_index("ix_forecast_models_family_trained_through", table_name="forecast_models")
    op.drop_table("forecast_models")
