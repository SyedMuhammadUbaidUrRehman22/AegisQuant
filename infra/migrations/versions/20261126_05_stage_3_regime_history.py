"""Create versioned Stage 3 regime model and regime probability tables.

Revision ID: 20261126_05
Revises: 20260905_04
Create Date: 2026-11-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261126_05"
down_revision: str | Sequence[str] | None = "20260905_04"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "regime_models",
        sa.Column("model_key", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.Integer(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("data_hash", sa.String(length=64), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("feature_identities", postgresql.JSONB(), nullable=False),
        sa.Column("n_states", sa.SmallInteger(), nullable=False),
        sa.Column("trained_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("trained_through", sa.DateTime(timezone=True), nullable=False),
        sa.Column("n_observations", sa.Integer(), nullable=False),
        sa.Column("log_likelihood", sa.Float(precision=53), nullable=False),
        sa.Column("bic", sa.Float(precision=53), nullable=False),
        sa.Column("converged", sa.Boolean(), nullable=False),
        sa.Column("parameters", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("model_key ~ '^[0-9a-f]{64}$'", name="model_key_format"),
        sa.CheckConstraint("config_hash ~ '^[0-9a-f]{64}$'", name="config_hash_format"),
        sa.CheckConstraint("data_hash ~ '^[0-9a-f]{64}$'", name="data_hash_format"),
        sa.CheckConstraint("length(model_name) > 0", name="name_nonempty"),
        sa.CheckConstraint("model_version > 0", name="version_positive"),
        sa.CheckConstraint("n_states BETWEEN 1 AND 10", name="n_states_range"),
        sa.CheckConstraint("trained_from <= trained_through", name="training_window"),
        sa.CheckConstraint("n_observations > 0", name="observations_positive"),
        sa.CheckConstraint(
            "log_likelihood > '-Infinity'::float8 AND log_likelihood < 'Infinity'::float8 "
            "AND bic > '-Infinity'::float8 AND bic < 'Infinity'::float8",
            name="scores_finite",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(feature_identities) = 'array' "
            "AND jsonb_array_length(feature_identities) > 0",
            name="feature_identities_nonempty",
        ),
        sa.CheckConstraint("jsonb_typeof(parameters) = 'object'", name="parameters_object"),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_regime_models_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("model_key", name="pk_regime_models"),
    )
    op.create_index(
        "ix_regime_models_family_trained_through",
        "regime_models",
        ["model_name", "model_version", "config_hash", "instrument_id", "trained_through"],
    )
    op.create_table(
        "regime_history",
        sa.Column("model_key", sa.String(length=64), nullable=False),
        sa.Column("probability_kind", sa.String(length=16), nullable=False),
        sa.Column("bar_end_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("state", sa.SmallInteger(), nullable=False),
        sa.Column("probability", sa.Float(precision=53), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "probability_kind IN ('filtered', 'smoothed')", name="probability_kind_supported"
        ),
        sa.CheckConstraint("state >= 0 AND state < 10", name="state_range"),
        sa.CheckConstraint(
            "probability >= 0 AND probability <= 1", name="probability_unit_interval"
        ),
        sa.ForeignKeyConstraint(
            ["model_key"],
            ["regime_models.model_key"],
            name="fk_regime_history_model_key_regime_models",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "model_key", "probability_kind", "bar_end_at", "state", name="pk_regime_history"
        ),
    )
    op.create_index(
        "ix_regime_history_kind_time", "regime_history", ["probability_kind", "bar_end_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_regime_history_kind_time", table_name="regime_history")
    op.drop_table("regime_history")
    op.drop_index("ix_regime_models_family_trained_through", table_name="regime_models")
    op.drop_table("regime_models")
