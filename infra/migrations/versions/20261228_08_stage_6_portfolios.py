"""Create Stage 6 portfolio run and portfolio weight tables.

Revision ID: 20261228_08
Revises: 20261224_07
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261228_08"
down_revision: str | Sequence[str] | None = "20261224_07"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "portfolio_runs",
        sa.Column("portfolio_key", sa.String(length=64), nullable=False),
        sa.Column("family_key", sa.String(length=64), nullable=False),
        sa.Column("optimizer_name", sa.String(length=64), nullable=False),
        sa.Column("optimizer_version", sa.Integer(), nullable=False),
        sa.Column("instrument_ids", postgresql.ARRAY(sa.BigInteger()), nullable=False),
        sa.Column("problem", sa.JSON(), nullable=False),
        sa.Column("settings", sa.JSON(), nullable=False),
        sa.Column("calibration_config", sa.JSON(), nullable=False),
        sa.Column("input_hash", sa.String(length=64), nullable=False),
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column("risk_estimate", sa.String(length=16), nullable=False),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("regime_signal_age_sessions", sa.Integer(), nullable=True),
        sa.Column("regime_model_age_sessions", sa.Integer(), nullable=True),
        sa.Column("cash_weight", sa.Float(precision=53), nullable=False),
        sa.Column("turnover", sa.Float(precision=53), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("portfolio_key ~ '^[0-9a-f]{64}$'", name="portfolio_key_format"),
        sa.CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
        sa.CheckConstraint("input_hash ~ '^[0-9a-f]{64}$'", name="input_hash_format"),
        sa.CheckConstraint("length(optimizer_name) > 0", name="optimizer_name_nonempty"),
        sa.CheckConstraint("optimizer_version > 0", name="version_positive"),
        sa.CheckConstraint(
            "cardinality(instrument_ids) > 0 AND array_position(instrument_ids, NULL) IS NULL",
            name="instrument_ids_nonempty",
        ),
        sa.CheckConstraint(
            "json_typeof(problem) = 'object' AND json_typeof(settings) = 'object' "
            "AND json_typeof(calibration_config) = 'object'",
            name="json_objects",
        ),
        sa.CheckConstraint("length(btrim(fallback_reason)) > 0", name="fallback_reason_nonblank"),
        sa.CheckConstraint(
            "(regime_signal_age_sessions IS NULL) = (regime_model_age_sessions IS NULL) "
            "AND (regime_signal_age_sessions IS NULL OR (regime_signal_age_sessions >= 0 "
            "AND regime_model_age_sessions > regime_signal_age_sessions))",
            name="regime_ages",
        ),
        sa.CheckConstraint(
            "fallback_reason IS NOT NULL OR coalesce(regime_signal_age_sessions, 0) = 0",
            name="old_signal_explained",
        ),
        sa.CheckConstraint(
            "risk_estimate = 'normal' OR (risk_estimate = 'regime' "
            "AND fallback_reason IS NULL AND regime_signal_age_sessions IS NOT NULL)",
            name="risk_estimate_known",
        ),
        sa.CheckConstraint(
            "cash_weight >= 0 AND cash_weight <= 0.000001", name="cash_weight_range"
        ),
        sa.CheckConstraint("turnover >= 0 AND turnover <= 1", name="turnover_range"),
        sa.PrimaryKeyConstraint("portfolio_key", name="pk_portfolio_runs"),
    )
    op.create_index("ix_portfolio_runs_family_as_of", "portfolio_runs", ["family_key", "as_of"])
    op.create_table(
        "portfolio_weights",
        sa.Column("portfolio_key", sa.String(length=64), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("weight", sa.Float(precision=53), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("weight >= 0 AND weight <= 1", name="weight_range"),
        sa.ForeignKeyConstraint(
            ["portfolio_key"],
            ["portfolio_runs.portfolio_key"],
            name="fk_portfolio_weights_portfolio_key_portfolio_runs",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_portfolio_weights_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("portfolio_key", "instrument_id", name="pk_portfolio_weights"),
    )
    op.create_index("ix_portfolio_weights_instrument", "portfolio_weights", ["instrument_id"])


def downgrade() -> None:
    op.drop_index("ix_portfolio_weights_instrument", table_name="portfolio_weights")
    op.drop_table("portfolio_weights")
    op.drop_index("ix_portfolio_runs_family_as_of", table_name="portfolio_runs")
    op.drop_table("portfolio_runs")
