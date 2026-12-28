"""Create Stage 7 risk decision and kill switch tables.

Revision ID: 20261228_09
Revises: 20261228_08
Create Date: 2026-12-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261228_09"
down_revision: str | Sequence[str] | None = "20261228_08"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "risk_decisions",
        sa.Column("portfolio_key", sa.String(length=64), nullable=False),
        sa.Column("decision_key", sa.String(length=64), nullable=False),
        sa.Column("engine_version", sa.Integer(), nullable=False),
        sa.Column("settings", sa.JSON(), nullable=False),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("decision_key ~ '^[0-9a-f]{64}$'", name="decision_key_format"),
        sa.CheckConstraint("engine_version > 0", name="version_positive"),
        sa.CheckConstraint("json_typeof(settings) = 'object'", name="settings_object"),
        sa.CheckConstraint(
            "outcome IN ('accepted', 'accepted_reducing_risk', 'vetoed')", name="outcome_known"
        ),
        sa.ForeignKeyConstraint(
            ["portfolio_key"],
            ["portfolio_runs.portfolio_key"],
            name="fk_risk_decisions_portfolio_key_portfolio_runs",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("portfolio_key", name="pk_risk_decisions"),
    )
    op.create_table(
        "risk_measures",
        sa.Column("portfolio_key", sa.String(length=64), nullable=False),
        sa.Column("holdings", sa.String(length=16), nullable=False),
        sa.Column("method", sa.String(length=32), nullable=False),
        sa.Column("horizon_sessions", sa.Integer(), nullable=False),
        sa.Column("var", sa.Float(precision=53), nullable=False),
        sa.Column("cvar", sa.Float(precision=53), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("holdings IN ('proposed', 'held')", name="holdings_known"),
        sa.CheckConstraint(
            "method IN ('scaled_historical', 'historical', 'parametric', 'monte_carlo')",
            name="method_known",
        ),
        sa.CheckConstraint("horizon_sessions > 0", name="horizon_positive"),
        sa.CheckConstraint("var > -1 AND var < 1 AND cvar > -1 AND cvar < 1", name="loss_range"),
        sa.CheckConstraint("cvar >= var - 1e-12", name="cvar_not_below_var"),
        sa.ForeignKeyConstraint(
            ["portfolio_key"],
            ["risk_decisions.portfolio_key"],
            name="fk_risk_measures_portfolio_key_risk_decisions",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint(
            "portfolio_key", "holdings", "method", "horizon_sessions", name="pk_risk_measures"
        ),
    )
    op.create_table(
        "risk_checks",
        sa.Column("portfolio_key", sa.String(length=64), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("rule", sa.String(length=32), nullable=False),
        sa.Column("subject", sa.Text(), nullable=True),
        sa.Column("result", sa.String(length=16), nullable=False),
        sa.Column("measured", sa.Float(precision=53), nullable=True),
        sa.Column("limit_value", sa.Float(precision=53), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("position >= 0", name="position_nonnegative"),
        sa.CheckConstraint(
            "rule IN ('value_at_risk', 'instrument_weight', 'group_weight', 'kill_switch', "
            "'regime_signal', 'regime_model')",
            name="rule_known",
        ),
        sa.CheckConstraint("result IN ('passed', 'warning', 'breached')", name="result_known"),
        sa.CheckConstraint("length(btrim(subject)) > 0", name="subject_nonblank"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.CheckConstraint(
            "measured IS NOT NULL OR rule IN ('regime_signal', 'regime_model')",
            name="measured_present",
        ),
        sa.CheckConstraint(
            "measured > '-Infinity' AND measured < 'Infinity'", name="measured_finite"
        ),
        sa.CheckConstraint(
            "limit_value > '-Infinity' AND limit_value < 'Infinity'", name="limit_finite"
        ),
        sa.CheckConstraint(
            "result = 'breached' OR measured <= limit_value + 1e-12", name="breach_recorded"
        ),
        sa.ForeignKeyConstraint(
            ["portfolio_key"],
            ["risk_decisions.portfolio_key"],
            name="fk_risk_checks_portfolio_key_risk_decisions",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("portfolio_key", "position", name="pk_risk_checks"),
    )
    op.create_table(
        "kill_switch_trips",
        sa.Column("trip_key", sa.String(length=64), nullable=False),
        sa.Column("family_key", sa.String(length=64), nullable=False),
        sa.Column("engine_version", sa.Integer(), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("drawdown", sa.Float(precision=53), nullable=False),
        sa.Column("max_drawdown", sa.Float(precision=53), nullable=False),
        sa.Column("data_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("trip_key ~ '^[0-9a-f]{64}$'", name="trip_key_format"),
        sa.CheckConstraint("family_key ~ '^[0-9a-f]{64}$'", name="family_key_format"),
        sa.CheckConstraint("data_hash ~ '^[0-9a-f]{64}$'", name="data_hash_format"),
        sa.CheckConstraint("engine_version > 0", name="version_positive"),
        sa.CheckConstraint(
            "max_drawdown > 0 AND drawdown > max_drawdown AND drawdown <= 1",
            name="drawdown_above_limit",
        ),
        sa.PrimaryKeyConstraint("trip_key", name="pk_kill_switch_trips"),
        sa.UniqueConstraint(
            "family_key", "session", name="uq_kill_switch_trips_family_key_session"
        ),
    )
    op.create_table(
        "kill_switch_resets",
        sa.Column("trip_key", sa.String(length=64), nullable=False),
        sa.Column("reset_key", sa.String(length=64), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("person", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("reset_key ~ '^[0-9a-f]{64}$'", name="reset_key_format"),
        sa.CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.ForeignKeyConstraint(
            ["trip_key"],
            ["kill_switch_trips.trip_key"],
            name="fk_kill_switch_resets_trip_key_kill_switch_trips",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("trip_key", name="pk_kill_switch_resets"),
    )


def downgrade() -> None:
    op.drop_table("kill_switch_resets")
    op.drop_table("kill_switch_trips")
    op.drop_table("risk_checks")
    op.drop_table("risk_measures")
    op.drop_table("risk_decisions")
