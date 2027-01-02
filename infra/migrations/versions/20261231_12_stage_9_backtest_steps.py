"""Create the records of a walk-forward run, whose rows are only added.

Revision ID: 20261231_12
Revises: 20261231_11
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261231_12"
down_revision: str | Sequence[str] | None = "20261231_11"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "backtest_steps",
        sa.Column("as_of", sa.DateTime(timezone=True), nullable=False),
        sa.Column("step", sa.String(length=16), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("digest", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("settings_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "step IN ('prices', 'features', 'regimes', 'account', 'forecasts', 'scenarios', "
            "'portfolio', 'risk_check', 'orders')",
            name=op.f("ck_backtest_steps_step_known"),
        ),
        sa.CheckConstraint(
            "outcome IN ('done', 'fallback', 'blocked')",
            name=op.f("ck_backtest_steps_outcome_known"),
        ),
        sa.CheckConstraint(
            "digest ~ '^[0-9a-f]{64}$'", name=op.f("ck_backtest_steps_digest_format")
        ),
        sa.CheckConstraint(
            "settings_hash ~ '^[0-9a-f]{64}$'", name=op.f("ck_backtest_steps_settings_hash_format")
        ),
        sa.CheckConstraint(
            "(outcome = 'done') = (reason IS NULL)", name=op.f("ck_backtest_steps_reason_present")
        ),
        sa.CheckConstraint(
            "length(btrim(reason)) > 0", name=op.f("ck_backtest_steps_reason_nonblank")
        ),
        sa.PrimaryKeyConstraint("as_of", "step", name=op.f("pk_backtest_steps")),
    )
    # The function is from Stage 8's revision.
    op.execute(
        "CREATE TRIGGER keep_rows BEFORE UPDATE OR DELETE ON backtest_steps "
        "FOR EACH ROW EXECUTE FUNCTION refuse_row_change()"
    )


def downgrade() -> None:
    op.drop_table("backtest_steps")
