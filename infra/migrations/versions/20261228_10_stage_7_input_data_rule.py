"""Allow the check that the data behind a portfolio did not change.

Revision ID: 20261228_10
Revises: 20261228_09
Create Date: 2026-12-28
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20261228_10"
down_revision: str | Sequence[str] | None = "20261228_09"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(op.f("ck_risk_checks_rule_known"), "risk_checks", type_="check")
    op.create_check_constraint(
        "rule_known",
        "risk_checks",
        "rule IN ('value_at_risk', 'instrument_weight', 'group_weight', 'kill_switch', "
        "'regime_signal', 'regime_model', 'input_data')",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_risk_checks_rule_known"), "risk_checks", type_="check")
    # Stored decisions already have the new rule. NOT VALID keeps them and applies to new rows only.
    op.create_check_constraint(
        "rule_known",
        "risk_checks",
        "rule IN ('value_at_risk', 'instrument_weight', 'group_weight', 'kill_switch', "
        "'regime_signal', 'regime_model')",
        postgresql_not_valid=True,
    )
