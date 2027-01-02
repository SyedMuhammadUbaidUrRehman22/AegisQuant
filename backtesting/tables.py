"""SQLAlchemy metadata for the records of a walk-forward run."""

from typing import get_args

from sqlalchemy import CheckConstraint, Column, DateTime, String, Table, Text, func

from backtesting.contracts import STEPS, Outcome
from data_pipeline.schema.tables import metadata
from risk_engine.tables import one_of

# Rows are only added. A trigger refuses every change, as for the tables of Stage 8.
backtest_steps = Table(
    "backtest_steps",
    metadata,
    Column("as_of", DateTime(timezone=True), primary_key=True),
    Column("step", String(16), primary_key=True),
    Column("outcome", String(16), nullable=False),
    Column("digest", String(64), nullable=False),
    Column("reason", Text, nullable=True),
    # The same in every row of a run, because a run with other settings is another run.
    Column("settings_hash", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(one_of("step", STEPS), name="step_known"),
    CheckConstraint(one_of("outcome", get_args(Outcome)), name="outcome_known"),
    CheckConstraint("digest ~ '^[0-9a-f]{64}$'", name="digest_format"),
    CheckConstraint("settings_hash ~ '^[0-9a-f]{64}$'", name="settings_hash_format"),
    CheckConstraint("(outcome = 'done') = (reason IS NULL)", name="reason_present"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
)
