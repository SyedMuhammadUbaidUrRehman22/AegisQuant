"""SQLAlchemy metadata for the simulated account: approvals, orders, fills and liquidations.

Rows are only added. The migration also creates triggers, which refuse every change of a row and
every order that does not fit the trading state, whoever sends it.
"""

from typing import get_args

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    Numeric,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)

from data_pipeline.schema.tables import instruments, metadata
from execution_engine.contracts import Algorithm, Purpose, Side
from risk_engine.tables import one_of, trading_state_events

# PostgreSQL orders NaN above every number, so the upper bounds below also reject NaN. A NUMERIC
# with a fixed scale cannot be infinite.

execution_approvals = Table(
    "execution_approvals",
    metadata,
    Column("approval_key", String(64), primary_key=True),
    Column("purpose", String(16), nullable=False),
    Column("source_key", String(64), nullable=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column(
        "state_position",
        Integer,
        ForeignKey(trading_state_events.c.position, ondelete="RESTRICT"),
        nullable=False,
    ),
    # JSON, not JSONB: JSONB rewrites its content, which would break recomputing the identity.
    Column("findings", JSON, nullable=False),
    Column("person", Text, nullable=True),
    Column("reason", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # A trigger demands the last entry of the trading state, a purpose that it allows, and an
    # accepted portfolio or an open liquidation as the source.
    # One source is approved only once, so no portfolio can be bought twice.
    UniqueConstraint("purpose", "source_key"),
    CheckConstraint("approval_key ~ '^[0-9a-f]{64}$'", name="approval_key_format"),
    CheckConstraint("source_key ~ '^[0-9a-f]{64}$'", name="source_key_format"),
    CheckConstraint(one_of("purpose", get_args(Purpose)), name="purpose_known"),
    CheckConstraint("json_typeof(findings) = 'array'", name="findings_array"),
    CheckConstraint(
        "(purpose = 'rebalance') = (person IS NULL) AND (person IS NULL) = (reason IS NULL)",
        name="authorization_present",
    ),
    CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
)

execution_orders = Table(
    "execution_orders",
    metadata,
    Column("order_key", String(64), primary_key=True),
    Column(
        "approval_key",
        String(64),
        ForeignKey(execution_approvals.c.approval_key, ondelete="RESTRICT"),
        nullable=False,
    ),
    # Counts all orders in the order in which they were sent.
    Column("number", BigInteger, nullable=False),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey(instruments.c.instrument_id, ondelete="RESTRICT"),
        nullable=False,
    ),
    Column("side", String(4), nullable=False),
    Column("quantity", BigInteger, nullable=False),
    Column("purpose", String(16), nullable=False),
    Column("algorithm", String(16), nullable=False),
    Column("decided_at", DateTime(timezone=True), nullable=False),
    Column("decision_price", Float(precision=53), nullable=False),
    Column("source_key", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    UniqueConstraint("number"),
    UniqueConstraint("source_key", "instrument_id"),
    CheckConstraint("order_key ~ '^[0-9a-f]{64}$'", name="order_key_format"),
    CheckConstraint("source_key ~ '^[0-9a-f]{64}$'", name="source_key_format"),
    CheckConstraint("number >= 0", name="number_nonnegative"),
    CheckConstraint(one_of("side", get_args(Side)), name="side_known"),
    CheckConstraint(one_of("purpose", get_args(Purpose)), name="purpose_known"),
    CheckConstraint("side = 'sell' OR purpose = 'rebalance'", name="only_a_rebalance_buys"),
    CheckConstraint(one_of("algorithm", get_args(Algorithm)), name="algorithm_known"),
    CheckConstraint("quantity > 0", name="quantity_positive"),
    CheckConstraint(
        "decision_price > 0 AND decision_price < 'Infinity'", name="decision_price_positive"
    ),
)

execution_order_events = Table(
    "execution_order_events",
    metadata,
    Column(
        "order_key",
        String(64),
        ForeignKey(execution_orders.c.order_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("position", Integer, primary_key=True),
    Column("event", String(16), nullable=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("filled", BigInteger, nullable=False),
    Column("reason", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("event IN ('submitted', 'filled', 'cancelled')", name="event_known"),
    # With the primary key: an order is submitted once and ends at most once.
    CheckConstraint(
        "position IN (0, 1) AND (event = 'submitted') = (position = 0)", name="one_start_one_end"
    ),
    CheckConstraint(
        "filled >= 0 AND (event <> 'submitted' OR filled = 0) "
        "AND (event <> 'filled' OR filled > 0)",
        name="filled_range",
    ),
    CheckConstraint("(event = 'cancelled') = (reason IS NOT NULL)", name="cancellation_explained"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
)

execution_fills = Table(
    "execution_fills",
    metadata,
    # The instrument and the side are those of the order.
    Column(
        "order_key",
        String(64),
        ForeignKey(execution_orders.c.order_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("session", DateTime(timezone=True), primary_key=True),
    Column("interval", Integer, primary_key=True),
    Column("quantity", BigInteger, nullable=False),
    Column("price", Numeric(20, 4), nullable=False),
    Column("market_price", Float(precision=53), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint('"interval" >= 0', name="interval_nonnegative"),
    CheckConstraint("quantity > 0", name="quantity_positive"),
    CheckConstraint("price > 0 AND price < 'NaN'", name="price_positive"),
    CheckConstraint("market_price > 0 AND market_price < 'Infinity'", name="market_price_positive"),
)

account_cash_movements = Table(
    "account_cash_movements",
    metadata,
    Column("session", DateTime(timezone=True), primary_key=True),
    Column("kind", String(16), primary_key=True),
    Column("amount", Numeric(20, 4), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("kind IN ('deposit', 'dividend')", name="kind_known"),
    CheckConstraint("amount >= 0 AND amount < 'NaN'", name="amount_nonnegative"),
)

account_splits = Table(
    "account_splits",
    metadata,
    # The session that was settled when the shares were converted, before anything traded in it.
    Column("session", DateTime(timezone=True), primary_key=True),
    Column(
        "instrument_id",
        BigInteger,
        ForeignKey(instruments.c.instrument_id, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("ratio", Numeric(30, 10), nullable=False),
    Column("shares_before", BigInteger, nullable=False),
    Column("shares_after", BigInteger, nullable=False),
    Column("cash", Numeric(20, 4), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("ratio > 0 AND ratio < 'NaN'", name="ratio_positive"),
    CheckConstraint("shares_before > 0 AND shares_after >= 0", name="shares_range"),
    CheckConstraint("cash >= 0 AND cash < 'NaN'", name="cash_nonnegative"),
)

account_values = Table(
    "account_values",
    metadata,
    Column("session", DateTime(timezone=True), primary_key=True),
    Column("cash", Numeric(20, 4), nullable=False),
    # Repeats what follows from the cash and the positions, so an edit of either is noticed.
    Column("value", Numeric(20, 4), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("cash >= 0 AND cash < 'NaN'", name="cash_nonnegative"),
    CheckConstraint("value > 0 AND value >= cash AND value < 'NaN'", name="value_range"),
)

account_positions = Table(
    "account_positions",
    metadata,
    Column("session", DateTime(timezone=True), primary_key=True),
    Column("instrument_id", BigInteger, primary_key=True),
    Column("quantity", BigInteger, nullable=False),
    Column("price", Numeric(20, 4), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(["session"], [account_values.c.session], ondelete="RESTRICT"),
    ForeignKeyConstraint(["instrument_id"], [instruments.c.instrument_id], ondelete="RESTRICT"),
    CheckConstraint("quantity > 0", name="quantity_positive"),
    CheckConstraint("price > 0 AND price < 'NaN'", name="price_positive"),
)

liquidations = Table(
    "liquidations",
    metadata,
    # A trigger refuses a new one while another has no result.
    Column("liquidation_key", String(64), primary_key=True),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("person", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("policy", JSON, nullable=False),
    Column("positions", JSON, nullable=False),
    Column("gross", Float(precision=53), nullable=False),
    # NULL if the VaR could not be measured.
    Column("exposure_before", JSON(none_as_null=True), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("liquidation_key ~ '^[0-9a-f]{64}$'", name="liquidation_key_format"),
    CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
    CheckConstraint(
        "json_typeof(policy) = 'object' AND json_typeof(positions) = 'object' "
        "AND (exposure_before IS NULL OR json_typeof(exposure_before) = 'object')",
        name="json_objects",
    ),
    CheckConstraint("gross >= 0 AND gross < 'Infinity'", name="gross_nonnegative"),
)

liquidation_results = Table(
    "liquidation_results",
    metadata,
    # The liquidation is the primary key, so it ends only once.
    Column(
        "liquidation_key",
        String(64),
        ForeignKey(liquidations.c.liquidation_key, ondelete="RESTRICT"),
        primary_key=True,
    ),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("outcome", String(16), nullable=False),
    Column("reason", Text, nullable=False),
    Column("gross", Float(precision=53), nullable=False),
    Column("exposure_after", JSON(none_as_null=True), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("outcome IN ('completed', 'failed')", name="outcome_known"),
    CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
    CheckConstraint("gross >= 0 AND gross < 'Infinity'", name="gross_nonnegative"),
    CheckConstraint(
        "exposure_after IS NULL OR json_typeof(exposure_after) = 'object'", name="exposure_object"
    ),
)

simulated_broker_states = Table(
    "simulated_broker_states",
    metadata,
    Column("position", Integer, primary_key=True, autoincrement=False),
    Column("session", DateTime(timezone=True), nullable=False),
    Column("state", JSON, nullable=False),
    Column("state_key", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("position >= 0", name="position_nonnegative"),
    CheckConstraint("state_key ~ '^[0-9a-f]{64}$'", name="state_key_format"),
    CheckConstraint("json_typeof(state) = 'object'", name="state_object"),
)
