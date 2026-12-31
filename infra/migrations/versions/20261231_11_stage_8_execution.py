"""Create the trading state and the simulated account of Stage 8, with triggers that guard them.

The decisions and kill switch events of Stage 7 can no longer be changed or deleted either.

Revision ID: 20261231_11
Revises: 20261228_10
Create Date: 2026-12-31
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261231_11"
down_revision: str | Sequence[str] | None = "20261228_10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# In an order in which each table comes after those it refers to.
TABLES = (
    "trading_state_events",
    "execution_approvals",
    "execution_orders",
    "execution_order_events",
    "execution_fills",
    "account_cash_movements",
    "account_splits",
    "account_values",
    "account_positions",
    "liquidations",
    "liquidation_results",
    "simulated_broker_states",
)
# Older tables whose rows are only added as well. They stay when this revision is taken back.
RISK_TABLES = (
    "risk_decisions",
    "risk_measures",
    "risk_checks",
    "kill_switch_trips",
    "kill_switch_resets",
)

# The functions below look only at the tables of this schema. Otherwise a temporary table with the
# same name, or another search_path of the session, would be read instead.
SETUP = "LANGUAGE plpgsql SET search_path = public, pg_temp"

# Rows are only added. TRUNCATE is not covered, because the tests empty the tables with it.
REFUSE_ROW_CHANGE = """
CREATE FUNCTION refuse_row_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'rows of % are only added, never changed or deleted', TG_TABLE_NAME
        USING ERRCODE = 'check_violation';
END;
$$
"""

# Waits until no other transaction is changing the trading state, and keeps others from doing so
# until this one ends. The lock only helps if the state is read after it, so transactions that go on
# reading an older snapshot are refused.
LOCK_TRADING_STATE = f"""
CREATE FUNCTION lock_trading_state() RETURNS void {SETUP} AS $$
BEGIN
    IF current_setting('transaction_isolation') IN ('repeatable read', 'serializable') THEN
        RAISE EXCEPTION 'orders and liquidations need the isolation level READ COMMITTED'
            USING ERRCODE = 'check_violation';
    END IF;
    LOCK TABLE trading_state_events IN SHARE ROW EXCLUSIVE MODE;
END;
$$
"""

# Also waits for a trip that another transaction has inserted but not committed. Whoever needs the
# trading state locks it before this, so no two transactions can wait for each other.
HAS_OPEN_TRIP = f"""
CREATE FUNCTION has_open_trip() RETURNS boolean {SETUP} AS $$
BEGIN
    LOCK TABLE kill_switch_trips IN SHARE MODE;
    RETURN EXISTS (
        SELECT 1
        FROM kill_switch_trips AS trips
        WHERE NOT EXISTS (
            SELECT 1 FROM kill_switch_resets AS resets WHERE resets.trip_key = trips.trip_key
        )
    );
END;
$$
"""

# Locks the trading state and refuses a purpose that it does not allow, so also one that is NULL.
REQUIRE_ALLOWED_PURPOSE = f"""
CREATE FUNCTION require_allowed_purpose(wanted text) RETURNS void {SETUP} AS $$
DECLARE
    last_state text;
BEGIN
    PERFORM lock_trading_state();
    SELECT events.state INTO last_state
    FROM trading_state_events AS events
    ORDER BY events.position DESC
    LIMIT 1;
    IF ((wanted, last_state) IN (
        ('rebalance', 'active'),
        ('risk_reduction', 'active'),
        ('risk_reduction', 'halted'),
        ('liquidation', 'liquidating')
    )) IS NOT TRUE THEN
        RAISE EXCEPTION 'a % order is not allowed while trading is %',
            wanted, coalesce(last_state, 'not opened')
            USING ERRCODE = 'check_violation';
    END IF;
    IF wanted = 'rebalance' AND has_open_trip() THEN
        RAISE EXCEPTION 'a rebalance is not allowed while the kill switch is tripped'
            USING ERRCODE = 'check_violation';
    END IF;
END;
$$
"""

# The pairs are those of TRANSITIONS in risk_engine/trading_state.py, compared by a test. Two
# inserts at the same moment want the same position, so the primary key stops the second one.
CHECK_TRADING_STATE_EVENT = f"""
CREATE FUNCTION check_trading_state_event() RETURNS trigger {SETUP} AS $$
DECLARE
    last_position integer;
    last_state text;
    last_session timestamptz;
BEGIN
    SELECT events.position, events.state, events.session
    INTO last_position, last_state, last_session
    FROM trading_state_events AS events
    ORDER BY events.position DESC
    LIMIT 1;
    IF NEW.position IS DISTINCT FROM coalesce(last_position + 1, 0) THEN
        RAISE EXCEPTION 'the next entry of the trading state must have position %, not %',
            coalesce(last_position + 1, 0), NEW.position
            USING ERRCODE = 'check_violation';
    END IF;
    IF NOT EXISTS (
        SELECT 1
        FROM (VALUES
            ('opened', NULL, 'active'),
            ('kill_switch', 'active', 'halted'),
            ('kill_switch', 'halted', 'halted'),
            ('kill_switch', 'liquidating', 'liquidating'),
            ('manual_halt', 'active', 'halted'),
            ('manual_halt', 'liquidating', 'halted'),
            ('reconciliation', 'active', 'halted'),
            ('reconciliation', 'halted', 'halted'),
            ('reconciliation', 'liquidating', 'halted'),
            ('liquidation_started', 'halted', 'liquidating'),
            ('liquidation_completed', 'liquidating', 'halted'),
            ('liquidation_failed', 'liquidating', 'halted'),
            ('recovery', 'halted', 'active')
        ) AS allowed (cause, state_before, state_after)
        WHERE allowed.cause = NEW.cause
            AND allowed.state_before IS NOT DISTINCT FROM last_state
            AND allowed.state_after = NEW.state
    ) THEN
        RAISE EXCEPTION '% cannot lead from % to %',
            NEW.cause, coalesce(last_state, 'not opened'), NEW.state
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.cause = 'recovery' AND NEW.session < last_session THEN
        RAISE EXCEPTION 'a recovery must not be dated before the last change'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.cause = 'recovery' AND has_open_trip() THEN
        RAISE EXCEPTION 'a recovery needs every trip of the kill switch to be reset'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$
"""

# The second lock on the door: the gate checks the same before it sends an order. An approval cannot
# be changed later, so its orders need no second look at the risk engine's verdict.
CHECK_EXECUTION_APPROVAL = f"""
CREATE FUNCTION check_execution_approval() RETURNS trigger {SETUP} AS $$
BEGIN
    PERFORM require_allowed_purpose(NEW.purpose);
    IF NEW.state_position IS DISTINCT FROM (
        SELECT max(events.position) FROM trading_state_events AS events
    ) THEN
        RAISE EXCEPTION 'an approval must be given under the last entry of the trading state'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.purpose = 'rebalance' AND NOT EXISTS (
        SELECT 1
        FROM risk_decisions AS decisions
        WHERE decisions.portfolio_key = NEW.source_key
            AND decisions.outcome IN ('accepted', 'accepted_reducing_risk')
    ) THEN
        RAISE EXCEPTION 'the risk engine has not accepted the portfolio %', NEW.source_key
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.purpose = 'liquidation' AND NOT EXISTS (
        SELECT 1
        FROM liquidations AS started
        WHERE started.liquidation_key = NEW.source_key
            AND NOT EXISTS (
                SELECT 1 FROM liquidation_results AS results
                WHERE results.liquidation_key = started.liquidation_key
            )
    ) THEN
        RAISE EXCEPTION 'there is no open liquidation %', NEW.source_key
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$
"""

# now() is the start of the transaction, so an equal created_at means that the approval is of this
# one. Nobody can then add an order later that was not checked when the approval was given.
CHECK_EXECUTION_ORDER = f"""
CREATE FUNCTION check_execution_order() RETURNS trigger {SETUP} AS $$
DECLARE
    approval execution_approvals%ROWTYPE;
BEGIN
    PERFORM require_allowed_purpose(NEW.purpose);
    SELECT * INTO approval
    FROM execution_approvals AS approvals
    WHERE approvals.approval_key = NEW.approval_key;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'an order needs a stored approval'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.purpose IS DISTINCT FROM approval.purpose
        OR NEW.source_key IS DISTINCT FROM approval.source_key THEN
        RAISE EXCEPTION 'the purpose and the source of an order must be those of its approval'
            USING ERRCODE = 'check_violation';
    END IF;
    IF approval.state_position IS DISTINCT FROM (
        SELECT max(events.position) FROM trading_state_events AS events
    ) THEN
        RAISE EXCEPTION 'the trading state has changed since the order was approved'
            USING ERRCODE = 'check_violation';
    END IF;
    IF approval.created_at IS DISTINCT FROM now() THEN
        RAISE EXCEPTION 'an order must be stored in the same transaction as its approval'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$
"""

# An order that is still open must not trade either once the state forbids it.
CHECK_EXECUTION_FILL = f"""
CREATE FUNCTION check_execution_fill() RETURNS trigger {SETUP} AS $$
DECLARE
    filled_order execution_orders%ROWTYPE;
BEGIN
    SELECT * INTO filled_order
    FROM execution_orders AS orders
    WHERE orders.order_key = NEW.order_key;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'a fill needs a stored order'
            USING ERRCODE = 'check_violation';
    END IF;
    PERFORM require_allowed_purpose(filled_order.purpose);
    IF EXISTS (
        SELECT 1
        FROM execution_order_events AS ends
        WHERE ends.order_key = NEW.order_key AND ends.position > 0
    ) THEN
        RAISE EXCEPTION 'an order that has ended cannot be filled'
            USING ERRCODE = 'check_violation';
    END IF;
    IF NEW.quantity > filled_order.quantity - (
        SELECT coalesce(sum(fills.quantity), 0)
        FROM execution_fills AS fills
        WHERE fills.order_key = NEW.order_key
    ) THEN
        RAISE EXCEPTION 'the fills of an order must not be more than the order'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$
"""

CHECK_LIQUIDATION = f"""
CREATE FUNCTION check_liquidation() RETURNS trigger {SETUP} AS $$
BEGIN
    PERFORM lock_trading_state();
    IF EXISTS (
        SELECT 1
        FROM liquidations AS started
        WHERE NOT EXISTS (
            SELECT 1 FROM liquidation_results AS results
            WHERE results.liquidation_key = started.liquidation_key
        )
    ) THEN
        RAISE EXCEPTION 'another liquidation has not ended yet'
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END;
$$
"""

FUNCTIONS = {
    "refuse_row_change": REFUSE_ROW_CHANGE,
    "lock_trading_state": LOCK_TRADING_STATE,
    "has_open_trip": HAS_OPEN_TRIP,
    "require_allowed_purpose": REQUIRE_ALLOWED_PURPOSE,
    "check_trading_state_event": CHECK_TRADING_STATE_EVENT,
    "check_execution_approval": CHECK_EXECUTION_APPROVAL,
    "check_execution_order": CHECK_EXECUTION_ORDER,
    "check_execution_fill": CHECK_EXECUTION_FILL,
    "check_liquidation": CHECK_LIQUIDATION,
}
CHECKED_INSERTS = {
    "trading_state_events": "check_trading_state_event",
    "execution_approvals": "check_execution_approval",
    "execution_orders": "check_execution_order",
    "execution_fills": "check_execution_fill",
    "liquidations": "check_liquidation",
}


def upgrade() -> None:
    op.create_table(
        "trading_state_events",
        sa.Column("position", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("cause", sa.String(length=32), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("person", sa.Text(), nullable=True),
        sa.Column("trip_key", sa.String(length=64), nullable=True),
        sa.Column("event_key", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("position >= 0", name="position_nonnegative"),
        sa.CheckConstraint("state IN ('active', 'halted', 'liquidating')", name="state_known"),
        sa.CheckConstraint(
            "cause IN ('opened', 'kill_switch', 'manual_halt', 'reconciliation', "
            "'liquidation_started', 'liquidation_completed', 'liquidation_failed', "
            "'recovery')",
            name="cause_known",
        ),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
        sa.CheckConstraint(
            "person IS NOT NULL OR NOT (cause IN ('liquidation_started', 'manual_halt', "
            "'recovery'))",
            name="person_present",
        ),
        sa.CheckConstraint("cause <> 'kill_switch' OR trip_key IS NOT NULL", name="trip_present"),
        sa.CheckConstraint("event_key ~ '^[0-9a-f]{64}$'", name="event_key_format"),
        sa.ForeignKeyConstraint(
            ["trip_key"],
            ["kill_switch_trips.trip_key"],
            name="fk_trading_state_events_trip_key_kill_switch_trips",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("position", name="pk_trading_state_events"),
    )
    op.create_table(
        "execution_approvals",
        sa.Column("approval_key", sa.String(length=64), nullable=False),
        sa.Column("purpose", sa.String(length=16), nullable=False),
        sa.Column("source_key", sa.String(length=64), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("state_position", sa.Integer(), nullable=False),
        sa.Column("findings", sa.JSON(), nullable=False),
        sa.Column("person", sa.Text(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("approval_key ~ '^[0-9a-f]{64}$'", name="approval_key_format"),
        sa.CheckConstraint("source_key ~ '^[0-9a-f]{64}$'", name="source_key_format"),
        sa.CheckConstraint(
            "purpose IN ('rebalance', 'risk_reduction', 'liquidation')", name="purpose_known"
        ),
        sa.CheckConstraint("json_typeof(findings) = 'array'", name="findings_array"),
        sa.CheckConstraint(
            "(purpose = 'rebalance') = (person IS NULL) AND (person IS NULL) = (reason IS NULL)",
            name="authorization_present",
        ),
        sa.CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.ForeignKeyConstraint(
            ["state_position"],
            ["trading_state_events.position"],
            name="fk_execution_approvals_state_position_trading_state_events",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("approval_key", name="pk_execution_approvals"),
        sa.UniqueConstraint(
            "purpose", "source_key", name="uq_execution_approvals_purpose_source_key"
        ),
    )
    op.create_table(
        "execution_orders",
        sa.Column("order_key", sa.String(length=64), nullable=False),
        sa.Column("approval_key", sa.String(length=64), nullable=False),
        sa.Column("number", sa.BigInteger(), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("side", sa.String(length=4), nullable=False),
        sa.Column("quantity", sa.BigInteger(), nullable=False),
        sa.Column("purpose", sa.String(length=16), nullable=False),
        sa.Column("algorithm", sa.String(length=16), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("decision_price", sa.Float(precision=53), nullable=False),
        sa.Column("source_key", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("order_key ~ '^[0-9a-f]{64}$'", name="order_key_format"),
        sa.CheckConstraint("source_key ~ '^[0-9a-f]{64}$'", name="source_key_format"),
        sa.CheckConstraint("number >= 0", name="number_nonnegative"),
        sa.CheckConstraint("side IN ('buy', 'sell')", name="side_known"),
        sa.CheckConstraint(
            "purpose IN ('rebalance', 'risk_reduction', 'liquidation')", name="purpose_known"
        ),
        sa.CheckConstraint("side = 'sell' OR purpose = 'rebalance'", name="only_a_rebalance_buys"),
        sa.CheckConstraint(
            "algorithm IN ('vwap', 'twap', 'almgren_chriss')", name="algorithm_known"
        ),
        sa.CheckConstraint("quantity > 0", name="quantity_positive"),
        sa.CheckConstraint(
            "decision_price > 0 AND decision_price < 'Infinity'", name="decision_price_positive"
        ),
        sa.ForeignKeyConstraint(
            ["approval_key"],
            ["execution_approvals.approval_key"],
            name="fk_execution_orders_approval_key_execution_approvals",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_execution_orders_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("order_key", name="pk_execution_orders"),
        sa.UniqueConstraint("number", name="uq_execution_orders_number"),
        sa.UniqueConstraint(
            "source_key", "instrument_id", name="uq_execution_orders_source_key_instrument_id"
        ),
    )
    op.create_table(
        "execution_order_events",
        sa.Column("order_key", sa.String(length=64), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("event", sa.String(length=16), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("filled", sa.BigInteger(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("event IN ('submitted', 'filled', 'cancelled')", name="event_known"),
        sa.CheckConstraint(
            "position IN (0, 1) AND (event = 'submitted') = (position = 0)",
            name="one_start_one_end",
        ),
        sa.CheckConstraint(
            "filled >= 0 AND (event <> 'submitted' OR filled = 0) AND (event <> 'filled' "
            "OR filled > 0)",
            name="filled_range",
        ),
        sa.CheckConstraint(
            "(event = 'cancelled') = (reason IS NOT NULL)", name="cancellation_explained"
        ),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.ForeignKeyConstraint(
            ["order_key"],
            ["execution_orders.order_key"],
            name="fk_execution_order_events_order_key_execution_orders",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("order_key", "position", name="pk_execution_order_events"),
    )
    op.create_table(
        "execution_fills",
        sa.Column("order_key", sa.String(length=64), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("interval", sa.Integer(), nullable=False),
        sa.Column("quantity", sa.BigInteger(), nullable=False),
        sa.Column("price", sa.Numeric(20, 4), nullable=False),
        sa.Column("market_price", sa.Float(precision=53), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint('"interval" >= 0', name="interval_nonnegative"),
        sa.CheckConstraint("quantity > 0", name="quantity_positive"),
        sa.CheckConstraint("price > 0 AND price < 'NaN'", name="price_positive"),
        sa.CheckConstraint(
            "market_price > 0 AND market_price < 'Infinity'", name="market_price_positive"
        ),
        sa.ForeignKeyConstraint(
            ["order_key"],
            ["execution_orders.order_key"],
            name="fk_execution_fills_order_key_execution_orders",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("order_key", "session", "interval", name="pk_execution_fills"),
    )
    op.create_table(
        "account_cash_movements",
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("amount", sa.Numeric(20, 4), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("kind IN ('deposit', 'dividend')", name="kind_known"),
        sa.CheckConstraint("amount >= 0 AND amount < 'NaN'", name="amount_nonnegative"),
        sa.PrimaryKeyConstraint("session", "kind", name="pk_account_cash_movements"),
    )
    op.create_table(
        "account_splits",
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("ratio", sa.Numeric(30, 10), nullable=False),
        sa.Column("shares_before", sa.BigInteger(), nullable=False),
        sa.Column("shares_after", sa.BigInteger(), nullable=False),
        sa.Column("cash", sa.Numeric(20, 4), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("ratio > 0 AND ratio < 'NaN'", name="ratio_positive"),
        sa.CheckConstraint("shares_before > 0 AND shares_after >= 0", name="shares_range"),
        sa.CheckConstraint("cash >= 0 AND cash < 'NaN'", name="cash_nonnegative"),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_account_splits_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("session", "instrument_id", name="pk_account_splits"),
    )
    op.create_table(
        "account_values",
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cash", sa.Numeric(20, 4), nullable=False),
        sa.Column("value", sa.Numeric(20, 4), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("cash >= 0 AND cash < 'NaN'", name="cash_nonnegative"),
        sa.CheckConstraint("value > 0 AND value >= cash AND value < 'NaN'", name="value_range"),
        sa.PrimaryKeyConstraint("session", name="pk_account_values"),
    )
    op.create_table(
        "account_positions",
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("instrument_id", sa.BigInteger(), nullable=False),
        sa.Column("quantity", sa.BigInteger(), nullable=False),
        sa.Column("price", sa.Numeric(20, 4), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("quantity > 0", name="quantity_positive"),
        sa.CheckConstraint("price > 0 AND price < 'NaN'", name="price_positive"),
        sa.ForeignKeyConstraint(
            ["session"],
            ["account_values.session"],
            name="fk_account_positions_session_account_values",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["instrument_id"],
            ["instruments.instrument_id"],
            name="fk_account_positions_instrument_id_instruments",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("session", "instrument_id", name="pk_account_positions"),
    )
    op.create_table(
        "liquidations",
        sa.Column("liquidation_key", sa.String(length=64), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("person", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("policy", sa.JSON(), nullable=False),
        sa.Column("positions", sa.JSON(), nullable=False),
        sa.Column("gross", sa.Float(precision=53), nullable=False),
        sa.Column("exposure_before", sa.JSON(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("liquidation_key ~ '^[0-9a-f]{64}$'", name="liquidation_key_format"),
        sa.CheckConstraint("length(btrim(person)) > 0", name="person_nonblank"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.CheckConstraint(
            "json_typeof(policy) = 'object' AND json_typeof(positions) = 'object' AND "
            "(exposure_before IS NULL OR json_typeof(exposure_before) = 'object')",
            name="json_objects",
        ),
        sa.CheckConstraint("gross >= 0 AND gross < 'Infinity'", name="gross_nonnegative"),
        sa.PrimaryKeyConstraint("liquidation_key", name="pk_liquidations"),
    )
    op.create_table(
        "liquidation_results",
        sa.Column("liquidation_key", sa.String(length=64), nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("gross", sa.Float(precision=53), nullable=False),
        sa.Column("exposure_after", sa.JSON(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("outcome IN ('completed', 'failed')", name="outcome_known"),
        sa.CheckConstraint("length(btrim(reason)) > 0", name="reason_nonblank"),
        sa.CheckConstraint("gross >= 0 AND gross < 'Infinity'", name="gross_nonnegative"),
        sa.CheckConstraint(
            "exposure_after IS NULL OR json_typeof(exposure_after) = 'object'",
            name="exposure_object",
        ),
        sa.ForeignKeyConstraint(
            ["liquidation_key"],
            ["liquidations.liquidation_key"],
            name="fk_liquidation_results_liquidation_key_liquidations",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("liquidation_key", name="pk_liquidation_results"),
    )
    op.create_table(
        "simulated_broker_states",
        sa.Column("position", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("session", sa.DateTime(timezone=True), nullable=False),
        sa.Column("state", sa.JSON(), nullable=False),
        sa.Column("state_key", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("position >= 0", name="position_nonnegative"),
        sa.CheckConstraint("state_key ~ '^[0-9a-f]{64}$'", name="state_key_format"),
        sa.CheckConstraint("json_typeof(state) = 'object'", name="state_object"),
        sa.PrimaryKeyConstraint("position", name="pk_simulated_broker_states"),
    )
    for definition in FUNCTIONS.values():
        op.execute(definition)
    for table in (*RISK_TABLES, *TABLES):
        op.execute(
            f"CREATE TRIGGER keep_rows BEFORE UPDATE OR DELETE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION refuse_row_change()"
        )
    for table, function in CHECKED_INSERTS.items():
        op.execute(
            f"CREATE TRIGGER check_insert BEFORE INSERT ON {table} "
            f"FOR EACH ROW EXECUTE FUNCTION {function}()"
        )


def downgrade() -> None:
    # A table takes its triggers with it, and only then can the functions go.
    for table in reversed(TABLES):
        op.drop_table(table)
    for table in RISK_TABLES:
        op.execute(f"DROP TRIGGER keep_rows ON {table}")
    for function in reversed(FUNCTIONS):
        op.execute(f"DROP FUNCTION {function}")
