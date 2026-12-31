# Stage 8 Trading State and Simulated Account Contract

Schema revision: `20261231_11` (revises `20261228_10`). Table metadata: `risk_engine/tables.py` for
the trading state and `execution_engine/tables.py` for everything else. Identities:
`risk_engine/trading_state.py` and `execution_engine/contracts.py`. Writers and readers:
`risk_engine/persistence.py` and `execution_engine/persistence.py`.

Stage 8 stores whether trading is allowed, every order with the approval behind it, what became of
the order, and the simulated account at every close. Rows are only added. Timestamps are
timezone-aware UTC. Money is in US dollars with four decimals (`NUMERIC(20,4)`), so sums are exact.
Prices that only describe the market are `DOUBLE PRECISION`. Quantities are whole shares.

## Identity

Each key is the SHA-256 of:

- **`event_key`:** every field of an entry of the trading state, each preceded by its length;
- **`approval_key`:** canonical JSON of `purpose`, `source_key`, `session`, `state_position`,
  `findings`, `person` and `reason`;
- **`order_key`:** canonical JSON of `instrument_id`, `side`, `quantity`, `purpose`, `algorithm`,
  `decided_at`, `decision_price` and `source_key`;
- **`liquidation_key`:** canonical JSON of what was started, see `execution_engine/liquidation.py`;
- **`state_key`:** canonical JSON of the `position`, `session` and `state` of a broker record.

Reading recomputes the key. Rows without a key are compared with others: the fills of an order with
its last event, and an account with its cash and positions. If something does not match, reading
raises.

## Tables

Every table also has `created_at` (`TIMESTAMPTZ`, not null, `now()`): the insert time. Columns named
`..._key` must match `^[0-9a-f]{64}$`, except where a foreign key already ensures it. Texts that say
who or why must not be blank. Foreign keys are `ON DELETE RESTRICT`.

### `trading_state_events`

The log of the trading state. The last entry is the state. Without an entry, nothing may trade.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `position` | `INTEGER` | no | Primary key. Counts the entries from 0, without a gap. |
| `state` | `VARCHAR(16)` | no | `active`, `halted` or `liquidating` from this entry on. |
| `cause` | `VARCHAR(32)` | no | `opened`, `kill_switch`, `manual_halt`, `reconciliation`, `liquidation_started`, `liquidation_completed`, `liquidation_failed` or `recovery`. |
| `session` | `TIMESTAMPTZ` | no | The close at which it happened. A trip that is found late has an earlier one than the entry before. |
| `reason` | `TEXT` | no | Why, in words. |
| `person` | `TEXT` | yes | Who decided it, as given. Required for `manual_halt`, `liquidation_started` and `recovery`. |
| `trip_key` | `VARCHAR(64)` | yes | The trip in `kill_switch_trips`. Required for `kill_switch`. |
| `event_key` | `VARCHAR(64)` | no | Identity described above. |

| Name | Definition |
| --- | --- |
| `ck_trading_state_events_person_present`, `..._trip_present` | The two requirements above. |
| `ck_trading_state_events_state_known`, `..._cause_known` | Known names. |

### `execution_approvals`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `approval_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `purpose` | `VARCHAR(16)` | no | `rebalance`, `risk_reduction` or `liquidation`. |
| `source_key` | `VARCHAR(64)` | no | Where the orders come from: the portfolio of a rebalance, the authorization of a risk reduction, or the liquidation. Not a foreign key, because it can refer to different tables. |
| `session` | `TIMESTAMPTZ` | no | The close at which it was given. |
| `state_position` | `INTEGER` | no | The entry of `trading_state_events` under which it was given. |
| `findings` | `JSON` | no | A list of what was checked, in words. `JSON`, not `JSONB`, because `JSONB` would rewrite it. |
| `person`, `reason` | `TEXT` | yes | Who authorized it and why. Null for a rebalance, which the risk engine accepted. |

| Name | Definition |
| --- | --- |
| `uq_execution_approvals_purpose_source_key` | A source is approved once, so no portfolio is bought twice. |
| `ck_execution_approvals_authorization_present` | `person` and `reason` are present exactly when the purpose is not `rebalance`. |
| `ck_execution_approvals_purpose_known`, `..._findings_array` | A known name; a JSON list. |

### `execution_orders`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `order_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `approval_key` | `VARCHAR(64)` | no | The approval. No order exists without one. |
| `number` | `BIGINT` | no | Counts all orders from 0 in the order in which they were sent. Unique. |
| `instrument_id` | `BIGINT` | no | The ETF, in `instruments`. |
| `side` | `VARCHAR(4)` | no | `buy` or `sell`. |
| `quantity` | `BIGINT` | no | Shares, at least one. |
| `purpose`, `source_key` | `VARCHAR` | no | Those of the approval. |
| `algorithm` | `VARCHAR(16)` | no | `vwap`, `twap` or `almgren_chriss`. |
| `decided_at` | `TIMESTAMPTZ` | no | The close at which it was decided. It trades from the next session on. |
| `decision_price` | `DOUBLE PRECISION` | no | That close, which slippage is measured against. |

| Name | Definition |
| --- | --- |
| `uq_execution_orders_source_key_instrument_id` | One order per source and instrument. |
| `ck_execution_orders_only_a_rebalance_buys` | Risk reductions and liquidations only sell. |
| `ck_execution_orders_quantity_positive`, `..._decision_price_positive`, `..._number_nonnegative` | Also reject `NaN` and infinity. |

### `execution_order_events`

What became of an order. An order without a second event is open, also if it is partly filled.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `order_key` | `VARCHAR(64)` | no | The order. |
| `position` | `INTEGER` | no | 0 for `submitted`, 1 for the end. |
| `event` | `VARCHAR(16)` | no | `submitted`, `filled` or `cancelled`. |
| `session` | `TIMESTAMPTZ` | no | The close or session at which it happened. |
| `filled` | `BIGINT` | no | Shares filled by then. |
| `reason` | `TEXT` | yes | Why it was cancelled; null for the other events. |

| Name | Definition |
| --- | --- |
| `pk_execution_order_events` | Primary key `(order_key, position)`. |
| `ck_execution_order_events_one_start_one_end` | With the primary key: submitted once and ended at most once. |
| `ck_execution_order_events_filled_range`, `..._cancellation_explained` | Nothing is filled at the start; only a cancellation has a reason, and always one. |

### `execution_fills`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `order_key` | `VARCHAR(64)` | no | The order, which also says the instrument and the side. |
| `session` | `TIMESTAMPTZ` | no | The session in which it traded, by its close. |
| `interval` | `INTEGER` | no | Interval of the session, from 0. |
| `quantity` | `BIGINT` | no | Shares, at least one. |
| `price` | `NUMERIC(20,4)` | no | Paid or received per share, after all costs. |
| `market_price` | `DOUBLE PRECISION` | no | Price of the interval without the order's own cost. |

Primary key `(order_key, session, interval)`. All values are positive; `NaN` and infinity are
rejected.

### `account_cash_movements`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `session` | `TIMESTAMPTZ` | no | When it arrived. |
| `kind` | `VARCHAR(16)` | no | `deposit` or `dividend`. |
| `amount` | `NUMERIC(20,4)` | no | All cash of this kind in the session, not negative. |

Primary key `(session, kind)`. Cash from trades is not repeated here, because it follows from the
fills.

### `account_splits`

A held position that was counted in new shares after a split.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `session` | `TIMESTAMPTZ` | no | The session that was settled then. The conversion comes before its dividends and fills. |
| `instrument_id` | `BIGINT` | no | The ETF, in `instruments`. |
| `ratio` | `NUMERIC(30,10)` | no | New shares for each old one, as in `corporate_actions`: 2 for a split of 2:1, 0.125 for a reverse split of 1:8. Several splits are multiplied. |
| `shares_before` | `BIGINT` | no | Shares held in our books before, at least one. |
| `shares_after` | `BIGINT` | no | Whole new shares; 0 if only a fraction was left. |
| `cash` | `NUMERIC(20,4)` | no | Paid for the fraction of a share, at the last close per new share. |

Primary key `(session, instrument_id)`. The ratio is positive and the other two amounts are not
negative.

### `account_values` and `account_positions`

The account after each close, as it was compared with the broker.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `account_values.session` | `TIMESTAMPTZ` | no | Primary key: the close. |
| `account_values.cash` | `NUMERIC(20,4)` | no | Cash, not negative. |
| `account_values.value` | `NUMERIC(20,4)` | no | Cash plus all positions. It repeats what follows from the rest, so an edit is noticed. |
| `account_positions.session`, `.instrument_id` | `TIMESTAMPTZ`, `BIGINT` | no | Primary key: the close and the ETF. |
| `account_positions.quantity` | `BIGINT` | no | Shares held, at least one. |
| `account_positions.price` | `NUMERIC(20,4)` | no | The close of the ETF. |

### `liquidations` and `liquidation_results`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `liquidations.liquidation_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `liquidations.session` | `TIMESTAMPTZ` | no | The close at which it was started. |
| `liquidations.person`, `.reason` | `TEXT` | no | Who started it and why. |
| `liquidations.policy` | `JSON` | no | The `execution_engine.liquidation` settings it follows. |
| `liquidations.positions` | `JSON` | no | Shares held at the start, by `instrument_id`. |
| `liquidations.gross` | `DOUBLE PRECISION` | no | Their value in dollars. |
| `liquidations.exposure_before` | `JSON` | yes | `gross`, `var` and `cvar` in dollars at the start; null if the VaR could not be measured. |
| `liquidation_results.liquidation_key` | `VARCHAR(64)` | no | Primary key: a liquidation ends once. |
| `liquidation_results.session` | `TIMESTAMPTZ` | no | The close at which it ended. |
| `liquidation_results.outcome` | `VARCHAR(16)` | no | `completed` or `failed`. |
| `liquidation_results.reason` | `TEXT` | no | Why, in words. |
| `liquidation_results.gross` | `DOUBLE PRECISION` | no | Value of what is still held. |
| `liquidation_results.exposure_after` | `JSON` | yes | As `exposure_before`, at the end. |

A liquidation without a result is open. There is at most one.

### `simulated_broker_states`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `position` | `INTEGER` | no | Primary key. The largest one is the present record. |
| `session` | `TIMESTAMPTZ` | no | The session or close that it belongs to. |
| `state` | `JSON` | no | The broker's whole record of cash, positions and orders. |
| `state_key` | `VARCHAR(64)` | no | Identity described above. |

## Triggers

They work on plain SQL as well, so no program can go around them by accident.

| Function | Tables | Rule |
| --- | --- | --- |
| `refuse_row_change` | all of Stage 8, and `risk_decisions`, `risk_measures`, `risk_checks`, `kill_switch_trips`, `kill_switch_resets` of Stage 7 | A row can be neither updated nor deleted. |
| `check_trading_state_event` | `trading_state_events` | A new entry has the next position, and its cause leads from the last state to the new one as in `TRANSITIONS`. A recovery is not dated before the last entry and needs every trip to be reset. |
| `check_execution_approval`, `check_execution_order`, `check_execution_fill` | `execution_approvals`, `execution_orders`, `execution_fills` | See below. |
| `check_liquidation` | `liquidations` | No other liquidation is open. |

A new approval, order or fill is refused unless its purpose is allowed now: `rebalance` needs the
state `active` and every trip of the kill switch reset, `risk_reduction` needs `active` or `halted`,
and `liquidation` needs `liquidating`. Beyond that:

- an approval names the last entry of the trading state. The source of a `rebalance` is a portfolio
  that `risk_decisions` has as `accepted` or `accepted_reducing_risk`, and that of a `liquidation` is
  the open one;
- an order has the `purpose` and `source_key` of its approval, the state has not changed since, and
  both are stored in one transaction, so nobody can add an order later that was not checked;
- a fill belongs to an order that has not ended, and all fills together are not more than the order.

Each refusal is a `check_violation`. The functions use the tables of the schema `public`, whatever
the `search_path` of the session is.

## Writes

- `TradingStateRepository.locked()` locks `trading_state_events` in `SHARE ROW EXCLUSIVE MODE` as the
  first statement of a transaction. Until it ends, nobody else can add an entry, not even with plain
  SQL. Reading stays possible. Everything written in between is stored together or not at all.
- `RiskRepository.save_trip` takes the same lock first. If the log has an entry, it adds the cause
  `kill_switch` in the same transaction. Before the account is opened it stores only the trip.
- The triggers on approvals, orders, fills and liquidations take the same lock, so an order waits for a halt that is
  not committed yet. They need the isolation level `READ COMMITTED`, the default, because others
  would go on reading the state from before the lock.
- `save_approval` stores the approval with its orders and their first events. A second approval of
  the same purpose and source raises.
- `save_fills` and `save_cancellation` refuse an order that is no longer open, and more shares than
  it has left.
- `save_split` converts what our own books hold. The broker converts its position itself, so the
  comparison afterwards is one of two records.
- `save_account` needs a later close than the last one.

## Reads

- `locked()` and `current()` follow the log from its first entry. An edited entry, a gap or a change
  that is not allowed raises `TradingStateUnreadable`, and nothing may trade.
- `orders()` returns our orders in the order of sending, and `open_only` only those that can still
  trade.
- `books()` adds up cash and positions from `account_cash_movements`, `execution_fills` and
  `account_splits`. A split adds `shares_after - shares_before` and its cash.
- `split_since(session)` returns the ETFs that were converted after a close.
- `read_account(engine, as_of)` returns the account at every stored close up to `as_of`, or `None` if
  it was not open by then. Later closes are never returned.
- `open_liquidation()` returns the liquidation without a result, or `None`.

## Known limits

- **The owner of the database can do anything.** Whoever may alter the tables can switch the triggers
  off, and `TRUNCATE` empties a table without calling them. The triggers prevent mistakes and
  programs that go around the gate. They do not stop an administrator.
- **A missing last row cannot be noticed.** Without its last entry the log still looks complete. Only
  the trigger prevents the deletion.
- **Not every edit is noticed on reading.** The price of a fill or an amount of cash has no key, and
  neither has the quantity of a fill while its order is open. Such an edit changes our books, so it
  shows when they are compared with the broker's.
- **A reset and a recovery are taken at their word.** The database wants every trip to be reset
  before trading recovers. Whether the conditions of `risk_engine/recovery.py` were met is checked
  only by the code.
- **A missing close is not noticed.** `read_account` returns what was stored. `settle` stores one
  close for each session, in order.
- **A downgrade deletes the account.** Orders, fills and the trading state are lost.
