# Stage 9 Run Record Contract

Schema revision: `20261231_12` (revises `20261231_11`). Table metadata: `backtesting/tables.py`.
What a record means: `backtesting/contracts.py`. Writer, reader and digests:
`backtesting/harness/records.py`.

A walk-forward run stores its results in the tables of Stages 1 to 8, in a database of its own.
Stage 9 adds one table that says how far the run is and what each step did. Rows are only added; the
trigger of Stage 8 refuses every change. Timestamps are timezone-aware UTC. The table also exists in
the database of the daily commands, where it stays empty.

## `backtest_steps`

One row for each decision date and step.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `as_of` | `TIMESTAMPTZ` | no | The close of the decision date. Primary key, with `step`. |
| `step` | `VARCHAR(16)` | no | `prices`, `features`, `regimes`, `account`, `forecasts`, `scenarios`, `portfolio`, `risk_check` or `orders`, in this order. |
| `outcome` | `VARCHAR(16)` | no | `done`, `fallback` (without something that is normally used) or `blocked` (a rule did not allow it). |
| `digest` | `VARCHAR(64)` | no | SHA-256 of what the step stored, see below. |
| `reason` | `TEXT` | yes | Why the outcome is not `done`; null exactly when it is. |
| `settings_hash` | `VARCHAR(64)` | no | SHA-256 of every setting that can change a result. A run cannot go on with others. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time, `now()`. |

| Name | Definition |
| --- | --- |
| `ck_backtest_steps_step_known`, `..._outcome_known` | Known names. |
| `ck_backtest_steps_digest_format`, `..._settings_hash_format` | `^[0-9a-f]{64}$`. |
| `ck_backtest_steps_reason_present` | A reason exactly when the outcome is not `done`. |
| `ck_backtest_steps_reason_nonblank` | The reason is not blank. |

## Digest

It covers the rows of the step's tables that belong to the time after the previous decision date, up
to this one. It is computed from the tables, not from what a step returned. Two runs that stored the
same therefore have the same digests, also if one of them was interrupted.

| Step | Tables | A row belongs to |
| --- | --- | --- |
| `prices` | `ohlcv_bars`, `corporate_actions` | `bar_end_at`, `effective_date` |
| `features` | `feature_values` | `bar_end_at` |
| `regimes` | `regime_models`, `regime_history` | `trained_through`, `bar_end_at` |
| `account`, `orders` | Every table of Stage 8, and the trips and resets of the kill switch | `session`, `decided_at` for an order |
| `forecasts` | `forecast_models`, `forecasts` | `trained_through`, `bar_end_at` |
| `scenarios` | `scenario_runs`, `scenario_summaries` | `as_of` of the run |
| `portfolio` | `portfolio_runs`, `portfolio_weights` | `as_of` of the run |
| `risk_check` | `risk_decisions`, `risk_measures`, `risk_checks` | `as_of` of the portfolio |

`account` and `orders` write to the same tables at different times: the digest of `orders` also
contains what `account` did.

**Left out:**

- `created_at`, `updated_at` and `ingestion_run_id`: when a row was stored, and by which load.
- `ohlcv_bars.quality_flags`: a bar is flagged by comparing it with others of the same load.
- `simulated_broker_states.state`: it contains every order ever sent. `state_key` is its hash and
  is covered.

The rows are read in the order of their primary key and written as JSON: numbers with all their
digits, times in UTC. A test fails if a table is added that no step covers.

**The leakage tests** compare these records between three databases: the one of the main run, and
the same name with `_blind` and `_changed`. The last one does not hold the prices of the raw files
after 2020-03-09. Its `ingestion_runs.adapter_version` says so with `changed-after-2020-03-09`, and
no other run can use it.

## Unfinished runs

- **Order:** the records are always the first ones of the planned dates and steps, without a gap.
- **Interruption:** a step stores its results first and its record last. If only the results are
  there, the step is done again. It finds what is stored, adds what is missing, and leaves the same
  record.
- **One run at a time:** a run holds the advisory lock `20261231`. It ends with the connection, so a
  killed process does not leave it behind.
