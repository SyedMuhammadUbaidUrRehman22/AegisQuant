# Stage 7 Risk Decision and Kill Switch Contract

Schema revisions: `20261228_09` (revises `20261228_08`) creates the tables, and `20261228_10` adds
the rule `input_data`. The trading state is in the
[Stage 8 data dictionary](stage_8_data_dictionary.md). Table metadata: `risk_engine/tables.py`.
Identities: `risk_engine/artifacts.py`. Writer and point-in-time reader:
`risk_engine/persistence.py`.

Stage 7 stores one decision per Stage 6 portfolio, accepted or vetoed, with the risk it measured and
every rule it checked. It also stores each trip of a kill switch and each reset. Rows are only
added. A decision takes about 20 small rows. Timestamps are timezone-aware UTC.

Units follow `risk_engine/contracts.py`: losses are positive decimals of portfolio value, so a `var`
of 0.025 is a loss of 2.5%, and nothing is annualized.

## Identity

Each key is the SHA-256 of canonical JSON (sorted keys, no whitespace, no `NaN`) over:

- **`decision_key`:** `portfolio_key`, `engine_version`, `settings`, every measure, and every check
  in its order;
- **`trip_key`:** `family_key`, `engine_version`, `session`, `drawdown`, `max_drawdown` and
  `data_hash`;
- **`reset_key`:** `trip_key`, `session`, `person` and `reason`.

Unlike Stage 6's weights, a VaR cannot be recomputed without the prices behind it. Results are
therefore part of the key. The `outcome` is not, because it follows from the checks. Every load
recomputes the key and the outcome, so an edited row raises.

## Tables

### `risk_decisions`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `portfolio_key` | `VARCHAR(64)` | no | The judged portfolio. As the primary key, it allows one decision only. |
| `decision_key` | `VARCHAR(64)` | no | Identity described above. |
| `engine_version` | `INTEGER` | no | Positive; raise it when a change to the code changes a decision or a trip. Version 2 added the rule `input_data`. Decisions of version 1 lack it and are refused on reading. From version 3 on, the real account decides what is held. |
| `settings` | `JSON` | no | Everything configured that the decision depends on: the `risk_engine` section, the `refit_interval_sessions` of the regime model and the `simulation` behind the Monte Carlo figures. `JSON`, not `JSONB`, because `JSONB` rewrites some numbers and would break recomputing the key. |
| `outcome` | `VARCHAR(32)` | no | `accepted`, `accepted_reducing_risk` (the VaR is above its limit, but VaR and CVaR are both below those of the current holdings) or `vetoed`. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time (`now()`). |

A decision is made for the close in the portfolio's `as_of`, which is stored in `portfolio_runs`.

| Name | Definition |
| --- | --- |
| `pk_risk_decisions` | Primary key `(portfolio_key)`. |
| `fk_risk_decisions_portfolio_key_portfolio_runs` | References `portfolio_runs` `ON DELETE RESTRICT`. |
| `ck_risk_decisions_decision_key_format` | Matches `^[0-9a-f]{64}$`. |
| `ck_risk_decisions_version_positive`, `..._settings_object`, `..._outcome_known` | Version above zero; a JSON object; one of the three outcomes. |

### `risk_measures`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `portfolio_key` | `VARCHAR(64)` | no | The decision. |
| `holdings` | `VARCHAR(16)` | no | `proposed`: the judged weights. `held`: the current holdings at the same close; there are no such rows if nothing is held. |
| `method` | `VARCHAR(32)` | no | `scaled_historical` decides. `historical`, `parametric` and `monte_carlo` only inform. |
| `horizon_sessions` | `INTEGER` | no | Length of the period that the loss covers. Only one session decides. |
| `var` | `DOUBLE PRECISION` | no | Loss exceeded with a probability of one minus the `confidence` in the settings. |
| `cvar` | `DOUBLE PRECISION` | no | Average of the losses from `var` upwards. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time. |

| Name | Definition |
| --- | --- |
| `pk_risk_measures` | Primary key `(portfolio_key, holdings, method, horizon_sessions)`. |
| `fk_risk_measures_portfolio_key_risk_decisions` | References `risk_decisions` `ON DELETE RESTRICT`. |
| `ck_risk_measures_holdings_known`, `..._method_known`, `..._horizon_positive` | Known names; at least one session. |
| `ck_risk_measures_loss_range` | `var` and `cvar` between -1 and 1; also rejects `NaN`. |
| `ck_risk_measures_cvar_not_below_var` | `cvar` is at least `var`, up to rounding of 1e-12. |

### `risk_checks`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `portfolio_key` | `VARCHAR(64)` | no | The decision. |
| `position` | `INTEGER` | no | Order of the checks, from 0. |
| `rule` | `VARCHAR(32)` | no | `value_at_risk`, `instrument_weight`, `group_weight`, `kill_switch`, `regime_signal`, `regime_model` or `input_data`. Every decision has each rule at least once. |
| `subject` | `TEXT` | yes | The ETF or group that was measured; null for the whole portfolio. For `instrument_weight` it is the largest position. |
| `result` | `VARCHAR(16)` | no | `passed`, `warning` or `breached`. |
| `measured` | `DOUBLE PRECISION` | yes | The measured value: a loss, a share, a drawdown, sessions or missed refits. For `input_data` it is 1 if the data changed after the portfolio was stored, and 0 if not. Null if regimes are switched off or have no history. |
| `limit_value` | `DOUBLE PRECISION` | no | The largest value still allowed. (`limit` is a reserved word in SQL.) |
| `reason` | `TEXT` | no | The finding in words, as in the log. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time. |

| Name | Definition |
| --- | --- |
| `pk_risk_checks` | Primary key `(portfolio_key, position)`. |
| `fk_risk_checks_portfolio_key_risk_decisions` | References `risk_decisions` `ON DELETE RESTRICT`. |
| `ck_risk_checks_position_nonnegative`, `..._rule_known`, `..._result_known` | Position from 0; known names. |
| `ck_risk_checks_subject_nonblank`, `..._reason_nonblank` | Neither is blank. |
| `ck_risk_checks_measured_present` | Only the two regime rules may lack a measured value. |
| `ck_risk_checks_measured_finite`, `..._limit_finite` | Neither is infinite or `NaN`. |
| `ck_risk_checks_breach_recorded` | A value above its limit, by more than rounding of 1e-12, is a breach. |

The limits, measured values and reasons of a veto:

```sql
SELECT rule, subject, measured, limit_value, reason
FROM risk_checks
WHERE portfolio_key = :portfolio_key AND result = 'breached'
ORDER BY position;
```

### `kill_switch_trips`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `trip_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `family_key` | `VARCHAR(64)` | no | The simulated account, under its own key (`ACCOUNT_KEY` in `risk_engine/account.py`). Trips from before Stage 8 have the key of a strategy, as in `portfolio_runs`. It is not unique there, so it cannot be a foreign key. |
| `engine_version` | `INTEGER` | no | As in `risk_decisions`. |
| `session` | `TIMESTAMPTZ` | no | The first close at which the drawdown was above its limit. |
| `drawdown` | `DOUBLE PRECISION` | no | Fall from the peak at that close, after costs. |
| `max_drawdown` | `DOUBLE PRECISION` | no | The limit that was broken. |
| `data_hash` | `VARCHAR(64)` | no | SHA-256 of what the drawdown was computed from. For the account: every close and value from its opening to the trip. For a strategy: the returns from the cutoff of its first accepted portfolio to the trip. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time, which can be later than `session` if nothing ran in between. |

| Name | Definition |
| --- | --- |
| `pk_kill_switch_trips` | Primary key `(trip_key)`. |
| `uq_kill_switch_trips_family_key_session` | One trip per account or strategy and close. Its index also serves the reads. |
| `ck_kill_switch_trips_trip_key_format`, `..._family_key_format`, `..._data_hash_format` | Each matches `^[0-9a-f]{64}$`. |
| `ck_kill_switch_trips_version_positive` | Version above zero. |
| `ck_kill_switch_trips_drawdown_above_limit` | `drawdown` is above a positive `max_drawdown` and at most 1; also rejects `NaN`. |

### `kill_switch_resets`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `trip_key` | `VARCHAR(64)` | no | The trip that was reset. As the primary key, it allows one reset only. |
| `reset_key` | `VARCHAR(64)` | no | Identity described above. |
| `session` | `TIMESTAMPTZ` | no | The close from which drawdown is counted anew. Never before the trip; the code checks this, the database does not. |
| `person` | `TEXT` | no | Who reset it, as given. Nothing proves the name until there are logins (Stage 10). |
| `reason` | `TEXT` | no | Why. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time: when the person did it. |

| Name | Definition |
| --- | --- |
| `pk_kill_switch_resets` | Primary key `(trip_key)`. |
| `fk_kill_switch_resets_trip_key_kill_switch_trips` | References `kill_switch_trips` `ON DELETE RESTRICT`. |
| `ck_kill_switch_resets_reset_key_format` | Matches `^[0-9a-f]{64}$`. |
| `ck_kill_switch_resets_person_nonblank`, `..._reason_nonblank` | Neither is blank. |

## Writes

`python -m risk_engine check` writes decisions and `reset` writes resets. All three commands write a
trip if they find one, and so do `settle` and `submit` of `python -m execution_engine`:

- **What is held** is the simulated account of Stage 8, with its cash. Only the evaluation of
  Stage 7 still assumes that every accepted portfolio is bought in full at the next close.
- **Drawdown** is computed again for every session since the account was opened or last reset, so a
  trip is found even if nothing ran on that day. `check` stores it before it judges the portfolio.
- **The data** must be those behind the portfolio's `input_hash`. Otherwise the portfolio is vetoed,
  and its risk is measured with the present data. Regimes that arrived later are no change for a
  portfolio that had to do without them.
- **A reset** is part of a recovery, whose conditions are in `risk_engine/recovery.py`. One recovery
  resets all open trips, also those of strategies that are no longer configured, and makes the
  trading state `active`, in one transaction. Its `session` is the last close of the account, so no
  loss is skipped unseen.

The rules of the repository:

- `save_decision` writes a decision with its measures and checks in one transaction: either
  everything persists or nothing does. A decision is final. Saving the same one again adds nothing,
  and another one on the same portfolio raises.
- `save_trip` refuses a trip while an earlier one with the same `family_key` is not reset, and a
  trip that is not after the last reset. It locks the trading state first, so two runs at the same
  moment cannot both store one. Once the account is open, the trip also adds an entry to the
  trading state in the same transaction, so no trip is stored without stopping trading.
- `save_reset` of the locked trading state is the only way to store a reset, and only a recovery
  calls it. It needs a stored trip. A trip can be reset once; another reset of it raises.

## Reads

- `load_decision(portfolio_key)` returns the decision, or raises `KeyError` if the portfolio has not
  been judged.
- `is_accepted(portfolio_key)` returns `True`, `False` for a veto, or `None` if the portfolio has
  not been judged. Stage 6 uses it to refuse a new date before the last portfolio was judged.
- `latest_event(family_key, as_of)` returns what last happened to the switch of the account or of a
  strategy, as known at the close `as_of`. A reset means that drawdown is counted from its
  `session`. `None` means that the switch has never tripped. Later events are never returned.
- `open_trips(as_of)` returns the trips of the account and of all strategies that were not reset by
  `as_of`, oldest first. While there is one, every portfolio of every strategy is vetoed.

## Known limits

- **The owner of the database can do anything.** Since revision `20261231_11` a trigger refuses to
  change or delete a row of these tables, also with plain SQL. Whoever may alter the tables can switch
  it off. Reading an edited row then raises, unless its key was recomputed as well.
- **Deleted rows,** if the trigger was off. Without its decision a portfolio counts as not judged, and
  without its reset a switch stays tripped, so both block. A trip that halted trading cannot be
  deleted, because the log of the trading state refers to it. The deletion of an older one is not
  noticed on reading.
- **Today's limit reaches back.** Drawdown is computed again from the opening of the account or the
  last reset. After lowering `max_drawdown`, a past loss can trip the switch. A corrected price
  cannot, because the values of the account are stored.
- **Changed data cost a portfolio.** If a return changes between storing a portfolio and judging it,
  the portfolio is vetoed, however small the change is. Yahoo restates past prices at every
  dividend, so judge each portfolio before the next ingestion.
- **Nobody is called.** A trip is stored, logged and shown by the exit codes of `monitor`,
  `settle` and `status`. Nothing sends a message.

## Configuration

The `risk_engine` section of `config/base.yaml`. Instruments and lookback come from the
`monte_carlo` section and the trading cost from `portfolio_optimization`.

| Key | Default | Meaning |
| --- | --- | --- |
| `confidence` | `0.99` | Probability with which a loss stays within the VaR. |
| `max_var` | `0.025` | Largest one-day VaR. |
| `max_weight` | `0.25` | Largest share of one ETF. |
| `groups` | `equity` 0.75, `bond` 1.0, `commodity` 0.30 | Largest share of each group. Each ETF is in exactly one. |
| `warn_drawdown` | `0.10` | Drawdown above which a warning is logged. |
| `max_drawdown` | `0.15` | Drawdown above which the kill switch trips. |
| `recovery_max_var` | `0.0125` | Largest one-day VaR at which a trip counts as resolved although the drawdown is still above `max_drawdown`. |
| `max_signal_age_sessions` | `5` | Oldest regime signal that only warns. |
| `max_missed_refits` | `1` | Missed refits of the regime model that only warn. |
| `volatility_decay` | `0.94` | Weight that past volatility keeps each day in the deciding VaR. |
| `volatility_start_sessions` | `60` | Sessions that only start this average. |
