# Stage 6 Portfolio Run and Weight Contract

Schema revision: `20261228_08` (revises `20261224_07`). Table metadata:
`portfolio_optimization/tables.py`. Identities: `portfolio_optimization/artifacts.py`. Writer and
point-in-time reader: `portfolio_optimization/persistence.py`.

Stage 6 stores one immutable row per optimized portfolio and one weight per instrument. Each run
holds the whole problem it solves, so its weights can be checked again at any time without the data
behind it. A run takes about 10 kB. Timestamps are timezone-aware UTC.

Units follow `portfolio_optimization/contracts.py`: returns and covariance are simple returns over
one holding period (21 sessions by default), as decimals, and nothing is annualized.

The evaluation (`python -m portfolio_optimization.evaluation`) only reads the database. Its report
goes to `data/reports/stage_6/`, which Git ignores.

## Identity

`portfolio_key` is the SHA-256 of canonical JSON (sorted keys, no whitespace, no `NaN`) over:

- `optimizer_name` and `optimizer_version`;
- `instrument_ids`, in the order of the problem's arrays;
- `settings` and `calibration_config`;
- `problem`. JSON uses the shortest text that restores the same float64, so a change in the last bit
  changes the key;
- the regime status: `risk_estimate`, `fallback_reason` and both ages;
- `input_hash` and `as_of`.

The weights, `cash_weight` and `turnover` are not part of the key, because they follow from the
problem. Every load checks that they still do.

`family_key` hashes the optimizer, instruments, settings and calibration configuration only. It
stands for one strategy: its runs differ only in date, data and holdings. A changed setting, ETF
list or regime configuration makes another strategy. All strategies trade in the same account.

## Tables

### `portfolio_runs`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `portfolio_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `family_key` | `VARCHAR(64)` | no | Strategy described above. |
| `optimizer_name` | `VARCHAR(64)` | no | `mean_variance`; nonempty. |
| `optimizer_version` | `INTEGER` | no | Positive; raise it when a change to the code changes the weights. |
| `instrument_ids` | `BIGINT[]` | no | Instruments in the order of the problem's arrays. Arrays cannot carry a foreign key; the weights do. |
| `problem` | `JSON` | no | `expected_returns`, `covariance`, `risk_aversion`, `max_weight`, `cost_per_side` and `previous_weights`: the share of each ETF in the simulated account at `as_of`. They sum to less than one if there is cash, and are null if nothing was held. `JSON`, not `JSONB`, because `JSONB` rewrites some numbers and would break recomputing the key. |
| `settings` | `JSON` | no | The `portfolio_optimization` settings. |
| `calibration_config` | `JSON` | no | How Stage 5's risk estimate was made. |
| `input_hash` | `VARCHAR(64)` | no | SHA-256 of the returns' hash with the serving regime model's key, with the fallback reason, or with `regime-free`. |
| `as_of` | `TIMESTAMPTZ` | no | Close of the last session used. The portfolio is meant to be traded at the next close. |
| `risk_estimate` | `VARCHAR(16)` | no | The covariance that was optimized: `regime` if usable regimes showed more risk than normal, otherwise `normal`. |
| `fallback_reason` | `TEXT` | yes | Why requested regimes could not be used; null otherwise. |
| `regime_signal_age_sessions` | `INTEGER` | yes | Sessions since the latest regime probability; 0 when regimes were used. |
| `regime_model_age_sessions` | `INTEGER` | yes | Sessions since the model behind it was trained. Above 63 with a current signal means that a quarterly refit failed. |
| `cash_weight` | `DOUBLE PRECISION` | no | What rounding leaves uninvested, at most 0.000001. Not a cash position, and never traded. |
| `turnover` | `DOUBLE PRECISION` | yes | Share of the portfolio replaced, one-way, measured from `previous_weights`. What is bought from cash counts half, because nothing is sold for it. Null if nothing was held. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time (`now()`). |

Both ages are null when regimes were switched off or have no history.

| Name | Definition |
| --- | --- |
| `pk_portfolio_runs` | Primary key `(portfolio_key)`. |
| `ck_portfolio_runs_portfolio_key_format`, `..._family_key_format`, `..._input_hash_format` | Each matches `^[0-9a-f]{64}$`. |
| `ck_portfolio_runs_optimizer_name_nonempty`, `..._version_positive` | Nonempty name; version above zero. |
| `ck_portfolio_runs_instrument_ids_nonempty` | At least one instrument and no null element. |
| `ck_portfolio_runs_json_objects` | `problem`, `settings` and `calibration_config` are JSON objects. |
| `ck_portfolio_runs_fallback_reason_nonblank` | A reason is not blank. |
| `ck_portfolio_runs_regime_ages` | Both ages or neither; the signal age is at least 0 and the model is older than its signal. |
| `ck_portfolio_runs_old_signal_explained` | A signal age above 0 needs a fallback reason. |
| `ck_portfolio_runs_risk_estimate_known` | `normal` or `regime`; `regime` needs usable regimes. |
| `ck_portfolio_runs_cash_weight_range`, `..._turnover_range` | From 0 to 0.000001; from 0 to 1. |
| `ix_portfolio_runs_family_as_of` | Index on `(family_key, as_of)`. |

### `portfolio_weights`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `portfolio_key` | `VARCHAR(64)` | no | The run. |
| `instrument_id` | `BIGINT` | no | Canonical instrument. |
| `weight` | `DOUBLE PRECISION` | no | Target share of the portfolio, from 0 to 1. Instruments that are not held have a row with 0. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time. |

| Name | Definition |
| --- | --- |
| `pk_portfolio_weights` | Primary key `(portfolio_key, instrument_id)`. |
| `fk_portfolio_weights_portfolio_key_portfolio_runs` | References `portfolio_runs` `ON DELETE RESTRICT`. |
| `fk_portfolio_weights_instrument_id_instruments` | References `instruments` `ON DELETE RESTRICT`. |
| `ck_portfolio_weights_weight_range` | From 0 to 1; also rejects `NaN`. |
| `ix_portfolio_weights_instrument` | Index on `(instrument_id)`. |

The weights of a run and its `cash_weight` sum to one. The code checks this on saving and on
loading, together with the maximum weight; the database does not.

## Writes

`PortfolioRepository.save` writes a run and its weights in one transaction: either everything
persists or nothing does. Saving the same run again adds nothing. If the same inputs give different
weights, for example after a solver upgrade, it raises.

A record can only be created with the best weights its problem allows, up to rounding. The result of
a failed solve is therefore refused before it reaches the database. `load` makes the same check and
recomputes both keys, so an edited row raises.

`python -m portfolio_optimization` adds three rules, because each portfolio starts from what the
simulated account holds:

- **Settled:** a date is refused if the account is open but not settled up to it.
- **In order:** an earlier date, or a stored date whose data has changed since, is refused.
- **Judged:** a new date is refused while an earlier portfolio of the strategy has no decision in
  `risk_decisions`.

These are checks in the code and not locks, so do not run two dates of one strategy at the same
time.

## Point-in-time reads

- `latest_run(family_key, as_of)` returns the strategy's run with the latest cutoff at or before
  `as_of`, or `None`. A run based on later data is never returned. The caller must check whether the
  run is recent enough and whether a fallback is acceptable. Two runs that share the latest cutoff
  raise as ambiguous.
- `runs_after(family_key, cutoff)` returns the keys and dates of later runs.

As in Stages 2 to 5, `as_of` is when the data was observed, not when the row was inserted
(`created_at`).

## Configuration

The `portfolio_optimization` section of `config/base.yaml`. Instruments and lookback come from the
`monte_carlo` section, so both stages estimate risk from the same data.

| Key | Default | Meaning |
| --- | --- | --- |
| `expected_returns` | `equal_weight` | `equal_weight`: the returns that make equal weight the best portfolio at normal risk. Also `historical` or `zero`. |
| `regime_effect` | `covariance` | How regimes act: `covariance`, `risk_aversion`, `both` or `none`. |
| `stressed_risk_multiplier` | `2.0` | Factor on `risk_aversion` in the most volatile regime; used by `risk_aversion` and `both`. |
| `risk_aversion` | `5.0` | How much variance costs in the objective. |
| `max_weight` | `0.25` | Largest share of one instrument. |
| `cost_per_side` | `0.0005` | Cost of a sale, and again of a purchase, as a share of the amount traded. |
| `holding_sessions` | `21` | Length of the period that a problem covers. |
