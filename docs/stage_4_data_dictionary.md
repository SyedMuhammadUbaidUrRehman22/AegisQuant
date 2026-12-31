# Stage 4 Forecast Model and Forecast Contract

Schema revision: `20261224_06` (revises `20261126_05`). Table metadata:
`representation_learning/tables.py`. Identities: `representation_learning/artifacts.py`. Writer and
point-in-time reader: `representation_learning.persistence.ForecastRepository`.

Stage 4 stores one immutable row per fitted forecaster and the forecasts that model made. A refit
with different inputs is a new model with a new key. Timestamps are timezone-aware UTC.
`bar_end_at` is the forecast **origin**: the canonical bar close at which the forecast is made, not
the session it describes.

The task is fixed in `representation_learning/contracts.py`: at the close of session `t`, forecast
`log(sqrt(252 * mean(r[t+1..t+5]^2)))`, the log annualized root-mean-square of the next five
adjusted daily log returns (`target_name = log_rms_volatility`, `horizon_sessions = 5`). Stored
forecasts are in those log units; `exp(forecast)` is an annualized volatility as a decimal.

## Model identity

`model_key` is the SHA-256 of canonical JSON (sorted keys, no whitespace, no `NaN`) over:

- `model_name` and `model_version`;
- `target_name` and `horizon_sessions`;
- the Stage 2 feature identities `(name, version, definition_hash)` in input-column order;
- `config_hash`, the SHA-256 of the canonical JSON of the complete fit configuration;
- `dataset_hash`, the SHA-256 of the exact training and validation samples: windows, targets,
  persistence values, instruments, origins and label ends, with the two roles kept distinct;
- `trained_from`, the earliest training origin, and `trained_through`, the latest **label end** used
  in training or validation, as UTC ISO-8601 strings.

`trained_through` uses label ends because a label at origin `t` contains returns up to `t+5`.
It includes validation because validation labels choose the stopping point. `trained_from` is an
origin; the first input window reaches `sequence_length - 1` sessions further back.

Metrics, the promotion decision and the checkpoint describe the result of a fit. They are immutable
but not part of the key, so a rerun of the same inputs with a different result is detected as a
conflict instead of being stored as a second model.

A **model family** is `(model_name, model_version, target_name, horizon_sessions,
feature_set_hash, config_hash)`: models that differ only in training data and window, such as the
folds of one rolling-origin run. Models are pooled across instruments, so the family has no
instrument. The instrument list belongs in the configuration, so that a different universe is a
different family.

## Tables

### `forecast_models`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `model_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `model_name` | `VARCHAR(64)` | no | Model name; nonempty. |
| `model_version` | `INTEGER` | no | Positive version of the model code/contract. |
| `target_name` | `VARCHAR(64)` | no | Forecast quantity; nonempty. |
| `horizon_sessions` | `INTEGER` | no | Forecast horizon in sessions; positive. |
| `feature_identities` | `JSONB` | no | Nonempty array of `{name, version, definition_hash}` in input-column order. |
| `feature_set_hash` | `VARCHAR(64)` | no | SHA-256 of the canonical JSON of `feature_identities`. |
| `config` | `JSON` | no | The exact fit configuration. `JSON`, not `JSONB`, because `JSONB` rewrites some numbers and would break recomputing `config_hash`. |
| `config_hash` | `VARCHAR(64)` | no | SHA-256 of the canonical configuration. |
| `dataset_hash` | `VARCHAR(64)` | no | SHA-256 of the training and validation samples. |
| `trained_from` | `TIMESTAMPTZ` | no | Earliest training origin. |
| `trained_through` | `TIMESTAMPTZ` | no | Latest label end used in training or validation; the information cutoff. |
| `fold_metrics` | `JSONB` | no | Array of `{fold, metrics: {name: value}}` by ascending fold; finite held-out metrics. May be empty only for an unpromoted model. |
| `promoted` | `BOOLEAN` | no | Whether the model passed the promotion rule. |
| `promotion_reason` | `TEXT` | no | Why it was or was not promoted; not blank. |
| `checkpoint_hash` | `VARCHAR(64)` | yes | Content hash returned by `save_checkpoint`; pass it to `load_checkpoint` as `expected_hash`. |
| `checkpoint_path` | `VARCHAR(255)` | yes | POSIX path relative to `representation_learning.checkpoint_dir`. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time (`now()`); not part of the identity. |

Weights are never stored in the database or in Git. The hash lets a loader check that the file on
disk is the one the row describes; both checkpoint columns are null for models without a file.

| Name | Definition |
| --- | --- |
| `pk_forecast_models` | Primary key `(model_key)`. |
| `ck_forecast_models_model_key_format`, `..._feature_set_hash_format`, `..._config_hash_format`, `..._dataset_hash_format`, `..._checkpoint_hash_format` | Each matches `^[0-9a-f]{64}$`. |
| `ck_forecast_models_names_nonempty` | `model_name` and `target_name` are nonempty. |
| `ck_forecast_models_version_positive`, `..._horizon_positive` | Greater than zero. |
| `ck_forecast_models_training_window` | `trained_from < trained_through`. |
| `ck_forecast_models_feature_identities_nonempty` | JSON array with at least one element. |
| `ck_forecast_models_config_object`, `..._fold_metrics_array` | JSON object and JSON array. |
| `ck_forecast_models_promotion_reason_nonempty` | Not blank. |
| `ck_forecast_models_promotion_requires_metrics` | A promoted model has at least one fold of metrics. |
| `ck_forecast_models_checkpoint_complete` | Checkpoint hash and path are both null or both set. |
| `ck_forecast_models_checkpoint_path_relative` | Plain relative path: no leading `/`, drive, backslash, or segment starting with a dot. |
| `ix_forecast_models_family_trained_through` | Index on `(model_name, model_version, config_hash, trained_through)`. |

### `forecasts`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `model_key` | `VARCHAR(64)` | no | Model that made the forecast. |
| `instrument_id` | `BIGINT` | no | Canonical instrument. |
| `bar_end_at` | `TIMESTAMPTZ` | no | Forecast origin. |
| `forecast` | `DOUBLE PRECISION` | no | Point forecast in target units; finite. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time; not part of the identity. |

| Name | Definition |
| --- | --- |
| `pk_forecasts` | Primary key `(model_key, instrument_id, bar_end_at)`. |
| `fk_forecasts_model_key_forecast_models` | References `forecast_models` `ON DELETE RESTRICT`. |
| `fk_forecasts_instrument_id_instruments` | References `instruments` `ON DELETE RESTRICT`. |
| `ck_forecasts_forecast_finite` | Rejects `NaN` and both infinities. |
| `ix_forecasts_instrument_time` | Index on `(instrument_id, bar_end_at)`. |

### Why realized targets are not stored

- A target at origin `t` is only known after session `t+5`. Keeping it in a row keyed by `t` would
  invite a consumer to read it as of `t`, which is lookahead.
- It is fully derived from Stage 1 bars. Vendor adjustments can revise those bars, so a stored copy
  would either go stale or have to change in an immutable table.

Evaluation recomputes targets from canonical bars; the resulting metrics are kept in `fold_metrics`.

## Writes

`save_model_with_forecasts` writes a model and its forecasts in one transaction, in batches of at
most 10,000 rows: either everything persists or nothing does. Identical replays insert nothing. A
changed model payload or forecast under an existing key raises and rolls back the call. The writer
also requires finite values, timezone-aware origins not before `trained_from`, and at most one
forecast per instrument and origin.

A replay therefore needs a deterministic fit. If retraining the same inputs gives different metrics
or weights, the save fails visibly. A promotion decision cannot be edited either: to change it,
raise `model_version` or change the configuration.

## Point-in-time reads

`read_point_in_time(family, as_of)` returns only rows with `trained_through < bar_end_at <= as_of`,
so no forecast comes from a model that has seen its origin. For each instrument and origin the
qualifying model with the latest `trained_through` wins. Unpromoted models are ignored unless the
caller passes `promoted_only=False`, which is for research. Two considered models of one family that
share a `trained_through` raise as ambiguous.

`family_models(family, as_of)` returns the models themselves, those with `trained_through <= as_of`.

Limits of this guarantee:

- It covers the model's inputs, not the promotion decision. Promotion is decided once from all
  held-out folds, so serving a promoted model's early forecasts in a backtest carries selection
  hindsight that the backtest must disclose. Stage 9 avoids it with a family of its own, see
  [below](#models-of-a-backtest).
- As in Stages 2 and 3, it is event-time replay on the current canonical snapshot. A later price
  revision changes `dataset_hash` and `model_key`. `python -m representation_learning` also stores
  the evaluated dataset's hash in `config`, so an evaluation on longer or revised data is a new
  family. Reads name one family, and therefore one evaluation, explicitly.

## Models of a backtest

`backtesting/harness/forecasts.py` stores the models of Stage 9 in the same tables. They are trained
like the folds of an evaluation, but each is approved only by what earlier models had achieved when
it was trained. In these rows:

- `config` has `"approved_by": "earlier_models"` in place of `evaluation_dataset_sha256`. This makes
  them a family of their own.
- `fold_metrics` holds the results of the earlier test years as they were known at
  `trained_through`. The latest year lacks its last five sessions, whose labels were not known yet.
- The first model has no `fold_metrics` and is not promoted.
- The last model may have forecasts for only a part of its test year.

## Configuration

The `representation_learning` section of `config/base.yaml`:

| Key | Default | Meaning |
| --- | --- | --- |
| `instruments` | the 20 Stage 1 symbols | Instruments pooled into one model. |
| `features` | the five Stage 2 features | Input columns, in order. |
| `sequence_length` | `20` | Sessions per input window. |
| `initial_training_sessions` | `1512` | Training sessions in the first fold (about six years). |
| `validation_sessions` | `252` | Validation block for early stopping. |
| `test_sessions` | `252` | Held-out test block. |
| `seed` | `0` | Seed for fits. |
| `checkpoint_dir` | `data/checkpoints/stage_4` | Git-ignored directory for weights. |

XNYS has 4,775 sessions from 2008-01-02 to 2026-12-23. After the 60-session feature warm-up, the
20-session window and the five-session horizon, session arithmetic gives 11 folds; the evaluation
harness decides the exact layout. The horizon is fixed by
the contract and is deliberately not configurable.
