# Stage 3 Regime Model and Probability Contract

Schema revision: `20261126_05` (revises `20260905_04`). Table metadata: `regime_detection/tables.py`.
Writer and point-in-time reader: `regime_detection.persistence.RegimeRepository`.

Stage 3 stores one immutable row per fitted regime model and the per-bar state probabilities that
model produced. Rows are never updated in place: a refit with different inputs is a new model with
a new key. Timestamps are timezone-aware and stored in UTC. `bar_end_at` uses the same instant as
the Stage 1 canonical bar and the Stage 2 feature row it was computed from.

## Model identity

A model is identified by `model_key`, the SHA-256 of canonical JSON (sorted keys, no whitespace)
over:

- `model_name` and `model_version`;
- `instrument_id`;
- the full Stage 2 feature identities `(name, version, definition_hash)` in emission-column order;
- `config_hash`, the SHA-256 of the canonical JSON of the fit-configuration mapping the writer
  records (`regime_detection.artifacts.config_hash`);
- `data_hash`, the SHA-256 of the exact training emissions: instrument, feature order, UTC
  timestamps and shape as canonical JSON, followed by the little-endian float64 bytes of the
  values;
- `trained_from` and `trained_through` as UTC ISO-8601 strings.

The fit is deterministic for fixed inputs and seed, so refitting the same inputs reproduces the
same key and the same payload. Saving an identical row again is a no-op. Saving a different payload
under an existing key raises, because it means a supposedly deterministic fit changed.

A **model family** is `(model_name, model_version, config_hash, instrument_id)`: models that are
comparable over time and differ only in their training window. Walk-forward refits of one family
are told apart by `trained_through`.

## Tables

### `regime_models`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `model_key` | `VARCHAR(64)` | no | Primary key; lowercase SHA-256 identity described above. |
| `model_name` | `VARCHAR(64)` | no | Model family name; nonempty. |
| `model_version` | `INTEGER` | no | Positive version of the model code/contract. |
| `config_hash` | `VARCHAR(64)` | no | Lowercase SHA-256 of the canonical fit configuration. |
| `data_hash` | `VARCHAR(64)` | no | Lowercase SHA-256 of the exact training emission matrix. |
| `instrument_id` | `BIGINT` | no | Canonical instrument; foreign key to `instruments`. |
| `feature_identities` | `JSONB` | no | Nonempty array of `{name, version, definition_hash}` in emission-column order. |
| `n_states` | `SMALLINT` | no | Number of hidden states, 1 to 10. |
| `trained_from` | `TIMESTAMPTZ` | no | `bar_end_at` of the first training row. |
| `trained_through` | `TIMESTAMPTZ` | no | `bar_end_at` of the last training row; the model's information cutoff. |
| `n_observations` | `INTEGER` | no | Training rows; positive. BIC uses this count. |
| `log_likelihood` | `DOUBLE PRECISION` | no | Training log-likelihood of the stored parameters; finite. |
| `bic` | `DOUBLE PRECISION` | no | `-2 log L + p log n`, with `p = (k-1) + k(k-1) + 2kd` for `k` states and `d` features; finite. |
| `converged` | `BOOLEAN` | no | Whether EM met its tolerance before the iteration limit. |
| `parameters` | `JSONB` | no | Fitted parameters; object described below. |
| `created_at` | `TIMESTAMPTZ` | no | Database insert time (`now()`); not part of the identity. |

`parameters` (format `1`, kind `gaussian_hmm_diagonal`) holds `startprob` (`k`), `transmat`
(`k x k`, rows sum to 1), `means` and `variances` (`k x d`), `n_iter`, and
`standardization: {mean, std}` (`d` each). Means and variances are in **standardized** units:
the training rows were standardized with that train-only mean and population standard deviation,
which must be reapplied before scoring new rows. Values are JSON numbers written with Python's
shortest round-trip `float` representation, so they rebuild the exact float64 parameters.

States are in **canonical order**: ascending variance of feature 0, so feature 0 should be
volatility-like and state `k-1` is the highest-variance state. This reduces label switching
between refits; it does not remove it when two states have near-equal feature-0 variance (the
Stage 3 evaluation report flags that case).

Keys and constraints:

| Name | Definition |
| --- | --- |
| `pk_regime_models` | Primary key `(model_key)`. |
| `fk_regime_models_instrument_id_instruments` | `instrument_id` references `instruments(instrument_id)` `ON DELETE RESTRICT`. |
| `ck_regime_models_model_key_format`, `..._config_hash_format`, `..._data_hash_format` | Each matches `^[0-9a-f]{64}$`. |
| `ck_regime_models_name_nonempty` | `length(model_name) > 0`. |
| `ck_regime_models_version_positive` | `model_version > 0`. |
| `ck_regime_models_n_states_range` | `n_states BETWEEN 1 AND 10`. |
| `ck_regime_models_training_window` | `trained_from <= trained_through`. |
| `ck_regime_models_observations_positive` | `n_observations > 0`. |
| `ck_regime_models_scores_finite` | `log_likelihood` and `bic` are neither `-Infinity` nor `Infinity` (`NaN` is rejected because PostgreSQL orders it above every number). |
| `ck_regime_models_feature_identities_nonempty` | JSON array with at least one element. |
| `ck_regime_models_parameters_object` | JSON object. |
| `ix_regime_models_family_trained_through` | Index on `(model_name, model_version, config_hash, instrument_id, trained_through)` for family-by-cutoff lookups. |

### `regime_history`

Long format: one row per `(model_key, probability_kind, bar_end_at, state)`.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `model_key` | `VARCHAR(64)` | no | Model that produced the probability; foreign key to `regime_models`. |
| `probability_kind` | `VARCHAR(16)` | no | `filtered` or `smoothed`; see below. |
| `bar_end_at` | `TIMESTAMPTZ` | no | Canonical bar close the probability refers to. |
| `state` | `SMALLINT` | no | Canonical state index, `0 <= state < 10` (and below the model's `n_states`). |
| `probability` | `DOUBLE PRECISION` | no | Probability in `[0, 1]`. |
| `created_at` | `TIMESTAMPTZ` | no | Database insert time; not part of the identity. |

Keys and constraints:

| Name | Definition |
| --- | --- |
| `pk_regime_history` | Primary key `(model_key, probability_kind, bar_end_at, state)`. |
| `fk_regime_history_model_key_regime_models` | `model_key` references `regime_models(model_key)` `ON DELETE RESTRICT`, so a model cannot be deleted while it has history. |
| `ck_regime_history_probability_kind_supported` | `probability_kind IN ('filtered', 'smoothed')`. |
| `ck_regime_history_state_range` | `state >= 0 AND state < 10`. |
| `ck_regime_history_probability_unit_interval` | `probability >= 0 AND probability <= 1`; also rejects `NaN`. |
| `ix_regime_history_kind_time` | Index on `(probability_kind, bar_end_at)`. |

The writer additionally checks, before any SQL, that each written block has shape
`(timestamps, n_states)` for the stored model, finite values in `[0, 1]`, rows summing to 1 within
`1e-9`, timezone-aware strictly increasing timestamps, and no timestamp before the model's
`trained_from`. A call writes in batches of at most 10,000 rows inside one transaction. Rewriting
an existing row with a different probability raises and rolls back the whole call; identical
replays insert nothing.

## Probability kinds

- `filtered`: `P(state_t | x_1..x_t)`, from the forward recursion only. It uses no observation
  after `bar_end_at`, so it is the point-in-time-safe signal.
- `smoothed`: `P(state_t | x_1..x_T)`, from forward-backward over the whole scored sequence. It
  uses later observations and is for retrospective research only. It must never feed anything
  that simulates live use.

Both kinds are computed under one model's fixed parameters. A filtered probability for a bar inside
the model's own training window is still in-sample in its parameters.

## Point-in-time reads

`RegimeRepository.read_point_in_time(family, as_of)` returns `filtered` rows only, with
`bar_end_at <= as_of`, and only from models with `trained_through < bar_end_at`: a bar is never
described by a model that was trained on it. When several models of the family qualify for a bar,
the one with the latest `trained_through` supplies every state for that bar, so states from models
with different state counts are never mixed. A family with two models sharing one
`trained_through` is rejected as ambiguous rather than resolved arbitrarily.

As in Stage 2, this is event-time replay on the current canonical snapshot. Stage 1 keeps the
latest vendor-adjusted prices, so a later price correction can change recomputed features and
therefore a refit's `data_hash` and `model_key`; the earlier model and its history remain stored
under their own key.

## Evaluation reports

`python -m regime_detection.evaluation` (`regime_detection/evaluation/report.py`) reads features
point-in-time and writes JSON and markdown reports to a local directory (default
`data/reports/stage_3/`, git-ignored). It does not write to either table. Each report records the
as-of, `data_hash`, feature identities, full configuration and `config_hash` needed to reproduce
it.
