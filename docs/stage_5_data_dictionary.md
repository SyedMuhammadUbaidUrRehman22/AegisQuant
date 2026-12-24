# Stage 5 Scenario Run and Summary Contract

Schema revision: `20261224_07` (revises `20261224_06`). Table metadata: `monte_carlo/tables.py`.
Identities: `monte_carlo/artifacts.py`. Path files: `monte_carlo/paths.py`. Summaries, writer and
point-in-time reader: `monte_carlo/persistence.py`.

Stage 5 stores one immutable row per scenario run and summaries of its simulated distribution.
Simulated paths are too large for PostgreSQL and optionally go to files. Timestamps are
timezone-aware UTC. Parameters are per trading session and follow `monte_carlo/contracts.py`:
Gaussian log-return increments with mean `log_mean` and covariance `covariance`, either for one
market or for each state of a Markov chain.

The stored numbers describe the simulated distribution, not the real one. More paths reduce sampling
error, never the error of a wrong model: returns are Gaussian given the regime and parameters stay
fixed over the horizon.

## Identity

`scenario_key` is the SHA-256 of canonical JSON (sorted keys, no whitespace, no `NaN`) over:

- `simulator_name` and `simulator_version`;
- `instrument_ids` in parameter order;
- every calibrated parameter. JSON uses the shortest text that restores the same float64, so a
  change in the last bit changes the key;
- the simulation settings `n_paths`, `n_steps`, `seed` and `antithetic`;
- the complete calibration configuration;
- `input_hash`, the SHA-256 of the calibration's input data, supplied by the caller;
- `as_of`, the close of the last session used in calibration, as a UTC ISO-8601 string.

`fallback_reason`, `paths_hash` and `path_file` are stored but are not part of the key.

`family_key` hashes the simulator, instruments, simulation settings and calibration configuration
only. Runs of one family differ in data (`parameters`, `input_hash`, `as_of`) and are comparable over
time.

A run that asked for regime conditioning but used regime-free parameters stores why in
`fallback_reason`. Give conditioned and fallback runs the same `simulator_name` and calibration
configuration. They then share a family, and `latest_run` cannot silently skip a newer fallback in
favour of an older conditioned run.

## Tables

### `scenario_runs`

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `scenario_key` | `VARCHAR(64)` | no | Primary key; identity described above. |
| `family_key` | `VARCHAR(64)` | no | Family described above. |
| `simulator_name` | `VARCHAR(64)` | no | Simulator name; nonempty. |
| `simulator_version` | `INTEGER` | no | Positive version; raise it when the code changes the output. |
| `instrument_ids` | `BIGINT[]` | no | Canonical instruments in parameter order. Arrays cannot carry a foreign key; the summaries do. |
| `parameters` | `JSON` | no | `{kind: "market", log_mean, covariance}` or `{kind: "regime", initial, transition, regimes: [{log_mean, covariance}]}`. `JSON`, not `JSONB`, because `JSONB` rewrites some numbers and would break recomputing the key. |
| `n_paths`, `n_steps` | `INTEGER` | no | Paths, including antithetic partners, and sessions per path. |
| `seed` | `BIGINT` | no | Nonnegative random seed. |
| `antithetic` | `BOOLEAN` | no | Whether paths come in antithetic pairs. |
| `calibration_config` | `JSON` | no | The exact calibration configuration. |
| `input_hash` | `VARCHAR(64)` | no | SHA-256 of the calibration input data. |
| `as_of` | `TIMESTAMPTZ` | no | Information cutoff of the calibration. |
| `fallback_reason` | `TEXT` | yes | Why regime-free parameters replaced requested regime ones; null otherwise. |
| `paths_hash` | `VARCHAR(64)` | no | SHA-256 of the simulated values, stored even when no file is written. |
| `path_file` | `VARCHAR(255)` | yes | `<scenario_key>.npz`, relative to `monte_carlo.output_dir`, if the first save wrote a file. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time (`now()`). |

| Name | Definition |
| --- | --- |
| `pk_scenario_runs` | Primary key `(scenario_key)`. |
| `ck_scenario_runs_scenario_key_format`, `..._family_key_format`, `..._input_hash_format`, `..._paths_hash_format` | Each matches `^[0-9a-f]{64}$`. |
| `ck_scenario_runs_simulator_name_nonempty`, `..._version_positive` | Nonempty name; version above zero. |
| `ck_scenario_runs_instrument_ids_nonempty` | At least one instrument and no null element. |
| `ck_scenario_runs_simulation_ranges` | Positive `n_paths` and `n_steps`; nonnegative `seed`. |
| `ck_scenario_runs_antithetic_even` | Antithetic runs have an even `n_paths`. |
| `ck_scenario_runs_parameters_kind`, `..._calibration_object` | JSON objects; `kind` is `market` or `regime`. |
| `ck_scenario_runs_fallback_regime_free` | A fallback reason is not blank and the parameters are regime-free. |
| `ck_scenario_runs_path_file_name` | `path_file` is null or `<scenario_key>.npz`. |
| `ix_scenario_runs_family_as_of` | Index on `(family_key, as_of)`. |

### `scenario_summaries`

One row per run, instrument and horizon. The quantity is the cumulative simple return after
`horizon_sessions` sessions, `exp(sum of log returns) - 1`, as a decimal.

| Column | Type | Null | Meaning |
| --- | --- | --- | --- |
| `scenario_key` | `VARCHAR(64)` | no | The run. |
| `instrument_id` | `BIGINT` | no | Canonical instrument. |
| `horizon_sessions` | `INTEGER` | no | Sessions after `as_of`; from 1 to the run's `n_steps`. |
| `mean` | `DOUBLE PRECISION` | no | Mean over all paths. |
| `standard_deviation` | `DOUBLE PRECISION` | no | Standard deviation over all paths, divisor `n_paths`. This is dispersion, not the sampling error of the mean. |
| `quantile_levels` | `DOUBLE PRECISION[]` | no | Strictly increasing probabilities between 0 and 1. |
| `quantile_values` | `DOUBLE PRECISION[]` | no | Quantiles at those levels, interpolated linearly between ordered paths. |
| `created_at` | `TIMESTAMPTZ` | no | Insert time. |

A low quantile is not a worst case: it says nothing about how large the losses beyond it are.

| Name | Definition |
| --- | --- |
| `pk_scenario_summaries` | Primary key `(scenario_key, instrument_id, horizon_sessions)`. |
| `fk_scenario_summaries_scenario_key_scenario_runs` | References `scenario_runs` `ON DELETE RESTRICT`. |
| `fk_scenario_summaries_instrument_id_instruments` | References `instruments` `ON DELETE RESTRICT`. |
| `ck_scenario_summaries_horizon_positive` | Horizon above zero. |
| `ck_scenario_summaries_mean_range`, `..._standard_deviation_range` | Finite; at least -1 and at least 0. |
| `ck_scenario_summaries_quantiles_aligned` | Nonempty one-dimensional levels with as many values. |
| `ck_scenario_summaries_quantile_levels_range`, `..._quantile_values_range` | No nulls; levels in (0, 1); values finite and at least -1. |
| `ix_scenario_summaries_instrument` | Index on `(instrument_id)`. |

The writer, not the database, checks that levels increase, that horizons stay within `n_steps` and
that every instrument of the run is present at every horizon.

## Path files

`attach_paths(record, scenarios, directory)` writes `<scenario_key>.npz`, an uncompressed NumPy
archive with `log_returns` (`float64`, `(n_paths, n_steps, n_assets)`) and, for regime runs,
`regimes` (`int64`, `(n_paths, n_steps)`). It writes to a temporary file and renames it, so an
interrupted write never leaves a partial file under the final name. Without a directory it only
computes `paths_hash`.

`paths_hash` covers the instruments, simulation settings and all values. `load_paths` never
unpickles, and rejects a truncated, altered or replaced file. The trusted hash comes from the
database row, so rewriting the file alone cannot pass.

**Precision.** Files keep `float64`. A loaded set is then bit-identical to the simulated one, gives
exactly the stored summaries, and shares one hash with a regenerated run. `float32` would halve the
file, but the contract needs `float64` in memory anyway and loaded paths would no longer match
regenerated ones. The loss itself would be immaterial: at most 3e-8 in the terminal returns below.

Measured with synthetic returns (1% daily volatility), 10,000 paths and `float64`. Each time is in
seconds and gives both of two runs, because other jobs shared the machine and disk:

| Sessions x assets | File (bytes) | Hash and write | Load and verify | Draw the normal variates |
| --- | --- | --- | --- | --- |
| 21 x 20, with regimes | 35,280,522 | 0.30, 0.10 | 0.31, 0.12 | 0.27, 0.10 |
| 252 x 20, with regimes | 423,360,522 | 3.1, 15.4 | 3.1, 2.7 | 3.3, 2.5 |
| 252 x 50, regime-free | 1,008,000,276 | 7.2, 3.8 | 9.7, 3.9 | 7.6, 3.7 |

`float32` arrays of the same shapes took 16,800,128, 201,600,128 and 504,000,128 bytes.

**Regenerate or load.** Runs are deterministic, so `store_paths` is off by default.

- Regenerate by running the simulator with the stored parameters and settings, then compare
  `content_hash(scenarios)` with `paths_hash`. This needs no disk space. It needs the same simulator
  version and, for identical last bits, the same NumPy and linear algebra build and CPU type.
- Load when the exact paths must outlive the environment that made them, or when other tools read
  them. As the table shows, loading takes about as long as drawing the normal variates, so files do
  not save much time.

Files can be deleted at any time; `load_paths` then raises `FileNotFoundError`. Nothing deletes old
files automatically. A file written before a failed database save is harmless and is replaced by the
next attempt.

## Writes

`ScenarioRepository.save` writes a run and its summaries in one transaction, in batches of at most
5,000 rows: either everything persists or nothing does. Identical replays insert nothing. A changed
run or summary under an existing key raises and rolls back the call. Two cases are allowed:

- a replay may add summary horizons, but not change the quantile levels of stored ones;
- a replay may be made with or without storing paths. `path_file` keeps its first value, and
  `load_paths` finds a file by its name whether or not the row records it.

A replay on an environment with different floating-point results fails visibly on `paths_hash`.

`load` rebuilds the parameters and settings and recomputes both keys. It therefore detects an edit to
anything in the identity, but not to `fallback_reason`, `paths_hash`, `path_file` or summaries.

## Point-in-time reads

`latest_run(family_key, as_of)` returns the family's run with the latest cutoff at or before `as_of`,
or `None`. A run calibrated on later data is never returned. The caller must check whether the run is
recent enough and whether a fallback is acceptable. Two runs sharing the winning cutoff, for example
after a price revision changed `input_hash`, raise as ambiguous; load the intended one by key.

As in Stages 2 to 4, this is event-time replay: `as_of` is when the data was observed, not when the
row was inserted (`created_at`).

## Configuration

The `monte_carlo` section of `config/base.yaml`:

| Key | Default | Meaning |
| --- | --- | --- |
| `instruments` | the 20 Stage 1 symbols | Simulated instruments. |
| `lookback_sessions` | `756` | Calibration window, about three years; must exceed the number of instruments. |
| `drift_policy` | `zero` | `historical` or `zero` drift. |
| `regime_conditioning` | `true` | Use regime parameters when available. |
| `max_regime_staleness_sessions` | `5` | Oldest usable regime state; older ones cause a fallback. |
| `n_paths` | `10000` | Paths, including antithetic partners. |
| `n_steps` | `21` | Sessions per path, about one month. |
| `antithetic` | `true` | Antithetic sampling; needs an even `n_paths`. |
| `seed` | `0` | Random seed. |
| `summary_horizons` | `[1, 5, 21]` | Strictly increasing, at most `n_steps`. |
| `quantiles` | `[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]` | Strictly increasing, between 0 and 1. |
| `store_paths` | `false` | Write path files. |
| `output_dir` | `data/scenarios/stage_5` | Git-ignored directory; must be under `data/`. |
