# Regime Detection

Stage 3 research logic; serving adapters remain under `services/` (Stage 10).

## Implemented

`regime_detection.hmm` is a pure-numpy, diagonal-covariance Gaussian HMM:

- Baum-Welch EM in log space with multi-restart initialization; deterministic for a fixed seed.
- Viterbi path, `filtered_proba` (past-only, point-in-time safe) and `smoothed_proba`
  (retrospective, research only).
- BIC state-count selection and held-out `score` for rolling-origin comparison against a
  one-state baseline.
- Label-switching mitigation: states are ordered by ascending variance of feature 0, so feature 0
  should be a volatility-like emission.

`regime_detection.features.build_emission_matrix` pivots rows from
`FeatureRepository.read_as_of` into a per-instrument emission matrix. It drops only the leading
warmup and raises on any later missing value rather than bridging the gap. Default emissions are
20-day annualized volatility (column 0) and the daily log return.

`regime_detection.evaluation.rolling_origin_evaluate` runs expanding-window folds. Each fold
standardizes and fits on training rows only, scores the test block as
`log p(train + test) - log p(train)` per observation, always includes a one-state baseline, and
reports mean filtered-state occupancy over the test block.

## Restart stability

`regime_detection.evaluation.stability` holds pure functions returning frozen dataclasses:

- `restart_stability` / `summarize_restarts` fit one model per seed of a documented seed list
  (`DEFAULT_STABILITY_SEEDS = (0, ..., 7)`). They report the final log-likelihood spread, the
  fraction of seeds within tolerance of the best (default `1e-4` per observation), per-state
  parameter dispersion in canonical order, occupancy dispersion and pairwise Viterbi agreement.
  `ordering_ambiguous` is set when adjacent feature-0 variances differ by less than 5%
  (relative), because canonical order is then not comparable across fits.
- `bic_agreement_across_seeds` reports how often each seed's BIC picks the same state count.
- `fit_fold_models` and `fold_state_count_agreement` report how stable the selected state count
  (training BIC or best held-out log-likelihood) is across rolling folds. `fit_fold_models` keeps
  the fitted fold models and reproduces `rolling_origin_evaluate`'s predictive log-likelihood and
  occupancy exactly (a unit test pins this).
- `workers > 1` runs fits in a process pool; results are identical and in order.

## Evaluation report

```
python -m regime_detection.evaluation --symbol SPY QQQ --as-of 2026-12-04T21:00:00Z --workers 6
```

- Reads features point-in-time with `FeatureRepository.read_as_of` through the
  `AEGISQUANT_DATABASE_*` settings, on a read-only connection
  (`default_transaction_read_only=on`). It writes nothing to the database.
- Contents:
  - BIC sweep over 1-5 states on the first `--initial-train` rows (default 1260).
  - Rolling-origin held-out log-likelihood gain over one state per fold (default 252-row test
    blocks), with the mean and the fraction of folds improved.
  - Filtered occupancy.
  - Restart stability for 1 and `--n-restarts` (default 5) restarts over 8 seeds, plus
    selected-state-count agreement across seeds and folds.
  - Stress-window diagnostics (2020-02-19 to 2020-04-30 and 2022-01-03 to 2022-12-30) from
    stitched walk-forward filtered probabilities. These are labelled qualitative.
- Provenance: as-of, data hash (`emission_data_hash`), feature identities, full config and config
  hash.
- Writes `<symbol>_<as-of>.json` and `.md` to `--output-dir` (default `data/reports/stage_3/`,
  git-ignored), and prints one JSON line per symbol.
- Other flags: `--features`, `--state-counts`, `--initial-train`, `--test-size`, `--step`, `--seed`,
  `--stability-seeds`, `--max-iter`, `--tol`, and `--stress-window NAME:START:END` (repeatable;
  replaces the defaults). See `--help`.
- Cost: the default configuration took 548 s for SPY (4742 rows) with `--workers 6` on an 8-CPU
  machine shared with other jobs.
- The `regime_detection.evaluation` package does not import `report`, so process-pool workers stay
  numpy-only. Import `regime_detection.evaluation.report` directly.

`notebooks/stage_3_regime_evaluation.ipynb` calls the same report functions. It uses synthetic data
by default; set `USE_DATABASE = True` for the configured database. Plotting is optional.

Measured results: `docs/stage_3_evaluation_results.md`.

## Persistence (migration `20261126_05`)

- `regime_models`: one immutable row per fit, keyed by a SHA-256 of model name/version,
  instrument, full Stage 2 feature identities, config hash, training-data hash and training
  window. Parameters (including train-only standardization) are stored as JSONB and round-trip
  float64 exactly. Re-saving an identical fit is a no-op; a different payload under the same key
  raises.
- `regime_history`: long format, one row per `(model_key, probability_kind, bar_end_at, state)`,
  with `probability_kind` in `filtered`/`smoothed`. Rows are immutable; rewriting one with a
  different value raises and rolls back the call.
- `RegimeRepository.read_point_in_time` returns filtered probabilities only, and only from models
  with `trained_through < bar_end_at`. Per bar, the qualifying model with the latest cutoff
  supplies every state. A model family with two fits sharing a cutoff is rejected as ambiguous.

Column-level contract: `docs/stage_3_data_dictionary.md`.

<!-- S3-A/S3-B sections are added at merge -->

## Not yet implemented

On this branch: a materialization command that fits per fold and writes `regime_history`, and
non-Gaussian emissions.
