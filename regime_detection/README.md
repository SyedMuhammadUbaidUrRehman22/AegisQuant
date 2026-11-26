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

## Not yet implemented

A materialization command that fits per fold and writes history, restart-stability reporting,
non-Gaussian emissions, data-dictionary entries, and the evaluation notebook.
