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

## Not yet implemented

`regime_history` migration and persistence, model serialization/versioning, restart-stability
reporting, non-Gaussian emissions, and the evaluation notebook.
