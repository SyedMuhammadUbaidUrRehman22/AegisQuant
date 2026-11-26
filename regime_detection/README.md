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

## Not yet implemented

Feature-table loader, rolling-origin evaluation harness, `regime_history` migration and
persistence, model serialization/versioning, non-Gaussian emissions, and the evaluation notebook.
