# Monte Carlo

Stage 5 simulates correlated multi-asset log returns from point-in-time parameters.

```bash
python -m monte_carlo --as-of 2026-09-04T21:00:00Z [--no-regimes]
```

- **`contracts.py`** fixes units, the drift convention, regime timing and array layout.
- **`calibration.py`** builds a gap-free return panel and shrinks correlations toward zero
  (Ledoit-Wolf). It assumes zero expected simple return unless `drift_policy: historical`. Regime
  moments are weighted by Stage 3's filtered probabilities. If regimes are missing, stale, thin or
  inconsistently labelled, it returns a reason instead of parameters. Stage 6 takes its risk
  estimate from the same function, `calibrate_market`. The moving-average estimate (EWMA) is only
  for comparison in Stage 6's evaluation.
- **`simulators/`** holds correlated GBM, Markov regime switching and a joint block bootstrap.
  Results depend only on the inputs and seed. The bootstrap needs `antithetic=False`.
- **`diagnostics.py`** compares simulated horizon moments with exact values and measures antithetic
  variance reduction. Antithetic sampling helps averages but doubles the variance of volatility
  estimates under GBM.
- **`paths.py`, `persistence.py`** (migration `20261224_07`) store each run immutably with summaries
  per instrument and horizon. Paths are optional files under `data/`; their hash is always stored.
- **`service.py`** joins these. A regime fallback is logged, stored and part of the run's identity.

Run Stage 3 first for regime conditioning. Results:
[`docs/stage_5_evaluation_results.md`](../docs/stage_5_evaluation_results.md). Schema:
[`docs/stage_5_data_dictionary.md`](../docs/stage_5_data_dictionary.md).
