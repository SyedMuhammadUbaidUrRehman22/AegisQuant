# Representation Learning

Stage 4 forecasts the log annualized RMS of the next five daily returns, pooled over the ETF
universe. The task and promotion rule are fixed in `contracts.py`.

```bash
python -m representation_learning --as-of 2026-09-04T21:00:00Z
```

This needs the optional `ml` extra (PyTorch, see the root README). It writes a report to
`data/reports/stage_4/`, checkpoints to `data/checkpoints/stage_4/`, and models and forecasts to the
database. `--no-store` skips the database and checkpoints; `--seed` overrides the seed.

- **`data.py`** turns stored Stage 2 features into 20-session windows. It drops only leading warmup
  and raises on gaps or undefined volatility.
- **`evaluation/`** builds expanding rolling-origin folds by date and purges samples whose labels
  reach the next period. No embargo is needed because training always precedes evaluation. MSE
  differences carry a block-bootstrap interval over sessions.
- **`models/baselines.py`** holds persistence, training mean, ridge, and the log-linear reference. A
  candidate is promoted only if its pooled MSE is below both persistence and ridge. The log-linear
  model is the stronger comparison and is reported beside the rule.
- **`training/`** fits the LSTM on the residual over persistence with training-only scaling, early
  stopping and a fixed seed. Runs are reproducible on one CPU and torch version. Checkpoints load
  without arbitrary pickle and are verified by content hash.
- **`persistence.py`** (migration `20261224_06`) stores immutable models and forecasts.
  `read_point_in_time` serves only `trained_through < bar_end_at <= as_of`, and only promoted models
  by default. Each evaluation is its own model family. So are the models that Stage 9 approves
  without hindsight.

Results: [`docs/stage_4_evaluation_results.md`](../docs/stage_4_evaluation_results.md). Schema:
[`docs/stage_4_data_dictionary.md`](../docs/stage_4_data_dictionary.md).
