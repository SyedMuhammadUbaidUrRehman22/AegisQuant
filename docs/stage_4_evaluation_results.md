# Stage 4 Forecast Evaluation Results

Measured on `aegis_research` (20 ETFs) at as-of `2026-12-04T21:00:00Z`, 2026-12-24.

- **Task**, fixed before any model was evaluated: log annualized RMS of the next 5 daily returns.
- **Primary run**: `python -m representation_learning --as-of 2026-12-04T21:00:00Z`, seed 0, untuned
  `LSTMConfig` defaults. Dataset SHA-256 starts `5e6645425642`.
- **Folds**: 11 expanding folds, 252-session validation and test periods, purged labels; 55,440 test
  samples from 2015-04-29 to 2026-05-06.

## Results

| Forecaster | MSE | Role |
| --- | --- | --- |
| training mean | 0.8415 | baseline |
| persistence | 0.3031 | promotion baseline |
| ridge | 0.2520 | promotion baseline |
| log-linear | 0.2041 | reference, added afterwards |
| LSTM, seed 0 | 0.2021 | candidate (primary) |
| LSTM, seeds 1 / 2 | 0.2010 / 0.2027 | seed sensitivity only |

The LSTM beat persistence and ridge in all 11 folds and is **promoted under the predeclared rule**.
Against ridge the MSE difference is -0.0499, 95% block-bootstrap interval [-0.0552, -0.0448].

## The advantage is mostly the log transform

Ridge sees raw volatility levels while the target is a log. `LogLinearForecaster`, a least-squares
model on log volatilities and return-asymmetry terms, removes that handicap:

- LSTM minus log-linear is -0.0021, 95% interval [-0.0062, +0.0017]: **not distinguishable from zero**.
- The LSTM won 6 of 11 folds and lost on 8 of 20 instruments.

So there is no clear evidence that the LSTM adds value over a simple, well-specified linear model.
Prefer the log-linear model where simplicity matters, and compare both in any downstream task.

## Limits

- The log-linear reference was designed after seeing the LSTM result, on the same test periods. Its
  score is not a clean out-of-sample result either.
- Promotion uses all folds, so early forecasts carry selection hindsight in a backtest.
- The universe is a fixed list of surviving ETFs, and data are the current adjusted snapshot.
- Lower volatility-forecast error is not evidence of trading value.
