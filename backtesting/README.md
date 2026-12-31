# Backtesting

Stage 9 will run the whole system over its full history, date by date, and check that no step sees
the future. The rules are fixed in the [protocol](../docs/stage_9_evaluation_protocol.md). Until now
the prices can be loaded and the forecasts made; the run itself is not built yet.

- `contracts.py`: the nine steps of a decision date, what each one records, and what a leak is.
- `evaluation/protocol.py`: the locked dates, raw files and numbers.
- `harness/prices.py`: the database of a run and its prices.
- `harness/forecasts.py`: the volatility forecasts as they would have been made at the time. It
  needs the optional `ml` extra (PyTorch, see the root README).
- `harness/strategies.py`: the strategies of Stage 6, and `forecast`.
- `reports/`: generated reports, ignored by Git.

## Load the prices

```bash
python -m backtesting load
```

This creates the database `aegisquant_backtest` with all tables, next to the one of the daily
commands, which it never touches. It then stores the prices of the 20 ETFs with the checks of
Stage 1 and compares the daily returns with those of Stages 6 to 8. It prints their `data_hash` when
they are the same. It takes about two minutes and needs no network.

It needs:

- **The database server** and `AEGISQUANT_DATABASE_PASSWORD`, as for every other command. The user
  must be allowed to create a database; the one of `docker-compose.yml` is.
- **The 20 raw files** under `data/raw`, exactly those that the protocol names. Git does not contain
  them. If they are in another folder, set `AEGISQUANT_RAW_DATA_DIR` to it. They are only read.

After an interruption, run it again: an ETF that is stored already is not loaded twice. The command
stops with an error, and never repairs or deletes anything, if

- a raw file is missing, or was changed before it was loaded,
- the database is not empty and was not filled from these files,
- the returns are not those of the earlier stages.

To start from nothing, delete the database `aegisquant_backtest` yourself.

## Forecasts without hindsight

Stage 4 approved all its models with the results of all years. `ForecastHistory` trains the same
models again, but approves each one only by what the models before it had achieved by then. The
first one has none before it and is never used.

Its method `forecast(as_of)` does everything that was due up to a close, and stores it in Stage 4's
tables as a model family of its own. It can be called for every close or only for some, and it can
be interrupted: the stored rows are the same.

On the real prices, these are the forecasts of Stage 4's evaluation: the error over its eleven test
years is 0.2021 again. Every model after the first is approved, so forecasts can act on 126 of the
166 dates. Making them for all dates takes about nine minutes on a laptop, six of them for training.
