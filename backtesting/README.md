# Backtesting

Stage 9 runs the whole system over its full history, date by date, and checks that no step sees the
future. The rules are fixed in the [protocol](../docs/stage_9_evaluation_protocol.md). The run is
built; the leakage tests, the report and the full run on real prices are still to come.

- `contracts.py`: the nine steps of a decision date, what each one records, and what a leak is.
- `evaluation/protocol.py`: the locked dates, raw files and numbers.
- `harness/prices.py`: the database of a run and its prices.
- `harness/forecasts.py`: the volatility forecasts as they would have been made at the time. It
  needs the optional `ml` extra (PyTorch, see the root README).
- `harness/strategies.py`: the strategies of Stage 6, and `forecast`.
- `harness/runner.py`: the run itself. It calls the code of every stage and calculates nothing.
- `harness/recovery.py`: the rule that stands in for a person after a trip of the kill switch.
- `harness/records.py`: what is stored about each step, see the
  [data dictionary](../docs/stage_9_data_dictionary.md).
- `tables.py`: the table of these records.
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

## Run

```bash
python -m backtesting run
```

This loads the prices as above, if they are not there yet, and works through the 166 decision dates.
On each, it does what a person would do with the commands of Stages 1 to 8, and stores what they
store. It then settles the account up to 2026-11-13. It needs the `ml` extra (PyTorch) for the
forecasts. From a trial with the first six dates, the whole run should take a little over an hour on
a laptop.

**It can be stopped at any time**, also by switching the computer off. Run the same command again,
and it goes on with the first step that has no record. The result is the same as without the
interruption.

Each date prints one line with the steps that did not go as usual. At the end, the command prints
how often each step was `done`, `fallback` or `blocked`, and a `records_hash`. Two runs with the
same hash did the same on every date. No return is printed, because the protocol evaluates the full
run only once.

It stops with an error if

- the database holds a run with other settings or other dates,
- another run is still working on it,
- our books differ from those of the simulated broker,
- trading was halted by something other than the kill switch,
- a stage cannot do its work, for example because a price is missing.

What was stored before stays. Started again, the run stops at the same place until the cause is
gone.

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
