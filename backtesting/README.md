# Backtesting

Stage 9 runs the whole system over its full history, date by date, and checks that no step sees the
future. The rules are fixed in the [protocol](../docs/stage_9_evaluation_protocol.md). The full
run was made on 2027-01-01, see the [results](../docs/stage_9_evaluation_results.md).

- `contracts.py`: the nine steps of a decision date, what each one records, and what a leak is.
- `evaluation/protocol.py`: the locked dates, raw files and numbers.
- `evaluation/accounts.py`: the eight strategies, each in an account in memory.
- `evaluation/measures.py`: Sharpe ratio, Sortino ratio and the rest, and how far to trust them.
- `evaluation/report.py`: the comparison and the files it writes.
- `evaluation/shuffle.py`: the test that gives `regime` the signal of other days.
- `evaluation/shuffle_report.py`: that test on a finished run, and the files it writes.
- `evaluation/made_up_markets.py`: the check of that test, on markets in which the answer is known.
- `harness/prices.py`: the database of a run and its prices.
- `harness/forecasts.py`: the volatility forecasts as they would have been made at the time. It
  needs the optional `ml` extra (PyTorch, see the root README).
- `harness/strategies.py`: the strategies of Stage 6, and `forecast`.
- `harness/runner.py`: the run itself. It calls the code of every stage and calculates nothing.
- `harness/leakage.py`: two more runs that must do the same, one without the future and one with
  another.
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

## Find leaks

```bash
python -m backtesting leaks
```

A step has a leak if it uses something that was only known later. The command makes two more runs
and compares every record with the main run. If the main run is not finished, it finishes it first.

| Run | Prices | What must be the same |
| --- | --- | --- |
| Main | All of them from the start, so a leak could use them | |
| Blind | Each session's only when the run reaches it | Everything |
| Changed future | After 2020-03-09, every rise is a fall and every fall a rise | Everything up to that date |

The output names, for both, how many records were compared and the first that differs, or `null`.
The date and the step of that record show where a leak comes in. The command then also ends with
exit code 1.

**It can be stopped at any time**, like `run`, and needs the same things. It takes about two hours
on a laptop if the main run is finished. The two runs have databases of their own: the name of the
main one with `_blind` and `_changed` added.

**After a change of the code**, delete all three databases before you compare. Otherwise the
finished parts are not repeated, and the comparison is between two versions of the code.

The tests in `tests/integration/test_stage9_leakage.py` show on a made-up market that this finds
leaks: four are built in on purpose, one at a time, and each is found on its first date and at its
own step.

## Compare the strategies

```bash
python -m backtesting report
```

This follows the eight strategies over the same dates, prices, costs and limits, each in an account
of its own that is kept in memory. The database is only read. If the main run is not finished, it
finishes it first.

**Only evaluate the run on real prices once.** The command prints no result, only where the files
are. It writes them to `backtesting/reports/`, over those of an earlier report:

| File | Content |
| --- | --- |
| `report.md` | The tables of the protocol, to read |
| `report.json` | The same, with all digits and with the exposure by year for every strategy |
| `daily.csv` | For every strategy and close: the value of the account, the shares in equity, bond, commodity and cash, and the one-day VaR at 99% |

- **The comparison checks itself.** The account of `regime` in memory must have the value of the one
  in the database at every close, to the cent. Otherwise the command stops and names the first day
  that differs.
- **What made it** stands at the top: the Git commit of the report and the one that loaded the
  prices, the `data_hash` and the hash of the settings. It says so if the code has changes that are
  not committed.
- **It also stops** if a sale of the rule after a trip is still open at the next decision date. Only
  very small volumes could cause that.

## Shuffle the regime signal

```bash
python -m backtesting shuffle
```

Does it matter on which days the regime signal shows high risk? This makes `regime` once with its
real signal and 1,000 times with the signal of other days. If hardly any of those does as well, the
days mattered. The calculation is Stage 6's, without limits and kill switch. The database is only
read, and the main run is finished first if it is not yet.

**Only run it on real prices once.** It prints no result, only where the files are: `shuffle.md` to
read and `shuffle.json` with every run, in `backtesting/reports/`. It takes about 16 minutes with
three processes on a laptop.

```bash
python -m backtesting shuffle-check
```

This tests the test, with the same code, on 40 made-up markets. It needs no database and no prices.
It takes about half an hour, prints in how many markets a signal was found, and ends with exit
code 1 if that is outside the limits of the protocol.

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
