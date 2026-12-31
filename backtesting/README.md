# Backtesting

Stage 9 will run the whole system over its full history, date by date, and check that no step sees
the future. The rules are fixed in the [protocol](../docs/stage_9_evaluation_protocol.md). Until now
only the prices can be loaded; the run itself is not built yet.

- `contracts.py`: the nine steps of a decision date, what each one records, and what a leak is.
- `evaluation/protocol.py`: the locked dates, raw files and numbers.
- `harness/prices.py`: the database of a run and its prices.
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
