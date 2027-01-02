# AegisQuant

AegisQuant is a regime-aware quantitative research and portfolio-management platform. The project
has implemented **Stages 0–9**: the reproducible foundation, a versioned and audited daily OHLCV
pipeline for the approved 20-ETF research universe, deterministic point-in-time feature engineering,
walk-forward Gaussian HMM regime detection, evaluated volatility forecasting, Monte Carlo scenario
simulation, convex portfolio optimization, a risk engine with limits and a kill switch, an execution
engine that trades in a simulated account, and a walk-forward backtest of the whole chain. There is
no real broker. The API, agents, and dashboard functionality remain unimplemented.

The authoritative architecture and build order are in
[`docs/AegisQuant_Master_Development_Blueprint.md`](docs/AegisQuant_Master_Development_Blueprint.md).
Development history is append-only in [`DEVELOPMENT_LOG.md`](DEVELOPMENT_LOG.md).

## Prerequisites

Choose one workflow:

- Docker Desktop with Docker Compose v2 (recommended and fully reproducible), or
- CPython 3.12 for local service/test development.

The container image pins Python 3.12.14. The Python package accepts Python 3.12.x only, every direct
runtime/development dependency is exactly pinned in `pyproject.toml`, and `constraints.lock` freezes
the resolved transitive dependency set used by local setup, Docker, and CI.

## Run with Docker Compose

1. Copy the environment template:

   PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```

   Bash:

   ```bash
   cp .env.example .env
   ```

2. Change `POSTGRES_PASSWORD` in `.env`. The supplied value is explicitly local-only.

3. Build and start the foundation:

   ```bash
   docker compose up --build -d
   ```

4. Verify container health and the API:

   ```bash
   docker compose ps
   curl http://127.0.0.1:8000/health
   ```

   Expected response:

   ```json
   {"service":"AegisQuant","status":"ok","version":"0.0.1","environment":"development"}
   ```

5. Stop the services without deleting database state:

   ```bash
   docker compose down
   ```

   To intentionally remove the local database volume, run `docker compose down --volumes`.

The database binds only to `127.0.0.1` by default. The Compose stack uses
`timescale/timescaledb:2.18.0-pg17`, waits for PostgreSQL readiness, and then starts the stateless
health service. The Stage 1 migration creates application tables only when Alembic is run.

## Local Python workflow

Create an isolated Python 3.12 environment:

PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --constraint constraints.lock ".[dev]"
```

Bash:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --constraint constraints.lock ".[dev]"
```

Run the service (database credentials are not required for the liveness-only API):

```bash
python -m uvicorn services.health_service.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

## Configuration

Configuration follows the blueprint's two-layer model:

1. `config/base.yaml` is the single source of defaults.
2. `config/dev.yaml` or `config/prod.yaml` overrides only environment differences.
3. Explicit environment variables override YAML at runtime.

Select a layer with `AEGISQUANT_ENV=dev` (default) or `AEGISQUANT_ENV=prod`. Supported overrides are:

- `AEGISQUANT_APP_HOST`
- `AEGISQUANT_APP_PORT`
- `AEGISQUANT_APP_LOG_LEVEL`
- `AEGISQUANT_DATABASE_HOST`
- `AEGISQUANT_DATABASE_PORT`
- `AEGISQUANT_DATABASE_NAME`
- `AEGISQUANT_DATABASE_USER`
- `AEGISQUANT_DATABASE_PASSWORD`
- `AEGISQUANT_DATABASE_CONNECT_TIMEOUT_SECONDS`
- `AEGISQUANT_RAW_DATA_DIR`
- `AEGISQUANT_INGESTION_REQUEST_TIMEOUT_SECONDS`
- `AEGISQUANT_INGESTION_MAX_ATTEMPTS`

Secrets are never stored in YAML. `AEGISQUANT_DATABASE_PASSWORD` is optional for the liveness
service but required before any database connection is attempted.

## Database migrations

Alembic migrations are under `infra/migrations/`. Stage 1 creates instrument metadata, source
mappings, ingestion audit records, canonical OHLCV, corporate actions, and the TimescaleDB
hypertable. Stage 2 adds the versioned `feature_values` table. Stage 3 adds
`regime_models` and `regime_history`. Stage 4 adds `forecast_models` and `forecasts`.
Stage 5 adds `scenario_runs` and `scenario_summaries`. Stage 6 adds `portfolio_runs` and
`portfolio_weights`. Stage 7 adds `risk_decisions`, `risk_measures`, `risk_checks`,
`kill_switch_trips` and `kill_switch_resets`. Stage 8 adds the trading state, orders with their
approvals and fills, the simulated account and liquidations; see the
[data dictionary](docs/stage_8_data_dictionary.md).

With a database running, either set `AEGISQUANT_DATABASE_URL` to a full SQLAlchemy URL or export the
individual database variables, then run:

```bash
python -m alembic upgrade head
```

All future schema changes must be committed Alembic revisions; manual schema changes are prohibited.

## Stage 1 market-data ingestion

Yahoo Finance via `yfinance` is the sole canonical historical adapter. It is configured explicitly
for unadjusted daily OHLC, adjusted close, volume, and corporate actions; request end dates are
exclusive. Yahoo Finance access is intended for research/personal use and remains subject to the
provider's terms. Alpha Vantage is an optional, read-only validation source and never acts as an
automatic failover or writes canonical data.

With the database healthy and migrated, run:

```bash
python -m data_pipeline seed
python -m data_pipeline ingest --pilot --start 2008-01-02 --end 2026-09-03
python -m data_pipeline ingest --full --start 2008-01-02 --end 2026-09-03
python -m data_pipeline ingest --full --incremental
python -m data_pipeline inspect
```

Replace the example end date as needed. It is always exclusive; omitting it safely requests through
the prior civil day on the exchange's clock. `--incremental` replays all stored history for a symbol
when its overlapping session shows a changed close or adjusted close, because dividends and splits
restate earlier adjusted prices. Each instrument has an independent audit record and transaction. Provider
responses are stored as immutable, checksum-verified snapshots under `data/raw/`, and batch quality
reports are written under `data/reports/`; both directories are deliberately ignored by Git. Compose
persists `/app/data` in its `market_data` named volume, while host CLI runs use the local directory.

For the optional five-symbol secondary-source check, set `ALPHAVANTAGE_API_KEY` and run:

```bash
python -m data_pipeline compare-second-source
```

The canonical contract, table responsibilities, quality policy, and timestamp definitions are in
[`docs/stage_1_data_dictionary.md`](docs/stage_1_data_dictionary.md).

## Stage 2 feature materialization

Stage 2 reads canonical `ohlcv_bars` only and materializes five versioned daily features: adjusted
simple/log returns, 20-session rolling annualized volatility, 20-session momentum, and 60-session
rolling correlation to SPY. Every run requires an explicit, timezone-aware cutoff:

```bash
python -m feature_engineering --as-of 2026-09-04T21:00:00Z
python -m feature_engineering --as-of 2026-09-04T21:00:00Z --validate
```

The command applies both bar-time and information-time cutoffs, records warm-up or undefined values
explicitly, and writes in bounded transactional batches. Formulas and missing-data policies are in
[`feature_engineering/README.md`](feature_engineering/README.md).

The active definitions are version 2. Apply migration `20260905_04` and rematerialize to populate
those identities; version 1 rows are retained. `--validate` performs a read-only coverage/replay
audit and returns a nonzero exit code for discrepancies. See the
[Stage 2 completion audit](docs/stage_2_completion_audit.md) for the remaining validation gates.

## Stage 3 regime detection

```bash
python -m regime_detection --as-of 2026-09-04T21:00:00Z
python -m regime_detection.evaluation --symbol SPY --as-of 2026-09-04T21:00:00Z --workers 6
```

The first command stores walk-forward models and past-only regime probabilities; the second writes a
read-only evaluation report. The regime models beat an iid baseline but not a simple persistence
baseline; see the [measured results](docs/stage_3_evaluation_results.md) and
[`regime_detection/README.md`](regime_detection/README.md).

## Stage 4 volatility forecasting

Training needs the optional PyTorch extra. On Linux, install the CPU build first, because the PyPI
wheel depends on CUDA:

```bash
# Linux only
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu --constraint constraints.lock torch
python -m pip install --constraint constraints.lock -e ".[dev,ml]"
python -m representation_learning --as-of 2026-09-04T21:00:00Z
```

The LSTM passed its predeclared rule, but a log-volatility linear model performs about as well; see
the [measured results](docs/stage_4_evaluation_results.md).

## Stage 5 Monte Carlo scenarios

```bash
python -m monte_carlo --as-of 2026-09-04T21:00:00Z
```

This calibrates, simulates and stores one scenario run, conditioned on Stage 3 regimes when they are
usable. See the [measured results](docs/stage_5_evaluation_results.md) and
[`monte_carlo/README.md`](monte_carlo/README.md).

## Stage 6 portfolio optimization

```bash
python -m portfolio_optimization --as-of 2026-09-04T21:00:00Z
python -m portfolio_optimization.evaluation
```

The first command turns the risk estimate into target weights for the 20 ETFs, checks them and
stores them. It starts from what the simulated account of Stage 8 holds. Run dates in order and
judge each portfolio with Stage 7 before the next date. The second command runs the predeclared
evaluation in about a minute and stores nothing in the database.

Every one of 3,465 test solves was optimal. Using regimes made no clear difference compared with a
simple moving average of recent risk; see the
[measured results](docs/stage_6_evaluation_results.md) and
[`portfolio_optimization/README.md`](portfolio_optimization/README.md).

## Stage 7 risk engine

```bash
python -m risk_engine monitor --as-of 2026-09-04T21:00:00Z
python -m risk_engine check --as-of 2026-09-04T21:00:00Z
python -m risk_engine reset --as-of 2026-09-04T21:00:00Z --person "A. Person" --reason "Reviewed" \
  --confirm "RESUME TRADING"
python -m risk_engine.evaluation
```

`check` judges the portfolio that Stage 6 stored for that date by its own limits, and stores and
logs the decision. A vetoed portfolio is never bought. `monitor` runs daily and follows the
simulated account of Stage 8. After a loss of more than 15% from the peak, a kill switch halts
trading. `reset` lets it go on, but only if the cause is gone and what is held is within all limits.
The last command runs the predeclared evaluation in about two minutes and stores nothing in the
database.

Losses exceeded the 99% VaR on 39 of 3,486 days, which is consistent with 1%. In the crises of 2008,
2020 and 2022 the engine blocked trades but hardly changed the losses, because nothing is sold after
a trip. See the [measured results](docs/stage_7_evaluation_results.md) and
[`risk_engine/README.md`](risk_engine/README.md).

## Stage 8 execution engine

```bash
python -m execution_engine submit --as-of 2026-09-04T21:00:00Z
python -m execution_engine settle --as-of 2026-09-08T21:00:00Z
python -m execution_engine status
python -m execution_engine.evaluation
```

`submit` sends the orders of an accepted portfolio to a simulated account, which starts with
$1,000,000. `settle` runs daily: it fills the orders at stored prices with assumed trading costs,
compares our books with the broker's and follows the kill switch. `status` shows the account. The
last command runs the predeclared evaluation in about two minutes and stores nothing in the
database.

Three more commands are for a person who decides something: `halt` stops trading, `reduce` sells
some shares if that cannot raise the risk, and `liquidate` sells what is held in an emergency. A
trip of the kill switch sells nothing by itself. What to do on a normal day and after a trip is in
[`execution_engine/README.md`](execution_engine/README.md).

The simulated trading costs were 0.034% of the dollars traded, which is plausible and below the
0.05% that Stage 6 assumed. For $10 million or more, 0.05% is too low. In the crises of 2008, 2020
and 2022, an emergency liquidation made the worst loss smaller but also the return lower. See the
[measured results](docs/stage_8_evaluation_results.md).

## Stage 9 walk-forward backtest

```bash
python -m backtesting load
python -m backtesting run
python -m backtesting leaks
python -m backtesting report
python -m backtesting shuffle
```

`run` works through 166 decision dates from 2013 to 2026. On each it does what a person would do
with the commands of Stages 1 to 8, in a database of its own. `leaks` repeats the run without the
future and with another one, and every record must be the same. `report` compares eight strategies,
and `shuffle` gives the default one the regime signal of other days. How long each takes and what it
needs is in [`backtesting/README.md`](backtesting/README.md).

The chain runs through the full history by itself, and no record used the future. No strategy was
clearly better than luck, and there was no sign that the days of the regime signal matter for the
Sharpe ratio. See the [measured results](docs/stage_9_evaluation_results.md).

## Quality checks

Run the same checks used by CI:

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pytest
```

Database-marked tests run only when `AEGISQUANT_TEST_DATABASE_URL` is set. They downgrade and
truncate that database, so point it at a disposable one, never at data you want to keep.

GitHub Actions also starts the pinned TimescaleDB image, applies the migration, and executes the
database-marked integration and idempotency tests. Ordinary tests use deterministic fixtures and do
not require provider network access.

## Repository boundaries

Top-level packages mirror the blueprint dependency graph. Their short READMEs define ownership and
most are placeholders until their prescribed stage begins. Research/business logic belongs in its
module package; FastAPI code belongs in `services/`; notebooks are exploration-only and must never
be imported by production code.

## Troubleshooting

- `docker` is not recognized: install/start Docker Desktop and ensure Docker Compose v2 is available.
- Port 5432 or 8000 is occupied: change `POSTGRES_PORT` or `API_PORT` in `.env`.
- Compose rejects `POSTGRES_PASSWORD`: copy `.env.example` to `.env` and set a non-empty value.
- PostgreSQL rejects a newly changed password: `POSTGRES_PASSWORD` initializes credentials only when
  the database volume is first created. If and only if the local database is disposable, run
  `docker compose down --volumes` and start again; otherwise restore the original password or rotate
  it explicitly inside PostgreSQL rather than deleting the volume.
- Python installation fails: confirm `python --version` reports 3.12.x and that the virtual
  environment is active.
- An editor reports that `yfinance` cannot be imported: select the repository's
  `.venv/Scripts/python.exe` on Windows (`.venv/bin/python` on Linux/macOS). The repository's
  `pyrightconfig.json` points Pyright at this environment. In VS Code or Antigravity, use
  **Python: Select Interpreter** if an interpreter was already selected for the workspace;
  an existing selection can override the default. Open a fresh terminal after selecting it.
  Verify on Windows with `.\.venv\Scripts\python.exe -c "import yfinance; print(yfinance.__version__)"`.
  If absent from that interpreter, install with
  `.\.venv\Scripts\python.exe -m pip install --constraint constraints.lock -e ".[dev]"`.
- Configuration validation fails: inspect the named YAML/environment value; invalid or unknown
  configuration fails loudly by design.
