"""Command-line orchestration for Stage 9."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC
from typing import Any

from sqlalchemy import Engine

from backtesting.contracts import settings_hash
from backtesting.harness.prices import check_returns, load_prices, open_database, raw_files
from config import load_settings
from config.settings import Settings
from execution_engine.contracts import content_key, utc_text
from monte_carlo.calibration import ReturnPanel
from portfolio_optimization.evaluation import protocol as stage_6

# Their lines for every session and order are also in the database. Warnings are still shown.
_QUIET = (
    "data_pipeline",
    "execution_engine",
    "monte_carlo",
    "portfolio_optimization",
    "regime_detection",
    "representation_learning",
    "risk_engine",
)


@contextmanager
def _database(settings: Settings) -> Iterator[tuple[Engine, dict[str, Any]]]:
    """The database of the run with all prices, and what is said about them."""

    files = raw_files(settings.data_pipeline)
    engine = open_database(settings, files)
    try:
        load_prices(engine, files, settings.data_pipeline, through=stage_6.LAST_SESSION)
        returns = check_returns(engine, settings.monte_carlo.instruments)
        yield engine, _described(settings, returns)
    finally:
        engine.dispose()


def _described(settings: Settings, returns: ReturnPanel) -> dict[str, Any]:
    return {
        "database": settings.backtesting.database_name,
        "instruments": len(returns.instrument_ids),
        "returns": len(returns.sessions),
        "first_return": returns.sessions[0].astimezone(UTC).date().isoformat(),
        "last_return": returns.sessions[-1].astimezone(UTC).date().isoformat(),
        "data_hash": returns.data_hash,
    }


def _load(settings: Settings) -> dict[str, Any]:
    with _database(settings) as (_, loaded):
        return loaded


def _run(settings: Settings) -> dict[str, Any]:
    # Imported here, because the forecasts need PyTorch and the other command does not.
    from backtesting.harness.runner import Backtest, protocol_dates

    for name in _QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    dates, end = protocol_dates()
    with _database(settings) as (engine, loaded):
        records = Backtest(engine, settings, dates=dates, end=end).run()
    outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        outcomes[record.step][record.outcome] += 1
    return loaded | {
        "decision_dates": len(dates),
        "settled_through": end.astimezone(UTC).date().isoformat(),
        "settings_hash": settings_hash(settings),
        "outcomes": outcomes,
        # Two runs with the same hash did the same on every date.
        "records_hash": content_key(
            {
                "records": [
                    (utc_text(item.as_of), item.step, item.outcome, item.digest, item.reason)
                    for item in records
                ]
            }
        ),
    }


COMMANDS = {"load": _load, "run": _run}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AegisQuant Stage 9 walk-forward backtest")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "load", help="fill the database of the backtest from the stored raw price files"
    )
    commands.add_parser(
        "run", help="work through all decision dates, or go on where an earlier run stopped"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. It returns 0 or raises."""

    arguments = _parser().parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    print(json.dumps(COMMANDS[arguments.command](settings), sort_keys=True))
    return 0
