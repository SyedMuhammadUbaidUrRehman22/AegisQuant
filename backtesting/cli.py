"""Command-line orchestration for Stage 9."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC
from typing import Any

from backtesting.harness.prices import check_returns, load_prices, open_database, raw_files
from config import load_settings
from config.settings import Settings
from portfolio_optimization.evaluation import protocol as stage_6


def _load(settings: Settings) -> dict[str, Any]:
    files = raw_files(settings.data_pipeline)
    engine = open_database(settings, files)
    try:
        load_prices(engine, files, settings.data_pipeline, through=stage_6.LAST_SESSION)
        returns = check_returns(engine, settings.monte_carlo.instruments)
    finally:
        engine.dispose()
    return {
        "database": settings.backtesting.database_name,
        "instruments": len(returns.instrument_ids),
        "returns": len(returns.sessions),
        "first_return": returns.sessions[0].astimezone(UTC).date().isoformat(),
        "last_return": returns.sessions[-1].astimezone(UTC).date().isoformat(),
        "data_hash": returns.data_hash,
    }


COMMANDS = {"load": _load}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AegisQuant Stage 9 walk-forward backtest")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "load", help="fill the database of the backtest from the stored raw price files"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. It returns 0 or raises."""

    arguments = _parser().parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    print(json.dumps(COMMANDS[arguments.command](settings), sort_keys=True))
    return 0
