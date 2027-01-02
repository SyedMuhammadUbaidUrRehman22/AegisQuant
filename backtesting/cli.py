"""Command-line orchestration for Stage 9."""

from __future__ import annotations

import argparse
import json
import logging
import os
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
from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.contracts import content_key, utc_text
from monte_carlo.calibration import ReturnPanel
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.service import configured_strategy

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
# Processes of the shuffle test. Each needs about 300 MB of memory.
_PROCESSES = 3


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


def _leaks(settings: Settings) -> dict[str, Any]:
    from backtesting.harness.leakage import leakage_tests
    from backtesting.harness.runner import protocol_dates

    dates, end = protocol_dates()
    with _database(settings) as (engine, loaded):
        tests = leakage_tests(engine, settings, dates=dates, end=end)
    found: dict[str, Any] = {}
    for name, done in tests.items():
        first = None
        if done.first_difference is not None:
            as_of, step = done.first_difference
            first = {"date": as_of.astimezone(UTC).date().isoformat(), "step": step}
        found[name] = {"records": done.records, "first_difference": first}
    return loaded | {"settings_hash": settings_hash(settings), "leakage_tests": found}


def _report(settings: Settings) -> dict[str, Any]:
    from backtesting.evaluation import report
    from backtesting.harness.forecasts import ForecastHistory
    from backtesting.harness.runner import Backtest, protocol_dates

    dates, end = protocol_dates()
    strategy, symbols = configured_strategy(settings), settings.monte_carlo.instruments
    with _database(settings) as (engine, loaded):
        # It does nothing if the run is finished.
        Backtest(engine, settings, dates=dates, end=end).run()
        forecasts = ForecastHistory(engine, settings.representation_learning)
        first = SessionCalendar(stage_6.CALENDAR_CODE).bounds(stage_6.FIRST_SESSION)[1]
        done, daily = report.evaluate(
            engine,
            settings,
            strategy=strategy,
            forecast=lambda as_of: forecasts.forecast(as_of).daily_variances,
            market=report.read_market(engine, symbols, check_returns(engine, symbols), first),
            dates=dates,
            end=end,
        )
    files = report.write_report(done, daily, report.OUTPUT_DIR)
    return loaded | {"settings_hash": done.settings_hash, "code": done.code, "files": files}


def _shuffle(settings: Settings) -> dict[str, Any]:
    from backtesting.evaluation import protocol, report, shuffle_report
    from backtesting.harness.runner import Backtest, protocol_dates

    dates, end = protocol_dates()
    _one_thread_per_process()
    with _database(settings) as (engine, loaded):
        # It does nothing if the run is finished.
        Backtest(engine, settings, dates=dates, end=end).run()
        done = shuffle_report.shuffle_run(
            engine,
            settings,
            strategy=configured_strategy(settings),
            returns=check_returns(engine, settings.monte_carlo.instruments),
            dates=dates,
            shifts=protocol.signal_shifts(protocol.SHIFTS),
            workers=_PROCESSES,
        )
    files = shuffle_report.write_shuffle(done, report.OUTPUT_DIR)
    return loaded | {"settings_hash": done.settings_hash, "code": done.code, "files": files}


def _shuffle_check(_: Settings) -> dict[str, Any]:
    from backtesting.evaluation.made_up_markets import check_shuffle_test

    _one_thread_per_process()
    done = check_shuffle_test(workers=_PROCESSES)
    return {
        "markets": len(done.own_signal),
        "found_with_own_signal": done.found,
        "found_with_other_signal": done.found_by_chance,
        "passed": done.passed,
    }


def _one_thread_per_process() -> None:
    """For the processes that are started from now on. They would all use every core otherwise."""

    os.environ["OPENBLAS_NUM_THREADS"] = "1"


COMMANDS = {
    "load": _load,
    "run": _run,
    "leaks": _leaks,
    "report": _report,
    "shuffle": _shuffle,
    "shuffle-check": _shuffle_check,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AegisQuant Stage 9 walk-forward backtest")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "load", help="fill the database of the backtest from the stored raw price files"
    )
    commands.add_parser(
        "run", help="work through all decision dates, or go on where an earlier run stopped"
    )
    commands.add_parser(
        "leaks", help="repeat the run without the future, and with another one, and compare"
    )
    commands.add_parser(
        "report", help="compare the eight strategies over the finished run, and write the results"
    )
    commands.add_parser(
        "shuffle", help="give the strategy the regime signal of other days, and write the results"
    )
    commands.add_parser(
        "shuffle-check", help="test on made-up markets whether the shuffle test works"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. It returns 0, 1 if a leak was found or a check failed, or raises."""

    arguments = _parser().parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    if arguments.command != "load":
        for name in _QUIET:
            logging.getLogger(name).setLevel(logging.WARNING)
    done = COMMANDS[arguments.command](settings)
    print(json.dumps(done, sort_keys=True))
    tests = done.get("leakage_tests", {}).values()
    leak = any(test["first_difference"] is not None for test in tests)
    return int(leak or not done.get("passed", True))
