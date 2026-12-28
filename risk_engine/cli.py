"""Command-line orchestration for the Stage 7 risk engine."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, create_engine

from config import load_settings
from config.settings import Settings
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.service import configured_strategy
from risk_engine.artifacts import TripRecord
from risk_engine.contracts import deciding_measure
from risk_engine.limits import check_kill_switch
from risk_engine.persistence import RiskRepository
from risk_engine.service import check_portfolio, monitor_holdings, reset_kill_switch

# What a command prints, and its exit code.
Printed = tuple[dict[str, Any], int]


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def _stamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _trips(trips: Sequence[TripRecord]) -> list[dict[str, Any]]:
    return [
        {
            "trip_key": trip.trip_key,
            "family_key": trip.family_key,
            "session": _stamp(trip.session),
            "drawdown": round(trip.trip.drawdown, 6),
        }
        for trip in trips
    ]


def _check(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    strategy, market = configured_strategy(settings), settings.monte_carlo
    result = check_portfolio(
        engine,
        strategy,
        as_of=arguments.as_of,
        settings=settings.risk_engine,
        simulation=SimulationConfig(
            n_paths=market.n_paths,
            n_steps=strategy.settings.holding_sessions,
            seed=market.seed,
            antithetic=market.antithetic,
        ),
    )
    decision = result.record.decision
    measure = deciding_measure(decision.proposed)
    return {
        "portfolio_key": result.portfolio.portfolio_key,
        "as_of": _stamp(result.portfolio.as_of),
        "outcome": decision.outcome,
        "created": result.created,
        # Rounded for reading, here and below. The stored values are exact.
        "var": round(measure.var, 6),
        "cvar": round(measure.cvar, 6),
        "breaches": [item.reason for item in decision.breaches],
        "warnings": [item.reason for item in decision.checks if item.result == "warning"],
    }, 0 if decision.accepted else 1


def _monitor(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    strategy = configured_strategy(settings)
    holdings = monitor_holdings(
        engine, strategy, as_of=arguments.as_of, settings=settings.risk_engine
    )
    weights = None
    if holdings.weights is not None:
        pairs = zip(strategy.symbols, holdings.weights, strict=True)
        weights = {symbol: round(float(weight), 6) for symbol, weight in pairs}
    return {
        "family_key": holdings.family_key,
        "as_of": _stamp(holdings.as_of),
        "weights": weights,
        "blocked": bool(holdings.open_trips),
        "drawdown": round(holdings.switch.drawdown, 6),
        "reason": check_kill_switch(holdings.switch, settings.risk_engine).reason,
        "open_trips": _trips(holdings.open_trips),
    }, 1 if holdings.open_trips else 0


def _reset(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    record = reset_kill_switch(
        engine,
        configured_strategy(settings),
        as_of=arguments.as_of,
        person=arguments.person,
        reason=arguments.reason,
        trip_key=arguments.trip,
    )
    still_open = RiskRepository(engine).open_trips(record.session)
    return {
        "as_of": _stamp(record.session),
        "reset": _trips([record.trip])[0],
        "person": record.person,
        "reason": record.reason,
        "blocked": bool(still_open),
        "open_trips": _trips(still_open),
    }, 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command.

    ``check`` returns 1 for a vetoed portfolio, and ``monitor`` while a kill switch blocks.
    Otherwise a command returns 0 or raises.
    """

    parser = argparse.ArgumentParser(description="AegisQuant Stage 7 risk engine")
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset",
    )
    commands.add_parser(
        "check", parents=[shared], help="judge the portfolio that Stage 6 stored for a date"
    )
    commands.add_parser(
        "monitor",
        parents=[shared],
        help="follow the holdings, and trip the kill switch after a deep loss",
    )
    reset = commands.add_parser(
        "reset", parents=[shared], help="end the block of a tripped kill switch"
    )
    reset.add_argument("--person", required=True, help="who decided it; stored for good")
    reset.add_argument("--reason", required=True, help="why trading can go on; stored for good")
    reset.add_argument("--trip", help="trip_key from monitor, needed only if several are open")
    arguments = parser.parse_args(argv)
    run = {"check": _check, "monitor": _monitor, "reset": _reset}[arguments.command]
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        printed, code = run(engine, settings, arguments)
    finally:
        engine.dispose()
    print(json.dumps(printed, sort_keys=True))
    return code
