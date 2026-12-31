"""Command-line orchestration for the risk engine.

The commands judge the real account. Only this module knows ``execution_engine``, which keeps it.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial
from typing import Any

from sqlalchemy import Engine, create_engine

from config import load_settings
from config.settings import Settings
from execution_engine.gate import Gate
from execution_engine.persistence import read_account
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.service import configured_strategy
from risk_engine.artifacts import TripRecord
from risk_engine.contracts import deciding_measure
from risk_engine.limits import check_kill_switch
from risk_engine.persistence import TradingStateRepository
from risk_engine.recovery import RecoveryFinding, RecoveryRefused
from risk_engine.service import check_portfolio, monitor_holdings, recover_trading
from risk_engine.trading_state import CONFIRMATIONS, Authorization, StateEvent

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


def _state(state: StateEvent | None) -> dict[str, Any] | None:
    """The trading state for a person, None if the account was never opened."""

    if state is None:
        return None
    return {
        "state": state.state,
        "cause": state.cause,
        "since": _stamp(state.session),
        "reason": state.reason,
        "person": state.person,
    }


def _findings(findings: Sequence[RecoveryFinding]) -> list[dict[str, Any]]:
    return [{"met": item.met, "reason": item.reason} for item in findings]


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
        read_account=partial(read_account, engine),
    )
    _cancel_forbidden(engine, settings, result.portfolio.as_of)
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
        engine,
        strategy,
        as_of=arguments.as_of,
        settings=settings.risk_engine,
        read_account=partial(read_account, engine),
    )
    cancelled = _cancel_forbidden(engine, settings, holdings.as_of)
    # Read last, because a trip that was only found now has just halted trading.
    state = TradingStateRepository(engine).current()
    blocked = bool(holdings.open_trips) or (state is not None and state.state != "active")
    weights = None
    if holdings.weights is not None:
        pairs = zip(strategy.symbols, holdings.weights, strict=True)
        weights = {symbol: round(float(weight), 6) for symbol, weight in pairs}
    return {
        "family_key": holdings.family_key,
        "as_of": _stamp(holdings.as_of),
        "weights": weights,
        "blocked": blocked,
        "trading_state": _state(state),
        "cancelled_orders": cancelled,
        "drawdown": round(holdings.switch.drawdown, 6),
        "reason": check_kill_switch(holdings.switch, settings.risk_engine).reason,
        "open_trips": _trips(holdings.open_trips),
    }, 1 if blocked else 0


def _cancel_forbidden(engine: Engine, settings: Settings, session: datetime) -> int:
    """Cancel the open orders that the trading state does not allow, and return how many.

    These commands can be the first to find a trip. Its orders must not wait for a settlement.
    """

    state = TradingStateRepository(engine).current()
    if state is None or state.state == "active":
        return 0
    return len(Gate(engine, settings.execution_engine).enforce(session))


def _reset(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    try:
        recovery = recover_trading(
            engine,
            configured_strategy(settings),
            as_of=arguments.as_of,
            authorization=Authorization(arguments.person, arguments.reason),
            confirmation=arguments.confirm,
            books_match=not Gate(engine, settings.execution_engine).compare_books(),
            settings=settings.risk_engine,
            read_account=partial(read_account, engine),
        )
    except RecoveryRefused as refused:
        return {"recovered": False, "findings": _findings(refused.findings)}, 1
    return {
        "recovered": True,
        "as_of": _stamp(recovery.session),
        "person": arguments.person,
        "reason": arguments.reason,
        "findings": _findings(recovery.findings),
        "reset": _trips([record.trip for record in recovery.resets]),
        "trading_state": _state(recovery.state),
    }, 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command.

    ``check`` returns 1 for a vetoed portfolio, ``monitor`` while trading is blocked, and ``reset``
    if a condition of the recovery is not met. Otherwise a command returns 0 or raises.
    """

    parser = argparse.ArgumentParser(description="AegisQuant risk engine")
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
        "reset", parents=[shared], help="let trading go on after a halt, if every condition is met"
    )
    reset.add_argument("--person", required=True, help="who decided it; stored for good")
    reset.add_argument("--reason", required=True, help="why trading can go on; stored for good")
    reset.add_argument(
        "--confirm", required=True, help=f'type exactly "{CONFIRMATIONS["recovery"]}"'
    )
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
