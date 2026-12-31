"""Command-line orchestration for the Stage 8 execution engine."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine, create_engine

from config import load_settings
from config.settings import Settings
from execution_engine.contracts import AccountValue, OrderState
from execution_engine.gate import OrderRefused
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.market import PricesChanged
from execution_engine.service import (
    halt_trading,
    liquidate,
    read_status,
    read_symbols,
    reduce_risk,
    settle_account,
    strategy_measure,
    submit_portfolio,
)
from portfolio_optimization.service import configured_strategy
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


def _money(value: Decimal | float) -> float:
    # Rounded for reading. The stored values are exact.
    return round(float(value), 2)


def _state(event: StateEvent | None) -> dict[str, Any]:
    if event is None:
        return {"state": None, "cause": None, "reason": None, "since": None}
    return {
        "state": event.state,
        "cause": event.cause,
        "reason": event.reason,
        "since": _stamp(event.session),
    }


def _account(engine: Engine, account: AccountValue | None) -> dict[str, Any]:
    if account is None:
        return {"as_of": None, "value": None, "cash": None, "positions": {}}
    held = account.books.positions
    symbols = read_symbols(engine, tuple(held)) if held else {}
    return {
        "as_of": _stamp(account.session),
        "value": _money(account.value),
        "cash": _money(account.books.cash),
        "positions": {symbols[item]: count for item, count in held.items()},
    }


def _orders(engine: Engine, orders: Sequence[OrderState]) -> list[dict[str, Any]]:
    ids = {item.order.instrument_id for item in orders}
    symbols = read_symbols(engine, tuple(ids)) if ids else {}
    return [
        {
            "order_key": item.order.order_key,
            "symbol": symbols[item.order.instrument_id],
            "side": item.order.side,
            "purpose": item.order.purpose,
            "quantity": item.order.quantity,
            "filled": item.filled,
        }
        for item in orders
    ]


def _liquidation(running: Liquidation | None) -> dict[str, Any] | None:
    if running is None:
        return None
    return {
        "liquidation_key": running.liquidation_key,
        "since": _stamp(running.session),
        "gross": _money(running.gross),
        "person": running.authorization.person,
        "reason": running.authorization.reason,
    }


def _ended(result: LiquidationResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "liquidation_key": result.liquidation_key,
        "outcome": result.outcome,
        "reason": result.reason,
        "gross": _money(result.gross),
    }


def _authorization(arguments: argparse.Namespace) -> Authorization:
    return Authorization(arguments.person, arguments.reason)


def _submit(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    sent = submit_portfolio(
        engine,
        configured_strategy(settings),
        as_of=arguments.as_of,
        settings=settings.execution_engine,
        risk_settings=settings.risk_engine,
    )
    return {
        "as_of": _stamp(sent.account.session),
        "portfolio_key": sent.portfolio_key,
        "approval_key": sent.approval.approval_key,
        "orders": _orders(engine, [OrderState(order) for order in sent.orders]),
    }, 0


def _settle(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    strategy = configured_strategy(settings)
    done = settle_account(
        engine,
        as_of=arguments.as_of,
        calendar=strategy.calendar,
        settings=settings.execution_engine,
        risk_settings=settings.risk_engine,
        measure_at=strategy_measure(engine, strategy, settings.risk_engine),
    )
    within = [item for session in done.sessions for item in session.cancelled]
    return {
        **_state(done.state),
        **_account(engine, done.account),
        "sessions": [_stamp(item.value.session) for item in done.sessions],
        "fills": sum(len(item.fills) for item in done.sessions),
        "cancelled": [item.order.order_key for item in (*within, *done.cancelled)],
        "differences": [str(found) for item in done.sessions for found in item.differences],
        "liquidation": _ended(done.ended),
    }, 0 if done.state.state == "active" else 1


def _status(engine: Engine, _settings: Settings, _arguments: argparse.Namespace) -> Printed:
    status = read_status(engine)
    active = status.state is not None and status.state.state == "active"
    return {
        **_state(status.state),
        **_account(engine, status.account),
        "open_orders": _orders(engine, status.open_orders),
        "liquidation": _liquidation(status.liquidation),
    }, 0 if active else 1


def _halt(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    who = _authorization(arguments)
    cancelled = halt_trading(engine, authorization=who, settings=settings.execution_engine)
    return {
        "state": "halted",
        "person": who.person,
        "reason": who.reason,
        "cancelled": [item.order.order_key for item in cancelled],
    }, 0


def _reduce(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    approval = reduce_risk(
        engine,
        configured_strategy(settings),
        as_of=arguments.as_of,
        symbol=arguments.symbol,
        quantity=arguments.quantity,
        authorization=_authorization(arguments),
        confirmation=arguments.confirm,
        settings=settings.execution_engine,
        risk_settings=settings.risk_engine,
    )
    return {
        "as_of": _stamp(approval.session),
        "approval_key": approval.approval_key,
        "symbol": arguments.symbol,
        "quantity": arguments.quantity,
        "person": arguments.person,
        "reason": arguments.reason,
        "findings": list(approval.findings),
    }, 0


def _liquidate(engine: Engine, settings: Settings, arguments: argparse.Namespace) -> Printed:
    strategy = configured_strategy(settings)
    started = liquidate(
        engine,
        as_of=arguments.as_of,
        authorization=_authorization(arguments),
        confirmation=arguments.confirm,
        settings=settings.execution_engine,
        calendar=strategy.calendar,
        measure_at=strategy_measure(engine, strategy, settings.risk_engine),
    )
    var = None if started.before is None else _money(started.before.var)
    return {"state": "liquidating", "var": var, "liquidation": _liquidation(started)}, 0


COMMANDS = {
    "submit": _submit,
    "settle": _settle,
    "status": _status,
    "halt": _halt,
    "reduce": _reduce,
    "liquidate": _liquidate,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AegisQuant Stage 8 execution engine")
    commands = parser.add_subparsers(dest="command", required=True)
    dated = argparse.ArgumentParser(add_help=False)
    dated.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset",
    )
    decided = argparse.ArgumentParser(add_help=False)
    decided.add_argument("--person", required=True, help="who decided it; stored for good")
    decided.add_argument("--reason", required=True, help="why; stored for good")

    commands.add_parser(
        "submit", parents=[dated], help="send the orders of the accepted portfolio for a date"
    )
    commands.add_parser(
        "settle", parents=[dated], help="settle every completed session since the last one"
    )
    commands.add_parser("status", help="show the trading state and the account; changes nothing")
    commands.add_parser(
        "halt", parents=[decided], help="stop trading and cancel what may no longer trade"
    )
    reduce = commands.add_parser(
        "reduce", parents=[dated, decided], help="sell part of a position, also while halted"
    )
    reduce.add_argument("--symbol", required=True)
    reduce.add_argument("--quantity", required=True, type=int, help="whole shares to sell")
    reduce.add_argument(
        "--confirm", required=True, help=f'type exactly "{CONFIRMATIONS["risk_reduction"]}"'
    )
    emergency = commands.add_parser(
        "liquidate", parents=[dated, decided], help="emergency: halt trading and sell what is held"
    )
    emergency.add_argument(
        "--confirm", required=True, help=f'type exactly "{CONFIRMATIONS["liquidation"]}"'
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command.

    ``settle`` and ``status`` return 1 while trading is not active. Every command does if it was
    refused, also because stored prices were restated. Otherwise it returns 0 or raises. ``halt``,
    ``reduce`` and ``liquidate`` return 0 when they did what was asked, although trading is halted
    then.
    """

    arguments = _parser().parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        printed, code = COMMANDS[arguments.command](engine, settings, arguments)
    except (OrderRefused, PricesChanged) as refusal:
        printed, code = {"refused": str(refusal)}, 1
    finally:
        engine.dispose()
    print(json.dumps(printed, sort_keys=True))
    return code
