"""The rule that stands in for a person after a trip of the kill switch.

The protocol fixes it. The rule only asks; the engine decides by its usual conditions, about a sale
and about the recovery. What it refuses is asked again on the next decision date.
"""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal
from functools import partial

from sqlalchemy import Engine

from config.settings import Settings
from execution_engine.contracts import AccountValue
from execution_engine.gate import Gate, OrderRefused
from execution_engine.persistence import read_account
from execution_engine.service import read_status, read_symbols, reduce_risk
from portfolio_optimization.service import Strategy
from risk_engine.contracts import is_above
from risk_engine.persistence import RiskRepository
from risk_engine.recovery import RecoveryRefused
from risk_engine.service import recover_trading
from risk_engine.trading_state import CONFIRMATIONS, Authorization

PERSON = "rule of the backtest"


def shares_to_sell(account: AccountValue, max_weight: float, sell_down_to: float) -> dict[int, int]:
    """How much of each instrument above ``max_weight`` has to go, by instrument id.

    What stays is worth at most ``sell_down_to`` of the limit.
    """

    value, sales = account.value, {}
    for item, quantity in sorted(account.books.positions.items()):
        price = account.prices[item]
        if is_above(float(quantity * price / value), max_weight):
            kept = math.floor(Decimal(str(sell_down_to * max_weight)) * value / price)
            sales[item] = quantity - kept
    return sales


def stand_in(engine: Engine, strategy: Strategy, settings: Settings, as_of: datetime) -> str | None:
    """Do what the rule says at the close ``as_of``, up to which the account is settled.

    Returns why trading stays halted, and None if it goes on. Repeating it for the same close does
    nothing more and returns the same.
    """

    status = read_status(engine)
    if status.state is None or status.account is None:
        raise ValueError("the account was never opened, so there is nothing to recover")
    if status.state.state == "active":
        return None
    trips = RiskRepository(engine).open_trips(as_of)
    history = read_account(engine, as_of)
    if not trips or history is None:
        # Nobody steps in, so only a trip can halt a run.
        raise RuntimeError(f"trading is {status.state.state}: {status.state.reason}")
    waited = history.sessions.index(as_of) - history.sessions.index(trips[-1].session)
    halted = f"trading was halted {waited} sessions ago: {status.state.reason}"
    if waited < settings.backtesting.recovery_after_sessions:
        return halted

    sales = shares_to_sell(
        status.account, settings.risk_engine.max_weight, settings.backtesting.sell_down_to
    )
    if sales:
        sent = {
            item.order.instrument_id
            for item in status.open_orders
            if item.order.purpose == "risk_reduction" and item.order.decided_at == as_of
        }
        sell = partial(_sell, engine, strategy, settings, as_of)
        symbols = read_symbols(engine, tuple(sales))
        asked = [
            sell(symbols[item], quantity, sent=item in sent) for item, quantity in sales.items()
        ]
        return "; ".join([halted, *asked])
    try:
        recover_trading(
            engine,
            strategy,
            as_of=as_of,
            authorization=Authorization(PERSON, f"{waited} sessions have passed since the trip"),
            confirmation=CONFIRMATIONS["recovery"],
            books_match=not Gate(engine, settings.execution_engine).compare_books(),
            settings=settings.risk_engine,
            read_account=partial(read_account, engine),
        )
    except RecoveryRefused as refused:
        return f"{halted}; {refused}"
    return None


def _sell(
    engine: Engine,
    strategy: Strategy,
    settings: Settings,
    as_of: datetime,
    symbol: str,
    quantity: int,
    *,
    sent: bool,
) -> str:
    """Ask for one sale, unless an interrupted run already sent it. Returns what came of it."""

    limit = settings.risk_engine.max_weight
    if not sent:
        try:
            reduce_risk(
                engine,
                strategy,
                as_of=as_of,
                symbol=symbol,
                quantity=quantity,
                authorization=Authorization(PERSON, f"{symbol} is above its limit of {limit:.0%}"),
                confirmation=CONFIRMATIONS["risk_reduction"],
                settings=settings.execution_engine,
                risk_settings=settings.risk_engine,
            )
        except OrderRefused as refused:
            return f"{symbol} stays above its limit, because {refused}"
    return f"{symbol} is above its limit, so {quantity} shares are sold"
