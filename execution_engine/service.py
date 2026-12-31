"""Join the parts of Stage 8 for one date: portfolio to orders, sessions to fills, and emergencies.

Nothing here reaches the broker. Every order, cancellation and fill goes through ``Gate``, which
checks and logs them itself, so a mistake in this module cannot get around a halt.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine, select

from config.settings import ExecutionEngineSettings, RiskEngineSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.tables import instruments, ohlcv_bars
from execution_engine.contracts import (
    AccountValue,
    Approval,
    Liquidity,
    Order,
    OrderState,
    content_key,
    measure_slippage,
    utc_text,
)
from execution_engine.gate import Gate, MeasureExposure, OrderRefused, SessionResult
from execution_engine.liquidation import (
    Liquidation,
    LiquidationResult,
    judge_progress,
    liquidation_orders,
)
from execution_engine.market import (
    MarketDataMissing,
    read_bars,
    read_liquidity,
    read_splits,
    require_same_prices,
)
from execution_engine.persistence import ExecutionRepository, read_account
from execution_engine.scheduling.schedules import choose_algorithm
from execution_engine.sizing import rebalance_orders
from monte_carlo.service import resolve_instruments
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.service import Strategy
from risk_engine.account import Exposure
from risk_engine.exposure import dollar_exposure
from risk_engine.persistence import TradingStateRepository
from risk_engine.service import watch_account
from risk_engine.trading_state import Authorization, StateEvent, require_confirmation

BASIS_POINTS = 10_000
logger = logging.getLogger(__name__)

# A close -> how to measure dollars held with the data up to that close.
MeasureAt = Callable[[datetime], MeasureExposure]


@dataclass(frozen=True)
class Submission:
    """What was sent for a portfolio. ``orders`` is empty if the account already fits it."""

    portfolio_key: str
    account: AccountValue
    orders: tuple[Order, ...]
    approval: Approval


@dataclass(frozen=True)
class Settlement:
    """What happened up to the last settled close.

    ``sessions`` are the newly settled ones, oldest first. ``cancelled`` are the orders that a trip
    took back after a close; those cancelled within a session are in its own result. ``ended`` is
    how a liquidation ended, if one did.
    """

    account: AccountValue
    state: StateEvent
    sessions: tuple[SessionResult, ...]
    cancelled: tuple[OrderState, ...]
    ended: LiquidationResult | None


@dataclass(frozen=True)
class Status:
    """What is stored right now. ``state`` and ``account`` are None before the account is opened."""

    state: StateEvent | None
    account: AccountValue | None
    open_orders: tuple[OrderState, ...]
    liquidation: Liquidation | None


def submit_portfolio(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    settings: ExecutionEngineSettings,
    risk_settings: RiskEngineSettings,
) -> Submission:
    """Send the orders for the strategy's portfolio of the last session completed by ``as_of``.

    The first portfolio opens the account. The kill switch is followed first, in case the last
    ``settle`` stopped before it did. Raises ``OrderRefused`` if the gate does not allow the orders,
    and ``ValueError`` if no portfolio is stored or the account is not settled up to that session.
    """

    calibrated = strategy.calibrate(engine, as_of)
    cutoff = calibrated.panel.sessions[-1]
    portfolio = PortfolioRepository(engine).latest_run(strategy.family_key(calibrated), cutoff)
    if portfolio is None or portfolio.as_of != cutoff:
        raise ValueError(
            f"no portfolio of this strategy is stored for {_day(cutoff)}; run "
            "`python -m portfolio_optimization` for that date first, with the same settings"
        )
    gate = Gate(engine, settings)
    account = read_status(engine).account
    if account is None:
        account = gate.open_account(cutoff)
    _require_settled(account, cutoff)
    require_same_prices(engine, account)
    _follow_kill_switch(engine, gate, cutoff, risk_settings)
    target = portfolio.target
    weights = dict(zip(target.instrument_ids, map(float, target.weights), strict=True))
    needed = sorted(weights.keys() | account.books.positions.keys())
    orders = rebalance_orders(
        weights,
        account,
        read_liquidity(engine, needed, cutoff, settings.liquidity_sessions),
        settings,
        portfolio_key=portfolio.portfolio_key,
        decided_at=cutoff,
    )
    approval = gate.submit_rebalance(portfolio.portfolio_key, orders)
    return Submission(portfolio.portfolio_key, account, orders, approval)


def settle_account(
    engine: Engine,
    *,
    as_of: datetime,
    calendar: SessionCalendar | None,
    settings: ExecutionEngineSettings,
    risk_settings: RiskEngineSettings,
    measure_at: MeasureAt | None = None,
) -> Settlement:
    """Settle every session completed by ``as_of`` that the account has not seen, one at a time.

    After each close the kill switch is followed and a running liquidation is judged, before the
    next session can fill anything. That is repeated for the last settled close at the start, in
    case an earlier run stopped in between. ``measure_at`` measures what a liquidation left over.
    Without a ``calendar``, every stored session counts.

    After a share split all stored prices are in new shares, so the gate converts what is held
    before it settles the next session. Nothing else converts shares.

    Raises ``MarketDataMissing`` if a needed bar is not stored, and ``PricesChanged`` if a price
    that the account was valued with is different now and no recorded split explains it. What was
    settled before stays.
    """

    gate = Gate(engine, settings)
    account = _last_account(engine)
    settled: list[SessionResult] = []
    cancelled: list[OrderState] = []
    ended: LiquidationResult | None = None

    def after_close(session: datetime) -> None:
        nonlocal ended
        cancelled.extend(_follow_kill_switch(engine, gate, session, risk_settings))
        ended = _follow_liquidation(engine, gate, measure_at) or ended

    after_close(account.session)
    sessions = _sessions_after(engine, account.session, as_of, calendar)
    for session in sessions:
        waiting = [item.order for item in read_status(engine).open_orders]
        needed = sorted(account.prices.keys() | {order.instrument_id for order in waiting})
        bars = read_bars(engine, needed, session)
        splits = read_splits(engine, account, waiting, until=sessions[-1])
        liquidity = _liquidity_or_price(engine, account, needed, settings.liquidity_sessions)
        result = gate.settle(bars, liquidity, session, splits)
        _log_session(engine, result)
        settled.append(result)
        after_close(session)
        account = result.value
    status = read_status(engine)
    if status.state is None or status.account is None:
        raise ValueError("the account has a value but no trading state, so nothing may trade")
    return Settlement(status.account, status.state, tuple(settled), tuple(cancelled), ended)


def reduce_risk(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    symbol: str,
    quantity: int,
    authorization: Authorization,
    confirmation: str,
    settings: ExecutionEngineSettings,
    risk_settings: RiskEngineSettings,
) -> Approval:
    """Send one sale that a named person authorized, also while trading is halted.

    The same person cannot send the same sale for the same reason twice at one close. Raises
    ``OrderRefused`` if it could oversell the position or raise the risk in dollars.
    """

    require_confirmation("risk_reduction", confirmation)
    panel = strategy.calibrate(engine, as_of).panel
    cutoff = panel.sessions[-1]
    account = _last_account(engine)
    _require_settled(account, cutoff)
    require_same_prices(engine, account)
    instrument_id = resolve_instruments(engine, (symbol,))[symbol]
    liquidity = read_liquidity(engine, (instrument_id,), cutoff, settings.liquidity_sessions)
    known = liquidity[instrument_id]
    order = Order(
        instrument_id=instrument_id,
        side="sell",
        quantity=quantity,
        purpose="risk_reduction",
        algorithm=choose_algorithm(settings.algorithm, known),
        decided_at=cutoff,
        decision_price=known.price,
        source_key=content_key(
            {
                "person": authorization.person,
                "reason": authorization.reason,
                "session": utc_text(cutoff),
                "instrument_id": instrument_id,
                "quantity": quantity,
            }
        ),
    )
    approval = Gate(engine, settings).submit_reduction(
        (order,), authorization, lambda held: dollar_exposure(held, panel, risk_settings)
    )
    logger.warning(
        "execution.risk_reduction symbol=%s quantity=%s person=%s reason=%s",
        symbol,
        quantity,
        authorization.person,
        authorization.reason,
    )
    return approval


def halt_trading(
    engine: Engine, *, authorization: Authorization, settings: ExecutionEngineSettings
) -> tuple[OrderState, ...]:
    """Stop trading by hand from the last settled close on, and return the cancelled orders.

    It needs no market data, so it also works when nothing else does.
    """

    return Gate(engine, settings).halt(_last_account(engine).session, authorization)


def liquidate(
    engine: Engine,
    *,
    as_of: datetime,
    authorization: Authorization,
    confirmation: str,
    settings: ExecutionEngineSettings,
    calendar: SessionCalendar | None,
    measure_at: MeasureAt | None = None,
) -> Liquidation:
    """Start the emergency liquidation of what the account holds. ``settle_account`` works it off.

    Trading is halted first, so it stays halted even if the rest fails. The account must then be
    settled up to ``as_of``: a sale decided now must not be filled at prices of the past. Raises
    ``OrderRefused`` if nothing is held or the books differ from the broker's, and ``PricesChanged``
    after a share split, until ``settle_account`` has converted the shares at the next session.
    """

    require_confirmation("liquidation", confirmation)
    status, account = read_status(engine), _last_account(engine)
    if status.state is not None and status.state.state == "active":
        halt_trading(engine, authorization=authorization, settings=settings)
    completed = _sessions_after(engine, account.session, as_of, calendar)
    _require_settled(account, completed[-1] if completed else min(as_of, account.session))
    positions = account.books.positions
    if not positions:
        raise OrderRefused("the account holds nothing that could be sold; trading is halted")
    require_same_prices(engine, account)
    liquidity = _liquidity_or_price(engine, account, sorted(positions), settings.liquidity_sessions)
    liquidation = Liquidation(
        session=account.session,
        authorization=authorization,
        policy=settings.liquidation,
        positions=positions,
        gross=_gross(account),
        before=_exposure(account, measure_at),
    )
    last_closes = {item: float(price) for item, price in account.prices.items()}
    orders = liquidation_orders(liquidation, liquidity, settings, prices=last_closes)
    Gate(engine, settings).begin_liquidation(liquidation, orders)
    return liquidation


def strategy_measure(
    engine: Engine, strategy: Strategy, risk_settings: RiskEngineSettings
) -> MeasureAt:
    """Measure the account with the returns that ``strategy`` is calibrated on at a close."""

    def at(session: datetime) -> MeasureExposure:
        panel = strategy.calibrate(engine, session).panel
        return lambda held: dollar_exposure(held, panel, risk_settings)

    return at


def read_status(engine: Engine) -> Status:
    """The stored state, account, open orders and running liquidation. Changes nothing."""

    state = TradingStateRepository(engine).current()
    with engine.connect() as connection:
        repository = ExecutionRepository(connection)
        return Status(
            state,
            repository.last_account(),
            repository.orders(open_only=True),
            repository.open_liquidation(),
        )


def read_symbols(engine: Engine, instrument_ids: Sequence[int]) -> dict[int, str]:
    """The symbol of each instrument, also of those that are no longer active."""

    row = instruments.c
    with engine.connect() as connection:
        rows = connection.execute(
            select(row.instrument_id, row.canonical_symbol).where(
                row.instrument_id.in_(tuple(instrument_ids))
            )
        ).all()
    return {int(item.instrument_id): str(item.canonical_symbol) for item in rows}


def _follow_kill_switch(
    engine: Engine, gate: Gate, session: datetime, settings: RiskEngineSettings
) -> tuple[OrderState, ...]:
    """Let the kill switch see the close ``session``; the orders that a trip cancelled."""

    history = read_account(engine, session)
    if history is None:
        raise ValueError(f"the account was not open on {_day(session)}")
    if watch_account(engine, history, settings).trip is None:
        return ()
    # Also for a trip that is already known: the run that found it may have stopped before this.
    return gate.enforce(session)


def _follow_liquidation(
    engine: Engine, gate: Gate, measure_at: MeasureAt | None
) -> LiquidationResult | None:
    """Judge a running liquidation at the last settled close, and end it if there is a result."""

    status, account = read_status(engine), _last_account(engine)
    running = status.liquidation
    if running is None or status.state is None or status.state.state != "liquidating":
        return None
    history = read_account(engine, account.session)
    since = 0 if history is None else sum(item > running.session for item in history.sessions)
    if since == 0:
        return None
    key = running.liquidation_key
    with engine.connect() as connection:
        repository = ExecutionRepository(connection)
        orders = tuple(
            item
            for item in repository.orders()
            if item.order.purpose == "liquidation" and item.order.source_key == key
        )
        split = repository.split_since(running.session)
    # The gate halts trading if our books differ from the broker's. While it still liquidates, they
    # are the same.
    result = judge_progress(
        running,
        session=account.session,
        sessions_since_start=since,
        books=account.books,
        orders=orders,
        gross=_gross(account),
        after=_exposure(account, measure_at),
        split=split,
    )
    if result is not None:
        gate.end_liquidation(result)
    return result


def _dollars(account: AccountValue) -> dict[int, float]:
    held = account.books.positions
    return {item: float(count * account.prices[item]) for item, count in held.items()}


def _gross(account: AccountValue) -> float:
    return sum(_dollars(account).values())


def _exposure(account: AccountValue, measure_at: MeasureAt | None) -> Exposure | None:
    """The risk of the account, or None if it cannot be measured, which only is logged."""

    if not account.books.positions:
        return Exposure(0.0, 0.0, 0.0)
    if measure_at is None:
        return None
    try:
        return measure_at(account.session)(_dollars(account))
    except (KeyError, ValueError) as error:
        # What calibration raises for missing or inconsistent data.
        logger.warning(
            "execution.exposure_unknown session=%s reason=%s", _day(account.session), error
        )
        return None


def _liquidity_or_price(
    engine: Engine, account: AccountValue, instrument_ids: Sequence[int], sessions: int
) -> dict[int, Liquidity]:
    """The liquidity at the account's last close. Splits were looked for before this.

    If the bar behind a price is gone, that price is used with an unknown volume. The orders in that
    instrument then trade in equal parts, because missing data must not keep a position from being
    sold. An instrument that is not held has no such price, so it raises ``MarketDataMissing``.
    """

    try:
        return read_liquidity(engine, instrument_ids, account.session, sessions)
    except MarketDataMissing as error:
        logger.warning("execution.liquidity_unknown reason=%s", error)
    found: dict[int, Liquidity] = {}
    for item in instrument_ids:
        price = account.prices.get(item)
        try:
            found |= read_liquidity(engine, (item,), account.session, sessions)
        except MarketDataMissing:
            if price is None:
                raise
            found[item] = Liquidity(item, float(price), volatility=0.0, volume=0.0)
    return found


def _last_account(engine: Engine) -> AccountValue:
    """Read on its own, so a damaged order or liquidation cannot keep a person from halting."""

    with engine.connect() as connection:
        account = ExecutionRepository(connection).last_account()
    if account is None:
        raise ValueError(
            "the account was never opened; `python -m execution_engine submit` opens it with the "
            "first accepted portfolio"
        )
    return account


def _require_settled(account: AccountValue, session: datetime) -> None:
    """Raise unless ``session`` is the last close that the account has seen."""

    if account.session < session:
        raise ValueError(
            f"the account is settled up to {_day(account.session)}, not {_day(session)}; run "
            f"`python -m execution_engine settle --as-of {utc_text(session)}` first"
        )
    if account.session > session:
        raise ValueError(
            f"the account is already settled up to {_day(account.session)}, so nothing can be "
            f"decided for {_day(session)} any more"
        )


def _sessions_after(
    engine: Engine, last: datetime, as_of: datetime, calendar: SessionCalendar | None
) -> tuple[datetime, ...]:
    """The closes after ``last`` up to ``as_of``, oldest first."""

    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    if calendar is None:
        end = ohlcv_bars.c.bar_end_at
        with engine.connect() as connection:
            stored = connection.scalars(
                select(end).distinct().where(end > last, end <= as_of).order_by(end)
            )
            return tuple(stored)
    days = calendar.expected_completed_sessions(
        last.astimezone(UTC).date(),
        as_of.astimezone(UTC).date() + timedelta(days=1),
        as_of=as_of,
    )
    closes = (calendar.bounds(day)[1] for day in days)
    return tuple(close for close in closes if close > last)


def _log_session(engine: Engine, result: SessionResult) -> None:
    """One line for the close, and one for each order that traded.

    The slippage covers everything that the order has traded so far, so the line in which it is
    complete is the final one.
    """

    day = _day(result.value.session)
    logger.info(
        "execution.settled session=%s value=%s cash=%s fills=%s",
        day,
        result.value.value,
        result.value.books.cash,
        len(result.fills),
    )
    traded = {fill.order_key for fill in result.fills}
    if traded:
        with engine.connect() as connection:
            repository = ExecutionRepository(connection)
            orders = [item for item in repository.orders() if item.order.order_key in traded]
            fills = [repository.fills(item.order.order_key) for item in orders]
        for item, own in zip(orders, fills, strict=True):
            slippage = measure_slippage(item.order, own)
            logger.info(
                "execution.slippage session=%s order=%s side=%s filled=%s/%s status=%s "
                "cost_bps=%.2f market_move_bps=%.2f total_bps=%.2f",
                day,
                item.order.order_key,
                item.order.side,
                item.filled,
                item.order.quantity,
                item.status,
                slippage.cost * BASIS_POINTS,
                slippage.market_move * BASIS_POINTS,
                slippage.total * BASIS_POINTS,
            )


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
