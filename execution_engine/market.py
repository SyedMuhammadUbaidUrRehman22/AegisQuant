"""Point-in-time reads of stored daily bars for the execution engine.

Yahoo restates past opens, closes and volumes when an instrument splits, so they never jump at a
split. It does not restate them for dividends: only ``adjusted_close`` contains those. The account
therefore receives dividends as cash, and here ``close`` is always the plain one.

A split after a purchase changes the unit of every stored price, while the account still holds the
old number of shares. It shows as a stored close that is no longer the one the account was valued
with. If the recorded splits explain the change, ``read_splits`` returns what ``settle`` has to
convert. A change of at most ``MAX_CORRECTION`` is a correction by the source and only is logged.
Any other change raises ``PricesChanged``, so that the account's value never changes silently.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, RowMapping, Select, func, select

from data_pipeline.schema.tables import corporate_actions, instruments, ohlcv_bars
from execution_engine.contracts import (
    PRICE_STEP,
    AccountValue,
    Liquidity,
    MarketBar,
    Order,
    Split,
    to_money,
)

# Largest relative change of a stored close that counts as a correction by the source.
MAX_CORRECTION = Decimal("0.01")
# How far a change may be from the recorded split, because prices are rounded.
SPLIT_TOLERANCE = Decimal("0.001")
_CASH_ACTIONS = ("dividend", "capital_gain")
logger = logging.getLogger(__name__)


class MarketDataMissing(Exception):
    """A bar that the account needs is not stored."""


class PricesChanged(Exception):
    """A stored close differs from the one that the account was valued with."""


def read_bars(
    engine: Engine, instrument_ids: Sequence[int], session: datetime
) -> dict[int, MarketBar]:
    """The bar and the dividend of each instrument for the session that ended at ``session``.

    The dividend is everything paid per share on that date, capital gains included. Raises
    ``MarketDataMissing`` if any instrument has no bar.
    """

    _require_aware(session)
    with engine.connect() as connection:
        rows = _bars_at(connection, instrument_ids, session)
        dividends = {
            row.instrument_id: float(row.paid)
            for row in connection.execute(_dividends_at(instrument_ids, session))
        }
    return {
        item: MarketBar(
            instrument_id=item,
            session=session,
            open=float(rows[item]["open"]),
            close=float(rows[item]["close"]),
            volume=rows[item]["volume"],
            dividend=dividends.get(item, 0.0),
        )
        for item in instrument_ids
    }


def read_liquidity(
    engine: Engine, instrument_ids: Sequence[int], as_of: datetime, sessions: int
) -> dict[int, Liquidity]:
    """Close, volatility and average volume from the last ``sessions`` returns up to ``as_of``.

    ``as_of`` is the close of a session. Raises ``MarketDataMissing`` if any instrument has no bar
    for it.

    With fewer returns than ``sessions`` the volume is 0, which means unknown, and orders are split
    into equal parts. The volatility is then measured from the returns that there are, and is 0 with
    fewer than two, so a cost estimated from it can be too low.
    """

    _require_aware(as_of)
    if sessions < 2:
        raise ValueError("a volatility needs at least 2 sessions")
    closes: dict[int, list[float]] = {item: [] for item in instrument_ids}
    volumes: dict[int, list[int]] = {item: [] for item in instrument_ids}
    with engine.connect() as connection:
        _bars_at(connection, instrument_ids, as_of)
        for row in connection.execute(_history(instrument_ids, as_of, sessions)):
            closes[row.instrument_id].append(float(row.close))
            volumes[row.instrument_id].append(row.volume)
    return {
        item: _liquidity(item, closes[item], volumes[item], sessions) for item in instrument_ids
    }


def require_same_prices(engine: Engine, account: AccountValue) -> None:
    """Raise ``PricesChanged`` if prices are now in other units than the shares of ``account``.

    For decisions at the last settled close. Only ``settle`` converts shares, at the next session.
    """

    with engine.connect() as connection:
        for item, price in sorted(account.prices.items()):
            split = _find_split(connection, item, account.session, price, until=None)
            if split is not None:
                raise PricesChanged(
                    f"{_symbols(connection, (item,))[item]} was split since the account was valued "
                    f"at {_text(account.session)}: its close was {price} then and is {split.price} "
                    "now, but the account still counts old shares. `python -m execution_engine "
                    "settle` converts them once the next session is complete; decide again after it"
                )


def read_splits(
    engine: Engine, account: AccountValue, orders: Iterable[Order], until: datetime
) -> tuple[Split, ...]:
    """What to convert before the session after ``account`` is settled.

    An instrument that is held is compared at the account's last close. One that only an open order
    wants is compared at the close at which the order was decided. ``until`` is the last session
    that will be settled: stored prices are already in the units of the newest one, also those of
    the sessions before it. Raises ``PricesChanged`` for a change that no split explains.
    """

    known = {order.instrument_id: (order.decided_at, order.decision_price) for order in orders}
    held = {item: (account.session, price) for item, price in account.prices.items()}
    with engine.connect() as connection:
        found = (
            _find_split(connection, item, session, to_money(price), until)
            for item, (session, price) in sorted((known | held).items())
        )
        return tuple(split for split in found if split is not None)


def _find_split(
    connection: Connection, item: int, session: datetime, price: Decimal, until: datetime | None
) -> Split | None:
    """The split that explains why the close of ``session`` is no longer ``price``, if it is not.

    Without the bar nothing can be compared. That only matters if a split was recorded, and then it
    raises ``MarketDataMissing``.
    """

    ratio = _recorded_ratio(connection, item, session, until)
    bars = ohlcv_bars.c
    stored = connection.scalar(
        select(bars.close).where(
            bars.interval_code == "1d", bars.instrument_id == item, bars.bar_end_at == session
        )
    )
    if stored is None:
        if ratio != 1:
            raise MarketDataMissing(
                f"{_symbols(connection, (item,))[item]} was split after {_text(session)}, but its "
                "bar of that close is gone, so nobody knows whether the shares are converted "
                "already; run `python -m data_pipeline ingest` first"
            )
        return None
    close = to_money(stored)
    if abs(close - price) <= PRICE_STEP:
        # Also if a split is recorded: the shares were then bought in the new units.
        return None
    if ratio != 1 and abs(price / close / ratio - 1) <= SPLIT_TOLERANCE:
        return Split(item, ratio, close)
    name = _symbols(connection, (item,))[item]
    if abs(close / price - 1) <= MAX_CORRECTION:
        logger.warning(
            "execution.price_corrected symbol=%s session=%s before=%s now=%s",
            name,
            _text(session),
            price,
            close,
        )
        return None
    raise PricesChanged(
        f"the stored close of {name} at {_text(session)} was {price} when the account used it and "
        f"is {close} now, and the recorded splits do not explain that. Repair the stored data, for "
        "example with `python -m data_pipeline ingest`, then run this command again. If the shares "
        "were split, that works from the close of the first session after the split on"
    )


def _recorded_ratio(
    connection: Connection, item: int, session: datetime, until: datetime | None
) -> Decimal:
    """New shares for each old one from all splits after ``session`` up to ``until``, or 1.

    The source reports 2 for a split of 2:1 and 0.125 for a reverse split of 1:8.
    """

    actions = corporate_actions.c
    statement = select(actions.action_value).where(
        actions.instrument_id == item,
        actions.active,
        actions.action_type == "stock_split",
        actions.effective_date > session.astimezone(UTC).date(),
    )
    if until is not None:
        statement = statement.where(actions.effective_date <= until.astimezone(UTC).date())
    return math.prod(connection.scalars(statement), start=Decimal(1)).quantize(Decimal("1e-10"))


def _liquidity(item: int, closes: list[float], volumes: list[int], sessions: int) -> Liquidity:
    """``closes`` and ``volumes`` are oldest first, at most ``sessions + 1`` of each."""

    returns = np.diff(np.log(closes))
    complete = len(returns) == sessions
    return Liquidity(
        instrument_id=item,
        price=closes[-1],
        volatility=float(np.std(returns, ddof=1)) if len(returns) >= 2 else 0.0,
        volume=float(np.mean(volumes[-sessions:])) if complete else 0.0,
    )


def _history(instrument_ids: Sequence[int], as_of: datetime, sessions: int) -> Select[Any]:
    """The last ``sessions + 1`` bars of each instrument up to ``as_of``, oldest first."""

    bars = ohlcv_bars.c
    newest_first = func.row_number().over(
        partition_by=bars.instrument_id, order_by=bars.bar_end_at.desc()
    )
    ranked = (
        select(
            bars.instrument_id,
            bars.bar_end_at,
            bars.close,
            bars.volume,
            newest_first.label("age"),
        )
        .where(
            bars.interval_code == "1d",
            bars.instrument_id.in_(instrument_ids),
            bars.bar_end_at <= as_of,
        )
        .subquery()
    )
    return (
        select(ranked.c.instrument_id, ranked.c.close, ranked.c.volume)
        .where(ranked.c.age <= sessions + 1)
        .order_by(ranked.c.instrument_id, ranked.c.bar_end_at)
    )


def _dividends_at(instrument_ids: Sequence[int], session: datetime) -> Select[Any]:
    """The cash paid per share on the date of the bar that ended at ``session``."""

    bars, actions = ohlcv_bars.c, corporate_actions.c
    return (
        select(actions.instrument_id, func.sum(actions.action_value).label("paid"))
        .join(
            ohlcv_bars,
            (bars.instrument_id == actions.instrument_id)
            & (bars.session_date == actions.effective_date),
        )
        .where(
            bars.interval_code == "1d",
            bars.instrument_id.in_(instrument_ids),
            bars.bar_end_at == session,
            actions.active,
            actions.action_type.in_(_CASH_ACTIONS),
        )
        .group_by(actions.instrument_id)
    )


def _bars_at(
    connection: Connection, instrument_ids: Sequence[int], session: datetime
) -> dict[int, RowMapping]:
    """The bar of every instrument that ended exactly at ``session``, or ``MarketDataMissing``."""

    bars = ohlcv_bars.c
    statement = select(bars.instrument_id, bars.open, bars.close, bars.volume).where(
        bars.interval_code == "1d",
        bars.instrument_id.in_(instrument_ids),
        bars.bar_end_at == session,
    )
    rows = {row["instrument_id"]: row for row in connection.execute(statement).mappings()}
    missing = set(instrument_ids) - rows.keys()
    if missing:
        names = ", ".join(sorted(_symbols(connection, missing).values()))
        raise MarketDataMissing(
            f"no daily bar is stored for {names} at {_text(session)}; "
            "run `python -m data_pipeline ingest` first"
        )
    return rows


def _symbols(connection: Connection, instrument_ids: Collection[int]) -> Mapping[int, str]:
    """Names for messages; an instrument that is not stored keeps its id."""

    known = {
        row.instrument_id: row.canonical_symbol
        for row in connection.execute(
            select(instruments.c.instrument_id, instruments.c.canonical_symbol).where(
                instruments.c.instrument_id.in_(instrument_ids)
            )
        )
    }
    return {item: known.get(item, f"instrument {item}") for item in instrument_ids}


def _require_aware(stamp: datetime) -> None:
    if stamp.utcoffset() is None:
        raise ValueError("a session must be timezone-aware")


def _text(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat()
