"""The value of the account, calculated a second time in another way.

It uses only the starting cash, the fills, the dividends per share and the closes, and none of the
engine's books, orders or states. Shares are added up for all sessions at once.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime

import numpy as np

from execution_engine.contracts import Fill
from monte_carlo.contracts import FloatArray


def account_values(
    starting_cash: float,
    fills: Iterable[Fill],
    *,
    sessions: Sequence[datetime],
    instrument_ids: Sequence[int],
    closes: FloatArray,
    dividends: FloatArray,
) -> FloatArray:
    """Dollars at the close of each of ``sessions``. The first is the one at which the account was
    opened. ``closes`` and ``dividends`` are per share, with a row per session and a column per
    instrument."""

    row = {stamp: number for number, stamp in enumerate(sessions)}
    column = {item: number for number, item in enumerate(instrument_ids)}
    traded = np.zeros(closes.shape)
    paid = np.zeros(len(sessions))
    for fill in fills:
        shares = fill.quantity if fill.side == "buy" else -fill.quantity
        traded[row[fill.session], column[fill.instrument_id]] += shares
        paid[row[fill.session]] += shares * float(fill.price)
    held = traded.cumsum(axis=0)
    # A dividend goes to whoever held the share at the close before.
    received = (held[:-1] * dividends[1:]).sum(axis=1)
    cash = starting_cash - paid.cumsum() + np.append(0.0, received.cumsum())
    return np.asarray(cash + (held * closes).sum(axis=1), dtype=np.float64)
