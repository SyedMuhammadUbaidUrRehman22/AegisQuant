"""The market history that the evaluation trades on: returns, bars and dividends in memory."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date

import numpy as np
from sqlalchemy import Engine

from data_pipeline.ingestion.calendars import SessionCalendar
from execution_engine.contracts import Liquidity, MarketBar
from execution_engine.market import read_bars
from feature_engineering.persistence import FeatureRepository
from monte_carlo.calibration import ReturnPanel, read_return_panel
from monte_carlo.service import resolve_instruments
from portfolio_optimization.evaluation import protocol as stage_6


@dataclass(frozen=True, eq=False)
class MarketHistory:
    """Sessions are rows of ``panel``, the daily log returns. ``symbols`` name its columns.

    ``bars`` holds the bars of each session by instrument. It starts one session earlier than
    ``panel``, because the first return needs a close before it.
    """

    symbols: tuple[str, ...]
    panel: ReturnPanel
    bars: Sequence[Mapping[int, MarketBar]]

    def __post_init__(self) -> None:
        items = set(self.panel.instrument_ids)
        if len(self.symbols) != len(items) or len(self.bars) != len(self.panel.sessions) + 1:
            raise ValueError("a history needs a symbol per instrument and the bars of each session")
        for stamp, bars in zip(self.panel.sessions, self.bars[1:], strict=True):
            if bars.keys() != items or any(bar.session != stamp for bar in bars.values()):
                raise ValueError(f"the bars of {stamp.isoformat()} do not match the returns")

    def day(self, session: int) -> date:
        return self.panel.sessions[session].astimezone(UTC).date()

    def bars_of(self, session: int) -> Mapping[int, MarketBar]:
        return self.bars[session + 1]

    def known_returns(self, session: int, count: int) -> ReturnPanel | None:
        """The ``count`` returns that end with ``session``, None if there are not that many."""

        first = session + 1 - count
        if first < 0:
            return None
        rows, panel = slice(first, session + 1), self.panel
        return ReturnPanel(
            panel.instrument_ids, panel.sessions[rows], panel.values[rows], panel.sessions[session]
        )

    def liquidity(self, session: int, count: int) -> dict[int, Liquidity]:
        """What ``execution_engine.market.read_liquidity`` reads for the close of ``session``.

        As there, the volume is unknown (0) with fewer than ``count`` returns, and the volatility
        with fewer than two.
        """

        known = self.bars[max(0, session + 1 - count) : session + 2]
        result = {}
        for item in self.panel.instrument_ids:
            returns = np.diff(np.log([bars[item].close for bars in known]))
            volumes = [bars[item].volume for bars in known[-count:]]
            result[item] = Liquidity(
                instrument_id=item,
                price=known[-1][item].close,
                volatility=float(np.std(returns, ddof=1)) if len(returns) >= 2 else 0.0,
                volume=float(np.mean(volumes)) if len(returns) == count else 0.0,
            )
        return result


def read_history(
    engine: Engine, symbols: Sequence[str], calendar: SessionCalendar
) -> MarketHistory:
    """All sessions of Stage 6's protocol, read from the database."""

    days = stage_6.protocol_sessions(calendar)
    items = tuple(resolve_instruments(engine, symbols).values())
    panel = read_return_panel(
        FeatureRepository(engine),
        items,
        as_of=calendar.bounds(stage_6.LAST_SESSION)[1],
        # The first session has no return.
        lookback_sessions=len(days) - 1,
        calendar=calendar,
    )
    bars = [read_bars(engine, items, calendar.bounds(day)[1]) for day in days]
    return MarketHistory(tuple(symbols), panel, bars)
