"""Predeclared Stage 6 evaluation dates and numbers, fixed before any performance was computed.

``docs/stage_6_evaluation_protocol.md`` explains them. The evaluation takes them from here and not
from the configuration, so changing a default later cannot change what was evaluated.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.hashing import sha256_bytes

CALENDAR_CODE = "XNYS"
FIRST_SESSION = date(2008, 1, 2)
LAST_SESSION = date(2026, 12, 4)

LOOKBACK_RETURNS = 1260
HOLDING_SESSIONS = 21
EXECUTION_DELAY_SESSIONS = 1  # Decide at one close and trade at the next.
REBALANCE_COUNT = 166
# SHA-256 of the ISO dates joined by newlines.
REBALANCE_DATES_SHA256 = "fcd295d53381d40a1d2bc1a58cac7e5a73529d8f51b82849abb52efbc1c92d53"

MAX_WEIGHT = 0.25
RISK_AVERSION = 5.0
COST_PER_SIDE = 0.0005
STRESSED_RISK_MULTIPLIER = 2.0
EWMA_DECAY = 0.97

BOOTSTRAP_BLOCK_SESSIONS = 21
BOOTSTRAP_REPLICATIONS = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 0

# Every session in these periods must solve. The last two are Stage 3's stress windows.
EXIT_PERIODS: dict[str, tuple[date, date]] = {
    "calm": (date(2017, 1, 3), date(2017, 12, 29)),
    "covid": (date(2020, 2, 19), date(2020, 4, 30)),
    "rate_hikes": (date(2022, 1, 3), date(2022, 12, 30)),
}


def protocol_sessions(calendar: SessionCalendar) -> tuple[date, ...]:
    """Every exchange session from ``FIRST_SESSION`` to ``LAST_SESSION``."""

    return calendar.expected_completed_sessions(
        FIRST_SESSION, LAST_SESSION + timedelta(days=1), as_of=calendar.bounds(LAST_SESSION)[1]
    )


def rebalance_dates(sessions: Sequence[date]) -> tuple[date, ...]:
    """Decision dates for consecutive exchange ``sessions``.

    The first session has no return, so session ``LOOKBACK_RETURNS`` (counted from zero) is the
    first with a full lookback behind it. A decision at session ``d`` trades at the close of
    ``d + 1`` and is held to the close of ``d + 1 + HOLDING_SESSIONS``. Decisions whose holding
    period is not complete are left out.
    """

    stop = len(sessions) - EXECUTION_DELAY_SESSIONS - HOLDING_SESSIONS
    return tuple(sessions[LOOKBACK_RETURNS : max(stop, 0) : HOLDING_SESSIONS])


def locked_rebalance_dates(calendar: SessionCalendar) -> tuple[date, ...]:
    """The predeclared decision dates, rebuilt from the exchange calendar; raises if they moved."""

    dates = rebalance_dates(protocol_sessions(calendar))
    digest = sha256_bytes("\n".join(day.isoformat() for day in dates).encode())
    if len(dates) != REBALANCE_COUNT or digest != REBALANCE_DATES_SHA256:
        raise ValueError(f"rebalance dates differ from the protocol: {len(dates)} dates, {digest}")
    return dates
