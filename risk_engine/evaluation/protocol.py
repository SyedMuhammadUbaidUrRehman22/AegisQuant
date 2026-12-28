"""Predeclared Stage 7 evaluation dates, limits and numbers, fixed before any VaR was computed.

``docs/stage_7_evaluation_protocol.md`` explains them. Data, decision dates, timing and costs are
those of Stage 6's protocol. The evaluation takes its limits from here and not from the
configuration, so changing a default later cannot change what was evaluated.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from config.settings import InstrumentGroup, RiskEngineSettings
from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.evaluation import protocol as stage_6

# Stage 6's results rest on returns with this hash. Other returns are refused.
DATA_HASH_PREFIX = "2fd4aa194cb7"


def _group(max_weight: float, symbols: str) -> InstrumentGroup:
    return InstrumentGroup(max_weight=max_weight, instruments=tuple(symbols.split()))


LIMITS = RiskEngineSettings(
    confidence=0.99,
    max_var=0.025,
    max_weight=0.25,
    groups={
        "equity": _group(0.75, "SPY QQQ IWM DIA EFA EEM VNQ XLE XLF XLK XLP XLU"),
        "bond": _group(1.0, "TLT IEF SHY LQD HYG"),
        "commodity": _group(0.30, "GLD SLV USO"),
    },
    warn_drawdown=0.10,
    max_drawdown=0.15,
    max_signal_age_sessions=5,
    max_missed_refits=1,
    volatility_decay=0.94,
    volatility_start_sessions=60,
)

# Kupiec's test: the deciding VaR of every close against the loss of the next session.
RETURN_COUNT = 3486
# SHA-256 of the ISO dates joined by newlines, here and below.
RETURN_DATES_SHA256 = "f88bc1792aa192c7f22fd0475e3387000c3250324aa6acece1717628d6bedbb2"
SIGNIFICANCE = 0.05
# With 34.86 expected, the test accepts from the first to the second number of breaches.
FEWEST_BREACHES, MOST_BREACHES = 24, 46

# Described only, never tested.
SECOND_CONFIDENCE = 0.95
CLUSTER_SESSIONS = 21
SCENARIOS = SimulationConfig(n_paths=10_000, n_steps=1, seed=0)

# The replays. A person resets the kill switch in reality, a fixed rule does so here: at the first
# decision at least this many sessions after the trip.
RESET_AFTER_SESSIONS = 63
CRISES: dict[str, tuple[date, date]] = {
    # From the first return to the end of the recession.
    "financial_crisis": (date(2008, 1, 3), date(2009, 6, 30)),
    "covid": stage_6.EXIT_PERIODS["covid"],
    "rate_hikes": stage_6.EXIT_PERIODS["rate_hikes"],
}
FINANCIAL_CRISIS_DECISIONS = 17
FINANCIAL_CRISIS_DATES_SHA256 = "7602133399f1472747cc8445020cb8578138f31cb9917170f1a2f1e58c61f6ec"


def return_dates(sessions: Sequence[date]) -> tuple[date, ...]:
    """The sessions whose loss is compared with the VaR of the close before.

    They run without a gap from the day after Stage 6's first trade to the end of its last holding
    period. ``sessions`` are Stage 6's ``protocol_sessions``. Raises if they gave other dates.
    """

    decisions = stage_6.rebalance_dates(sessions)
    first = sessions.index(decisions[0]) + stage_6.EXECUTION_DELAY_SESSIONS + 1
    stop = sessions.index(decisions[-1]) + stage_6.EXECUTION_DELAY_SESSIONS + 1
    dates = sessions[first : stop + stage_6.HOLDING_SESSIONS]
    return _locked(dates, RETURN_COUNT, RETURN_DATES_SHA256)


def financial_crisis_decisions(sessions: Sequence[date]) -> tuple[date, ...]:
    """Decision dates of the 2008 replay: every holding period that ends within the crisis.

    Stage 6's own dates start in 2013, when five years of returns exist. ``sessions`` are the same
    as for ``return_dates``, and other dates raise here too.
    """

    first, last = CRISES["financial_crisis"]
    days = [day for day in sessions if first <= day <= last]
    stop = len(days) - stage_6.EXECUTION_DELAY_SESSIONS - stage_6.HOLDING_SESSIONS
    dates = days[: max(stop, 0) : stage_6.HOLDING_SESSIONS]
    return _locked(dates, FINANCIAL_CRISIS_DECISIONS, FINANCIAL_CRISIS_DATES_SHA256)


def _locked(dates: Sequence[date], count: int, digest: str) -> tuple[date, ...]:
    found = sha256_bytes("\n".join(day.isoformat() for day in dates).encode())
    if len(dates) != count or found != digest:
        raise ValueError(f"dates differ from the protocol: {len(dates)} dates, {found}")
    return tuple(dates)
