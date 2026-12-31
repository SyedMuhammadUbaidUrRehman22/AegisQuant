"""Predeclared Stage 8 evaluation numbers, fixed before any order was simulated on real prices.

``docs/stage_8_evaluation_protocol.md`` explains them. Data, decision dates and crises are those of
Stages 6 and 7. The evaluation takes its settings from here and not from the configuration, so
changing a default later cannot change what was evaluated.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from config.settings import (
    ExecutionEngineSettings,
    InstrumentGroup,
    LiquidationSettings,
    RiskEngineSettings,
)
from execution_engine.contracts import Algorithm
from portfolio_optimization.evaluation import protocol as stage_6
from risk_engine.evaluation import protocol as stage_7

DATA_HASH_PREFIX = stage_7.DATA_HASH_PREFIX

# fmt: off
VOLUME_CURVE = (0.13, 0.08, 0.07, 0.06, 0.055, 0.05, 0.05, 0.05, 0.055, 0.06, 0.07, 0.09, 0.18)
# fmt: on
EXECUTION = ExecutionEngineSettings(
    starting_cash=Decimal(1_000_000),
    algorithm="vwap",
    volume_curve=VOLUME_CURVE,
    max_participation=0.10,
    cash_buffer=0.005,
    half_spread=0.0002,
    temporary_impact=1.0,
    permanent_impact=0.314,
    risk_aversion=1e-6,
    liquidity_sessions=20,
    liquidation=LiquidationSettings(fraction=1.0, max_participation=0.20, max_sessions=5),
)


def _group(max_weight: float, symbols: str) -> InstrumentGroup:
    return InstrumentGroup(max_weight=max_weight, instruments=tuple(symbols.split()))


# Stage 7's limits, and the one that it did not have: ``recovery_max_var``.
RISK = RiskEngineSettings(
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
    recovery_max_var=0.0125,
)

# The test: the average cost of the orders of one strategy with the starting cash above, without
# those of the first purchase, against the formula of Almgren, Thum, Hauptmann and Li (2005) and
# the cost that Stage 6 assumed.
TESTED_STRATEGY = "ewma"
PUBLISHED_TEMPORARY, PUBLISHED_EXPONENT, PUBLISHED_PERMANENT = 0.142, 0.6, 0.314
HIGHEST_COST = stage_6.COST_PER_SIDE

# Described only, never tested.
LARGER_ACCOUNTS = (Decimal(10_000_000), Decimal(100_000_000))
ALGORITHMS: tuple[Algorithm, ...] = ("vwap", "twap", "almgren_chriss")
LARGEST_ORDERS = 10

# The replays. A fixed rule stands in for the person who decides after a trip.
AfterTrip = Literal["no switch", "hold", "liquidate"]
RUNS: tuple[AfterTrip, ...] = ("no switch", "hold", "liquidate")
RECOVERY_AFTER_SESSIONS = stage_7.RESET_AFTER_SESSIONS
CRISES = stage_7.CRISES
