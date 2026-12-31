"""Predeclared Stage 9 evaluation numbers, fixed before any walk-forward run on real prices.

``docs/stage_9_evaluation_protocol.md`` explains them. The data, the decision dates, the measured
returns and the bootstrap are those of Stages 6 and 7, and are locked in their protocols.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

from backtesting.contracts import Step
from risk_engine.evaluation import protocol as stage_7

DATA_HASH_PREFIX = stage_7.DATA_HASH_PREFIX
# The raw files that all prices come from, by their SHA-256. The hash above only covers returns, but
# the run also uses opening prices, volumes, dividends and splits.
RAW_FILES: Mapping[str, str] = {
    "SPY": "a7ddd7879840da4202f73c5596a786f22e1d6f92b590d90768c2e03c59e961aa",
    "QQQ": "1e5e498a573b66584e6548857e6fb9a0d958afcb3fdb439e24e316b70c439d46",
    "IWM": "ef7f8adf0a3669f1c47aa947cd401b374a9cc403d56b88ba724db5eab76267de",
    "DIA": "ebf2714164c70b073e8b8f585ea491cfdb5f6f9fd48054ffb59a5b8c905cb14a",
    "EFA": "1bbaa92693e44034008a815b977da6e76d5449f127b2e73144bdf75f4dc52bab",
    "EEM": "ea22af15bf29ae2d9c959effde1089a6f2cb5a3eb7903f6eb47f671a75f0b371",
    "VNQ": "901893037be699c083d6f16c1f72c07c31c02d8d0ead59ba18d4ddb41890300d",
    "TLT": "a1d48d0c0669a05ef4b59b76c23e0be16da5cbdeebaa079352ef87eb0db4e94b",
    "IEF": "b40729fae4702a54f438dc4313211b5916d9ef076e78ce1a12288b98e12b2bf6",
    "SHY": "8e50d4ef15dc68d673bfeef3423b4ea06f6e1adad3431baab60dc6d78d780acf",
    "LQD": "5d5a1f1ebdbc449c0b95b1b643b777ab1e442fb3e0cfc63d3da0dcc84039756f",
    "HYG": "f1c1fe2dedb1edd311cca6ba1b2d6582e04465ea3300facf8e777a0e5bd1f9e5",
    "GLD": "948298d4530edd5157e4367251ae0175280e062c1f299ef93c892e92a4abf398",
    "SLV": "d3a4b0e4bd133e55a75f4a08cf08e672026da3919e8acd12ccf3c606772a9658",
    "USO": "c4c480831c62cd807a9fea9f3f15b2cfb7fa1789dfb56a1dcaf8a2b5b9c076f6",
    "XLE": "cdeada9a4c720bda04e559efd68a8b154ae9f0412c000661b42dc2aef810a683",
    "XLF": "befbd5547a659aeaa32f362fe5e387eabdf3fbf6a2d8aa9d6735cde87eba4a09",
    "XLK": "39b9df27a737daf14810899b65466b1fab3d7a974e263fcdea291b224148c30b",
    "XLP": "69272b41d9ed0107ce72903f9798a7a58b31368764db60b118ba5038f18e1968",
    "XLU": "fb435885ad9291d37febde60d0bb4534d6f7929abf9cef3cd640b5e51ee14104",
}
# The run uses the shipped settings of every stage. This is their ``contracts.settings_hash``.
SETTINGS_SHA256 = "fffa43487506f12600133e560892acd339414f169f0d3aac906fe1e85e915be0"

# The first is the default strategy, which makes the run on the database. The second is new. The
# others are those of Stage 6, for comparison.
STRATEGIES = (
    "regime",
    "forecast",
    "ewma",
    "regime_risk_aversion",
    "minimum_variance",
    "historical_returns",
    "equal_weight",
    "inverse_volatility",
)
# Before this decision date, no forecast model has a finished test year behind it.
FIRST_FORECAST_DECISION = date(2016, 5, 5)

# The leakage tests: all prices after this decision date are changed, and one leak at a time is
# built into each of these steps.
CHANGED_AFTER = date(2020, 3, 9)
PLANTED_LEAKS: tuple[Step, ...] = ("features", "regimes", "forecasts", "portfolio")

# The shuffle test. The signal is the probability of the volatile regime on every session from the
# first decision date to the last.
SIGNAL_SESSIONS = 3466
SHIFTS = 1000
CLOSEST_SHIFT = 252
SIGNIFICANCE = 0.05
# If more shifted runs than this do at least as well as the real one, nothing was found.
MOST_AS_GOOD = 49


@dataclass(frozen=True)
class MadeUpRegime:
    """One regime of the made-up markets. Volatilities and returns are per year."""

    average_sessions: int
    stock_return: float
    bond_return: float
    stock_volatility: float
    bond_volatility: float
    correlation_of_stocks: float
    correlation_of_bonds: float
    correlation_between: float


# The check of the shuffle test itself, on made-up markets with the dates of the real one.
CALM = MadeUpRegime(
    average_sessions=125,
    stock_return=0.22,
    bond_return=0.03,
    stock_volatility=0.14,
    bond_volatility=0.06,
    correlation_of_stocks=0.70,
    correlation_of_bonds=0.70,
    correlation_between=-0.15,
)
VOLATILE = MadeUpRegime(
    average_sessions=40,
    stock_return=-0.40,
    bond_return=0.03,
    stock_volatility=0.34,
    bond_volatility=0.08,
    correlation_of_stocks=0.85,
    correlation_of_bonds=0.70,
    correlation_between=-0.25,
)
STOCKS, BONDS = 12, 8
# So many markets with their own signal, and as many with the signal of another market.
MARKETS = 20
SHIFTS_PER_MARKET = 19
FEWEST_FOUND = 12
MOST_FOUND_BY_CHANCE = 4


def signal_shifts(count: int) -> tuple[int, ...]:
    """``count`` different shifts in sessions, spread evenly over all that are allowed.

    The signal is a circle: after its last session comes the first one. A shift is allowed if it is
    at least ``CLOSEST_SHIFT`` sessions long in both directions, so that no shifted signal is nearly
    the real one.
    """

    longest = SIGNAL_SESSIONS - CLOSEST_SHIFT
    if not 2 <= count <= longest - CLOSEST_SHIFT + 1:
        raise ValueError(f"there are no {count} different shifts to spread")
    return tuple(
        CLOSEST_SHIFT + (longest - CLOSEST_SHIFT) * item // (count - 1) for item in range(count)
    )
