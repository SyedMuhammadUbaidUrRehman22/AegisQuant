"""The cost of trading a share, as a part of its price: spread, temporary and permanent impact."""

from __future__ import annotations

import math
from dataclasses import dataclass

from config.settings import ExecutionEngineSettings


@dataclass(frozen=True)
class SquareRootImpact:
    """``cost`` is what ``execution_engine.contracts`` calls the cost of a fill."""

    half_spread: float
    temporary_impact: float
    permanent_impact: float

    def __post_init__(self) -> None:
        parts = (self.half_spread, self.temporary_impact, self.permanent_impact)
        if not all(0 <= part < math.inf for part in parts):
            raise ValueError("half_spread and both impacts must be finite and not negative")

    @classmethod
    def from_settings(cls, settings: ExecutionEngineSettings) -> SquareRootImpact:
        return cls(settings.half_spread, settings.temporary_impact, settings.permanent_impact)

    def cost(
        self,
        quantity: float,
        *,
        interval_volume: float,
        traded_before: float,
        session_volume: float,
        volatility: float,
    ) -> float:
        """Share of the price lost by trading ``quantity`` shares in one interval.

        ``interval_volume`` and ``session_volume`` are all shares that trade in that time, by
        anyone. ``traded_before`` is what the same order traded earlier in the session.
        ``volatility`` is that of daily returns, as a decimal.
        """

        # Written so that NaN is refused too.
        if not 0 < quantity <= interval_volume < math.inf:
            raise ValueError("quantity must be positive and at most the volume of the interval")
        if not 0 < session_volume < math.inf:
            raise ValueError("session_volume must be positive")
        if not 0 <= traded_before < math.inf:
            raise ValueError("traded_before must not be negative")
        if not 0 <= volatility < math.inf:
            raise ValueError("volatility must not be negative")

        temporary = self.temporary_impact * volatility * math.sqrt(quantity / interval_volume)
        # The permanent impact grows during this trade, so its average share pays half of it.
        traded = (traded_before + quantity / 2) / session_volume
        cost = self.half_spread + temporary + self.permanent_impact * volatility * traded
        if cost >= 1:
            raise ValueError(
                f"a cost of {cost:.0%} of the price would make a sale worth nothing; "
                "trade fewer shares per interval or check the volatility and the impact settings"
            )
        return cost
