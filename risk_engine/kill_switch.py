"""The kill switch as a pure rule: when it trips and what a reset does.

``KillSwitch()`` is the switch at the close of the first purchase. ``after_close`` moves it on by
one session. Every session must be passed in order, because a skipped one could hide a trip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime

from portfolio_optimization.contracts import FloatArray
from risk_engine.contracts import is_above


@dataclass(frozen=True)
class Trip:
    """The close at which the drawdown was above its limit for the first time, and how deep."""

    session: datetime
    drawdown: float

    def __post_init__(self) -> None:
        if self.session.utcoffset() is None:
            raise ValueError("session must be timezone-aware")
        if not 0 < self.drawdown <= 1:
            raise ValueError("drawdown must be a decimal between 0 and 1")

    def drawdown_since(self, values: FloatArray) -> float:
        """How far the last of ``values`` is below the peak before the trip, or a higher one since.

        ``values`` are what the holdings are worth at every close from that of the trip on.
        """

        peak = max(float(values[0]) / (1.0 - self.drawdown), float(values.max()))
        return 1.0 - float(values[-1]) / peak


@dataclass(frozen=True)
class KillSwitch:
    """The switch after one close.

    ``value`` is what the holdings are worth after costs, as a multiple of the first purchase.
    ``peak`` is the highest value since the first purchase or the last reset. ``trip`` is None while
    the switch has not tripped.
    """

    value: float = 1.0
    peak: float = 1.0
    trip: Trip | None = None

    def __post_init__(self) -> None:
        if not 0 < self.value <= self.peak < math.inf:
            raise ValueError("value must be positive and not above its peak")

    @property
    def drawdown(self) -> float:
        """The fall from the peak: 0.15 is a loss of 15%."""

        return 1.0 - self.value / self.peak

    def after_close(
        self, session: datetime, daily_return: float, max_drawdown: float
    ) -> KillSwitch:
        """The switch one session later. ``daily_return`` is simple and after costs.

        A switch that has tripped keeps its trip, even if the loss is recovered.
        """

        value = self.value * (1.0 + daily_return)
        moved = replace(self, value=value, peak=max(self.peak, value))
        if moved.trip is None and is_above(moved.drawdown, max_drawdown):
            return replace(moved, trip=Trip(session, moved.drawdown))
        return moved

    def reset(self) -> KillSwitch:
        """The switch after a person reset it: from here on, drawdown counts from today's value.

        Refused unless the switch has tripped, because it would hide a loss from the switch.
        """

        if self.trip is None:
            raise ValueError("the kill switch has not tripped, so there is nothing to reset")
        return KillSwitch(self.value, self.value)
