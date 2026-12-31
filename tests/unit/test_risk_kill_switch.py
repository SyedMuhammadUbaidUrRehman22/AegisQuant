"""The kill switch, with returns worked out by hand."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from risk_engine.kill_switch import KillSwitch, Trip

LIMIT = 0.15
FIRST = datetime(2020, 3, 2, 21, tzinfo=UTC)


def _follow(returns: Sequence[float], switch: KillSwitch | None = None) -> list[KillSwitch]:
    """The switch after each of ``returns``, on consecutive days from ``FIRST``."""

    states = []
    switch = switch or KillSwitch()
    for day, daily_return in enumerate(returns):
        switch = switch.after_close(FIRST + timedelta(days=day), daily_return, LIMIT)
        states.append(switch)
    return states


def test_it_trips_at_the_first_close_above_the_limit_and_stays_tripped() -> None:
    """The value goes to 1.25, 1.125, 1.035 and 1.3455, so the falls are 0%, 10%, 17.2% and 0%."""

    states = _follow([0.25, -0.10, -0.08, 0.30])
    assert [item.value for item in states] == pytest.approx([1.25, 1.125, 1.035, 1.3455])
    assert [item.drawdown for item in states] == pytest.approx([0.0, 0.10, 0.172, 0.0])
    assert [item.trip is None for item in states] == [True, True, False, False]
    trip = states[2].trip
    assert trip is not None and trip.session == FIRST + timedelta(days=2)
    assert trip.drawdown == pytest.approx(0.172)
    assert states[3].trip == trip


def test_a_deeper_fall_keeps_the_first_trip() -> None:
    first, second = _follow([-0.20, -0.20])
    assert second.drawdown == pytest.approx(0.36)
    assert second.trip == first.trip is not None


def test_many_small_falls_count_together() -> None:
    """Five falls of 3% leave 85.9%, and a sixth leaves 83.3%."""

    assert [item.trip is None for item in _follow([-0.03] * 6)] == [True] * 5 + [False]


def test_a_reset_starts_a_new_peak_at_todays_value() -> None:
    """After a reset at 0.8, a fall of 10% to 0.72 is no trip. A fall to 0.6624, by 17.2%, is."""

    tripped = _follow([-0.20])[-1]
    fresh = tripped.reset()
    assert (fresh.value, fresh.peak, fresh.drawdown, fresh.trip) == (0.8, 0.8, 0.0, None)
    states = _follow([-0.10, -0.08], fresh)
    assert [item.drawdown for item in states] == pytest.approx([0.10, 0.172])
    assert [item.trip is None for item in states] == [True, False]


def test_only_a_tripped_switch_can_be_reset() -> None:
    """Resetting early would move the peak down and hide the fall so far."""

    with pytest.raises(ValueError, match="nothing to reset"):
        _follow([-0.14])[-1].reset()


@pytest.mark.parametrize(
    ("daily_return", "trips"), [(-0.1499, False), (-0.15, False), (-0.1501, True)]
)
def test_a_fall_of_exactly_the_limit_does_not_trip(daily_return: float, trips: bool) -> None:
    """Computed as 1 - 0.85, the drawdown is a little more than 0.15."""

    assert (_follow([daily_return])[-1].trip is not None) == trips


@pytest.mark.parametrize("daily_return", [math.nan, math.inf, -1.0, -1.5])
def test_impossible_returns_are_refused(daily_return: float) -> None:
    """A drawdown that is not a number would never be above the limit."""

    with pytest.raises(ValueError, match="value must be positive"):
        _follow([daily_return])


@pytest.mark.parametrize(
    ("value", "peak"), [(1.1, 1.0), (0.0, 1.0), (math.nan, 1.0), (1.0, math.inf)]
)
def test_impossible_values_are_refused(value: float, peak: float) -> None:
    with pytest.raises(ValueError, match="value must be positive"):
        KillSwitch(value, peak)


@pytest.mark.parametrize(
    ("session", "drawdown", "message"),
    [
        (FIRST.replace(tzinfo=None), 0.2, "timezone-aware"),
        (FIRST, 20.0, "decimal between 0 and 1"),
        (FIRST, 0.0, "decimal between 0 and 1"),
    ],
)
def test_impossible_trips_are_refused(session: datetime, drawdown: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Trip(session, drawdown)


def test_a_fall_after_a_trip_counts_from_the_higher_peak() -> None:
    trip = Trip(datetime(2026, 12, 4, 21, tzinfo=UTC), 0.20)  # 80 is 20% below a peak of 100.
    assert trip.drawdown_since(np.array([80.0, 90.0])) == pytest.approx(0.10)
    assert trip.drawdown_since(np.array([80.0, 110.0])) == 0
    assert trip.drawdown_since(np.array([80.0, 200.0, 120.0])) == pytest.approx(0.40)
