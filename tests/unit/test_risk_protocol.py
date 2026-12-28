"""Stage 7 evaluation protocol: the predeclared dates, limits and numbers cannot move unnoticed."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import date

import pytest

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from portfolio_optimization.evaluation import protocol as stage_6
from risk_engine.evaluation import protocol


@pytest.fixture(scope="module")
def sessions() -> tuple[date, ...]:
    return stage_6.protocol_sessions(SessionCalendar(stage_6.CALENDAR_CODE))


def test_every_var_has_a_full_lookback_and_every_loss_follows_the_last(
    sessions: tuple[date, ...],
) -> None:
    """Session 1260 decides and 1261 trades, so the first loss is that of session 1262."""

    dates = protocol.return_dates(sessions)
    assert dates == sessions[1262 : 1262 + 166 * 21]
    assert (len(dates), dates[0], dates[-1]) == (3486, date(2013, 1, 7), date(2026, 11, 13))
    assert sessions.index(dates[0]) - 1 >= stage_6.LOOKBACK_RETURNS


def test_the_2008_replay_starts_with_the_first_return_and_ends_in_the_crisis(
    sessions: tuple[date, ...],
) -> None:
    dates = protocol.financial_crisis_decisions(sessions)
    assert (dates[0], dates[-1]) == (date(2008, 1, 3), date(2009, 5, 5))
    decided = [sessions.index(day) for day in dates]
    assert decided == list(range(1, 1 + 17 * 21, 21))
    # The last holding period is complete, and another one would not be.
    end = sessions.index(protocol.CRISES["financial_crisis"][1])
    assert decided[-1] + 22 <= end < decided[-1] + 21 + 22


@pytest.mark.parametrize(
    ("dates", "dropped"),
    [(protocol.return_dates, 2000), (protocol.financial_crisis_decisions, 100)],
)
def test_a_different_calendar_is_refused(
    dates: Callable[[Sequence[date]], tuple[date, ...]], dropped: int, sessions: tuple[date, ...]
) -> None:
    with pytest.raises(ValueError, match="differ from the protocol"):
        dates(sessions[:dropped] + sessions[dropped + 1 :])


def test_a_moved_holiday_is_noticed_between_decisions(sessions: tuple[date, ...]) -> None:
    """It changes neither the number of sessions nor any decision date, only one loss."""

    friday = sessions.index(date(2016, 5, 13))
    moved = (*sessions[:friday], date(2016, 5, 14), *sessions[friday + 1 :])
    assert stage_6.rebalance_dates(moved) == stage_6.rebalance_dates(sessions)
    with pytest.raises(ValueError, match="differ from the protocol"):
        protocol.return_dates(moved)


def test_crises_begin_and_end_with_a_session(sessions: tuple[date, ...]) -> None:
    assert list(protocol.CRISES) == ["financial_crisis", "covid", "rate_hikes"]
    for first, last in protocol.CRISES.values():
        assert first < last and {first, last} <= set(sessions)


def test_kupiecs_test_accepts_24_to_46_breaches() -> None:
    """Worked out here from the formula, so a slip in the locked numbers would show."""

    count, expected = protocol.RETURN_COUNT, 1 - protocol.LIMITS.confidence

    def p_value(breaches: int) -> float:
        rate = breaches / count
        log_ratio = breaches * math.log(rate / expected) + (count - breaches) * math.log(
            (1 - rate) / (1 - expected)
        )
        # Twice the log ratio is chi-squared with one degree of freedom.
        return math.erfc(math.sqrt(max(log_ratio, 0.0)))

    accepted = [item for item in range(1, 200) if p_value(item) >= protocol.SIGNIFICANCE]
    assert accepted == list(range(24, 47))
    assert (protocol.FEWEST_BREACHES, protocol.MOST_BREACHES) == (24, 46)


def test_shipped_defaults_are_the_evaluated_limits() -> None:
    """The results will describe the shipped defaults, so a changed default must be noticed."""

    assert load_settings("dev", environ={}).risk_engine == protocol.LIMITS
    assert load_settings("prod", environ={}).risk_engine == protocol.LIMITS


def test_equal_weight_holds_60_25_and_15_percent_of_the_groups() -> None:
    """The group limits were set by comparison with these shares."""

    groups = protocol.LIMITS.groups
    assert {name: len(group.instruments) * 5 for name, group in groups.items()} == {
        "equity": 60,
        "bond": 25,
        "commodity": 15,
    }
    assert {name: group.max_weight for name, group in groups.items()} == {
        "equity": 0.75,
        "bond": 1.0,
        "commodity": 0.30,
    }
