"""Stage 6 evaluation protocol: the predeclared dates and numbers cannot move unnoticed."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from portfolio_optimization.evaluation import protocol


@pytest.fixture(scope="module")
def calendar() -> SessionCalendar:
    return SessionCalendar(protocol.CALENDAR_CODE)


@pytest.fixture(scope="module")
def sessions(calendar: SessionCalendar) -> tuple[date, ...]:
    return protocol.protocol_sessions(calendar)


def test_the_calendar_alone_reproduces_the_locked_dates(
    calendar: SessionCalendar, sessions: tuple[date, ...]
) -> None:
    dates = protocol.locked_rebalance_dates(calendar)
    assert len(dates) == 166
    assert dates[:2] == (date(2013, 1, 3), date(2013, 2, 4))
    assert dates[-1] == date(2026, 10, 14)
    assert [sessions.index(day) for day in dates] == list(range(1260, 1260 + 166 * 21, 21))


def test_a_different_calendar_is_refused(
    calendar: SessionCalendar, sessions: tuple[date, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = sessions[:2000] + sessions[2001:]
    monkeypatch.setattr(protocol, "protocol_sessions", lambda _: changed)
    with pytest.raises(ValueError, match="differ from the protocol"):
        protocol.locked_rebalance_dates(calendar)


def test_only_complete_holding_periods_are_kept() -> None:
    """Session 1260 decides, 1261 trades and 1282 ends the holding period."""

    days = tuple(date(2000, 1, 1) + timedelta(days=offset) for offset in range(1283))
    assert protocol.rebalance_dates(days) == (days[1260],)
    assert protocol.rebalance_dates(days[:-1]) == ()
    assert protocol.rebalance_dates(days[:10]) == ()


def test_exit_periods_hold_553_sessions_with_a_full_lookback(sessions: tuple[date, ...]) -> None:
    counts = {
        name: sum(first <= day <= last for day in sessions)
        for name, (first, last) in protocol.EXIT_PERIODS.items()
    }
    assert counts == {"calm": 251, "covid": 51, "rate_hikes": 251}
    for first, last in protocol.EXIT_PERIODS.values():
        assert sessions.index(first) >= protocol.LOOKBACK_RETURNS and last in sessions


def test_shipped_defaults_are_the_evaluated_settings() -> None:
    """The results will describe the shipped defaults, so a changed default must be noticed."""

    settings = load_settings("dev", environ={})
    portfolio = settings.portfolio_optimization
    assert portfolio == load_settings("prod", environ={}).portfolio_optimization
    assert (portfolio.expected_returns, portfolio.regime_effect) == ("equal_weight", "covariance")
    assert portfolio.max_weight == protocol.MAX_WEIGHT
    assert portfolio.risk_aversion == protocol.RISK_AVERSION
    assert portfolio.cost_per_side == protocol.COST_PER_SIDE
    assert portfolio.stressed_risk_multiplier == protocol.STRESSED_RISK_MULTIPLIER
    assert portfolio.holding_sessions == protocol.HOLDING_SESSIONS
    assert settings.monte_carlo.lookback_sessions == protocol.LOOKBACK_RETURNS
