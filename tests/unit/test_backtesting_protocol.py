"""Stage 9 evaluation protocol: its dates, settings and numbers cannot move unnoticed."""

from __future__ import annotations

from datetime import date
from itertools import pairwise
from math import comb

import numpy as np
import pytest

from backtesting.contracts import settings_hash
from backtesting.evaluation import protocol
from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.universe import STAGE_1_UNIVERSE
from execution_engine.contracts import require_key
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from risk_engine.evaluation import protocol as stage_7


@pytest.fixture(scope="module")
def calendar() -> SessionCalendar:
    return SessionCalendar(stage_6.CALENDAR_CODE)


@pytest.fixture(scope="module")
def sessions(calendar: SessionCalendar) -> tuple[date, ...]:
    return stage_6.protocol_sessions(calendar)


@pytest.fixture(scope="module")
def decisions(calendar: SessionCalendar) -> tuple[date, ...]:
    return stage_6.locked_rebalance_dates(calendar)


def test_shipped_defaults_are_the_evaluated_settings() -> None:
    """The results will describe the shipped defaults, so a changed default must be noticed."""

    for environment in ("dev", "prod"):
        settings = load_settings(environment, environ={})
        assert settings_hash(settings) == protocol.SETTINGS_SHA256
    assert settings.backtesting.recovery_after_sessions == stage_7.RESET_AFTER_SESSIONS
    # What the protocol calls 22.5% of the account.
    assert settings.risk_engine.max_weight * settings.backtesting.sell_down_to == 0.225


def test_dates_and_data_are_those_of_the_earlier_stages(
    sessions: tuple[date, ...], decisions: tuple[date, ...]
) -> None:
    first, last = date(2013, 1, 3), date(2026, 10, 14)
    assert (len(decisions), decisions[0], decisions[-1]) == (166, first, last)
    assert len(stage_7.return_dates(sessions)) == 3486
    assert protocol.DATA_HASH_PREFIX == "2fd4aa194cb7"


def test_every_etf_has_a_raw_file_of_its_own() -> None:
    assert list(protocol.RAW_FILES) == [seed.source_symbol for seed in STAGE_1_UNIVERSE]
    assert len(set(protocol.RAW_FILES.values())) == len(STAGE_1_UNIVERSE)
    for symbol, digest in protocol.RAW_FILES.items():
        require_key(symbol, digest)


def test_the_strategies_are_the_seven_of_stage_6_and_forecast() -> None:
    settings = load_settings("dev", environ={})
    assert OPTIMIZED[protocol.STRATEGIES[0]] == settings.portfolio_optimization
    assert len(protocol.STRATEGIES) == 8
    assert set(protocol.STRATEGIES) == {
        *OPTIMIZED,
        "equal_weight",
        "inverse_volatility",
        "forecast",
    }


def test_no_forecast_can_act_before_the_first_test_year_is_over(
    sessions: tuple[date, ...], decisions: tuple[date, ...]
) -> None:
    """Stage 4 reported that its test years begin on 2015-04-29."""

    settings = load_settings("dev", environ={}).representation_learning
    second_year = sessions[sessions.index(date(2015, 4, 29)) + settings.test_sessions]
    able = [day for day in decisions if day >= second_year]
    assert (len(able), able[0]) == (126, protocol.FIRST_FORECAST_DECISION)


def test_the_future_is_changed_after_a_decision_in_the_covid_crash(
    decisions: tuple[date, ...],
) -> None:
    first, last = stage_7.CRISES["covid"]
    assert protocol.CHANGED_AFTER in decisions
    assert protocol.FIRST_FORECAST_DECISION < first < protocol.CHANGED_AFTER < last


def test_the_signal_covers_every_session_from_the_first_decision_to_the_last(
    sessions: tuple[date, ...], decisions: tuple[date, ...]
) -> None:
    span = sessions.index(decisions[-1]) - sessions.index(decisions[0]) + 1
    assert span == protocol.SIGNAL_SESSIONS


def test_shifts_are_different_even_and_never_close_to_the_real_signal() -> None:
    for count in (protocol.SHIFTS, protocol.SHIFTS_PER_MARKET):
        shifts = protocol.signal_shifts(count)
        assert len(set(shifts)) == count
        assert (shifts[0], shifts[-1]) == (252, 3466 - 252)
        steps = {later - earlier for earlier, later in pairwise(shifts)}
        assert max(steps) - min(steps) <= 1


def test_impossible_numbers_of_shifts_are_refused() -> None:
    every = 3466 - 2 * 252 + 1
    assert protocol.signal_shifts(every) == tuple(range(252, 3466 - 252 + 1))
    for count in (0, 1, every + 1):
        with pytest.raises(ValueError, match="different shifts"):
            protocol.signal_shifts(count)


def test_the_conclusion_follows_from_the_significance() -> None:
    """The p-value counts the real run among the shifted ones."""

    def p_value(as_good: int, shifts: int) -> float:
        return (1 + as_good) / (1 + shifts)

    limit, shifts = protocol.MOST_AS_GOOD, protocol.SHIFTS
    assert p_value(limit, shifts) <= protocol.SIGNIFICANCE < p_value(limit + 1, shifts)
    # In a made-up market, the real signal has to beat every shifted one.
    few = protocol.SHIFTS_PER_MARKET
    assert p_value(0, few) == protocol.SIGNIFICANCE < p_value(1, few)


def test_a_useless_signal_hardly_ever_fails_the_check_of_the_test() -> None:
    """Each market finds it with a probability of 5%, so more than four do in 0.3% of cases."""

    def more_than(found: int, probability: float) -> float:
        count = protocol.MARKETS
        return sum(
            comb(count, item) * probability**item * (1 - probability) ** (count - item)
            for item in range(found + 1, count + 1)
        )

    by_chance = more_than(protocol.MOST_FOUND_BY_CHANCE, protocol.SIGNIFICANCE)
    assert by_chance == pytest.approx(0.0026, abs=5e-5)
    # It could not pass for a useful one, and a useful one would rarely fail.
    assert more_than(protocol.FEWEST_FOUND - 1, protocol.SIGNIFICANCE) < 1e-10
    assert more_than(protocol.FEWEST_FOUND - 1, 0.8) > 0.98


@pytest.mark.parametrize("regime", [protocol.CALM, protocol.VOLATILE])
def test_returns_can_be_drawn_for_the_made_up_regimes(regime: protocol.MadeUpRegime) -> None:
    """A set of correlations is possible only if the matrix has no negative eigenvalue."""

    stock = np.arange(protocol.STOCKS + protocol.BONDS) < protocol.STOCKS
    correlations = np.where(
        stock[:, None] != stock,
        regime.correlation_between,
        np.where(stock, regime.correlation_of_stocks, regime.correlation_of_bonds),
    )
    np.fill_diagonal(correlations, 1.0)
    assert np.linalg.eigvalsh(correlations)[0] > 0.1


def test_the_volatile_regime_is_shorter_riskier_and_brings_losses() -> None:
    calm, volatile = protocol.CALM, protocol.VOLATILE
    assert volatile.stock_return < 0 < calm.stock_return
    assert volatile.stock_volatility > 2 * calm.stock_volatility
    assert volatile.average_sessions < calm.average_sessions
