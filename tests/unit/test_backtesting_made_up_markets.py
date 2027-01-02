"""The made-up markets: they have the numbers of the protocol, and the signal never looks ahead."""

from __future__ import annotations

import math
from itertools import groupby, pairwise, product

import numpy as np
import pytest

from backtesting.evaluation import made_up_markets, protocol
from backtesting.evaluation.made_up_markets import (
    OTHER_SIGNAL_SEEDS,
    OWN_SIGNAL_SEEDS,
    SIGNAL_SOURCE_SEEDS,
    CheckResult,
    check_shuffle_test,
    draw_returns,
    known_signal,
    made_up_market,
)
from backtesting.evaluation.shuffle import ShiftedRun, ShuffleResult
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.calibration import RegimeCalibration, ReturnPanel, calibrate_panel
from portfolio_optimization.evaluation import protocol as stage_6
from tests.unit.test_monte_carlo_calibration import _stamp


def test_every_market_has_seeds_of_its_own() -> None:
    seeds = [*OWN_SIGNAL_SEEDS, *OTHER_SIGNAL_SEEDS, *SIGNAL_SOURCE_SEEDS]
    assert len(set(seeds)) == len(seeds) == 3 * protocol.MARKETS


def test_returns_have_the_numbers_of_the_protocol() -> None:
    states, values = draw_returns(1, 120_000)
    stock = np.arange(20) < 12
    for state, regime in enumerate((protocol.CALM, protocol.VOLATILE)):
        mine = values[states == state]
        volatility = mine.std(axis=0) * math.sqrt(252)
        np.testing.assert_allclose(volatility[stock], regime.stock_volatility, rtol=0.03)
        np.testing.assert_allclose(volatility[~stock], regime.bond_volatility, rtol=0.03)
        # The standard error is 0.035 for stocks in the volatile regime.
        np.testing.assert_allclose(mine[:, stock].mean() * 252, regime.stock_return, atol=0.12)
        np.testing.assert_allclose(mine[:, ~stock].mean() * 252, regime.bond_return, atol=0.03)
        correlations = np.corrcoef(mine.T)
        among_stocks = correlations[:12, :12][~np.eye(12, dtype=bool)]
        among_bonds = correlations[12:, 12:][~np.eye(8, dtype=bool)]
        np.testing.assert_allclose(among_stocks, regime.correlation_of_stocks, atol=0.03)
        np.testing.assert_allclose(among_bonds, regime.correlation_of_bonds, atol=0.03)
        np.testing.assert_allclose(correlations[:12, 12:], regime.correlation_between, atol=0.03)
        lengths = [len(list(group)) for key, group in groupby(states) if key == state]
        assert np.mean(lengths) == pytest.approx(regime.average_sessions, rel=0.12)


def test_the_signal_is_the_probability_over_all_possible_histories() -> None:
    """Add up the probability of each of the 256 ways in which eight sessions can go."""

    _, values = draw_returns(3, 8)
    returns = 3 * values[:, 0]  # Large enough to change the probability a lot.
    regimes = (protocol.CALM, protocol.VOLATILE)
    for length in range(1, 9):
        total = volatile = 0.0
        for path in product((0, 1), repeat=length):
            likelihood = 1.0 if path[0] == 0 else 0.0  # Every market begins in the calm regime.
            for before, after in pairwise(path):
                leave = 1 / regimes[before].average_sessions
                likelihood *= leave if after != before else 1 - leave
            for state, value in zip(path, returns, strict=False):
                deviation = regimes[state].stock_volatility / math.sqrt(252)
                distance = (value - regimes[state].stock_return / 252) / deviation
                likelihood *= math.exp(-(distance**2) / 2) / deviation
            total += likelihood
            volatile += likelihood * path[-1]
        calculated = known_signal(returns[:length])[-1]
        np.testing.assert_allclose(calculated, [1 - volatile / total, volatile / total], atol=1e-12)


@pytest.mark.parametrize("signal_seed", [4, 5])
def test_regimes_know_one_stock_up_to_each_close(signal_seed: int) -> None:
    """Of the market itself, or of another one."""

    sessions = [_stamp(session) for session in range(900)]
    panel, regimes = made_up_market(4, signal_seed, sessions)
    np.testing.assert_array_equal(panel.values, draw_returns(4, 900)[1])
    seen = draw_returns(signal_seed, 900)[1][:, 0]
    for last in (700, 701, 850):
        window = ReturnPanel(
            panel.instrument_ids,
            panel.sessions[: last + 1],
            panel.values[: last + 1],
            panel.sessions[last],
        )
        estimate = calibrate_panel(window, drift="zero", regimes=regimes).regimes
        assert isinstance(estimate, RegimeCalibration)
        np.testing.assert_allclose(
            estimate.parameters.initial, known_signal(seen[: last + 1])[-1], atol=1e-12
        )
        np.testing.assert_allclose(
            estimate.parameters.transition, [[124 / 125, 1 / 125], [1 / 40, 39 / 40]]
        )


def _results(found: int) -> tuple[ShuffleResult, ...]:
    """20 markets, of which ``found`` have a signal that beats all shifted ones."""

    return tuple(
        ShuffleResult(
            ShiftedRun(0, 0.5, 0.1, 0.2),
            (ShiftedRun(252, 0.4 if market < found else 0.5, 0.1, 0.2),) * 19,
            0,
        )
        for market in range(20)
    )


@pytest.mark.parametrize(
    ("found", "by_chance", "passed"), [(12, 4, True), (11, 4, False), (12, 5, False), (20, 0, True)]
)
def test_the_check_passes_only_within_both_limits(found: int, by_chance: int, passed: bool) -> None:
    result = CheckResult(_results(found), _results(by_chance))
    assert (result.found, result.found_by_chance) == (found, by_chance)
    assert result.passed == passed


def test_a_small_check_runs_from_the_seeds_to_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """One market of each kind and the first 12 decisions, with the code of the full check."""

    decisions = stage_6.locked_rebalance_dates(SessionCalendar(stage_6.CALENDAR_CODE))[:12]
    monkeypatch.setattr(stage_6, "locked_rebalance_dates", lambda calendar: decisions)
    monkeypatch.setattr(protocol, "SIGNAL_SESSIONS", 11 * 21 + 1)
    monkeypatch.setattr(protocol, "CLOSEST_SHIFT", 60)
    monkeypatch.setattr(protocol, "SHIFTS_PER_MARKET", 4)
    monkeypatch.setattr(made_up_markets, "OWN_SIGNAL_SEEDS", range(1, 2))
    monkeypatch.setattr(made_up_markets, "OTHER_SIGNAL_SEEDS", range(1, 2))
    monkeypatch.setattr(made_up_markets, "SIGNAL_SOURCE_SEEDS", range(2, 3))
    result = check_shuffle_test()
    (own,), (other,) = result.own_signal, result.other_signal
    assert [run.shift for run in own.shifted] == [60, 97, 134, 172]
    # The own signal describes the risk of this market, so the estimate is better without a shift.
    assert own.as_good["risk_error"] == 0
    # The same market with another signal is another run.
    assert other.real != own.real
