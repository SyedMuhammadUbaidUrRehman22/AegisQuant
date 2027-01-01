"""The measures of a strategy, checked by hand, by brute force and with the numbers of a paper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backtesting.evaluation import protocol
from backtesting.evaluation.measures import (
    best_by_luck,
    confidence_above,
    deflated_sharpe_ratio,
    judge_ratios,
    perform,
    resampled_ratios,
    sortino_ratio,
)
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import compare_sharpe_ratios, sharpe_ratio

STRATEGIES = len(protocol.STRATEGIES)


def _excess(sessions: int = 300, mean: float = 0.0005) -> FloatArray:
    return np.random.default_rng(3).standard_t(5, sessions) * 0.008 + mean


def test_only_days_below_cash_count_for_the_sortino_ratio() -> None:
    # The mean is 1%, and the root mean square of 0, -1%, 0 and -1% is 1% / sqrt(2).
    assert sortino_ratio(np.array([0.02, -0.01, 0.04, -0.01])) == pytest.approx(
        math.sqrt(2) * math.sqrt(252)
    )


def test_turnover_and_cost_are_per_year_and_the_drawdown_is_not() -> None:
    returns = np.tile([0.01, -0.02], 63)
    cash, turnover, cost = (np.full(126, size) for size in (0.0001, 0.02, 0.00001))
    found = perform(returns, cash, turnover, cost)
    assert found.sessions == 126
    assert found.total_return == pytest.approx((1.01 * 0.98) ** 63 - 1)
    assert found.annual_return == pytest.approx((1.01 * 0.98) ** 126 - 1)
    assert found.annual_turnover == pytest.approx(0.02 * 252)
    assert found.annual_cost == pytest.approx(0.00001 * 252)
    # The first gain sets the highest value.
    assert found.worst_drawdown == pytest.approx((1.01 * 0.98) ** 63 / 1.01 - 1)
    assert found.sharpe_ratio == sharpe_ratio(returns - cash)
    assert found.sortino_ratio == sortino_ratio(returns - cash)


def test_each_draw_is_the_ratio_of_the_days_that_were_drawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same days, collected one by one. The last block goes on at the beginning."""

    monkeypatch.setattr(stage_6, "BOOTSTRAP_REPLICATIONS", 40)
    excess = _excess(100)
    sharpe, sortino = resampled_ratios(excess)
    # 100 days need five blocks of 21 days.
    starts = np.random.default_rng(stage_6.BOOTSTRAP_SEED).integers(100, size=(40, 5))
    for draw, row in enumerate(starts.tolist()):
        days = [(start + day) % 100 for start in row for day in range(21)]
        assert sharpe[draw] == pytest.approx(sharpe_ratio(excess[days]))
        assert sortino[draw] == pytest.approx(sortino_ratio(excess[days]))


def test_the_intervals_come_from_the_bootstrap_of_stage_6() -> None:
    excess = _excess()
    found = judge_ratios(excess, STRATEGIES)
    sharpe, sortino = resampled_ratios(excess)
    assert len(sharpe) == 10_000
    assert found.sharpe_ratio == pytest.approx(np.quantile(sharpe, [0.025, 0.975]))
    assert found.sortino_ratio == pytest.approx(np.quantile(sortino, [0.025, 0.975]))
    assert found.sharpe_ratio[0] < sharpe_ratio(excess) < found.sharpe_ratio[1]
    # Against a strategy whose ratio is the same in every draw, Stage 6 gives the same width.
    other = compare_sharpe_ratios(excess, -excess)
    assert other.high - other.low == pytest.approx(
        2 * (found.sharpe_ratio[1] - found.sharpe_ratio[0])
    )


def test_the_example_of_the_paper() -> None:
    """Bailey and Lopez de Prado (2014), page 9 and 10: a ratio of 2.5 from daily returns over five
    years of 250 days, after 100 tries whose yearly ratios had a variance of 1/2."""

    def confidence(tries: int, skewness: float, kurtosis: float) -> float:
        # ``best_by_luck`` takes a year of 252 days and the variance that chance gives.
        by_luck = best_by_luck(tries, sessions=1) / math.sqrt(252) * math.sqrt(0.5)
        return confidence_above(
            by_luck,
            found=2.5,
            sessions=1250,
            skewness=skewness,
            kurtosis=kurtosis,
            sessions_per_year=250,
        )

    assert confidence(100, -3, 10) == pytest.approx(0.9004, abs=5e-5)
    assert confidence(46, -3, 10) == pytest.approx(0.9505, abs=5e-5)
    assert confidence(88, 0, 3) == pytest.approx(0.9505, abs=5e-5)


def test_the_numbers_that_the_protocol_says_beforehand() -> None:
    """For normal returns over the 3,486 sessions of the run."""

    def confidence(found: float) -> float:
        return confidence_above(
            best_by_luck(STRATEGIES, 3_486),
            found=found,
            sessions=3_486,
            skewness=0,
            kurtosis=3,
            sessions_per_year=252,
        )

    assert best_by_luck(STRATEGIES, 3_486) == pytest.approx(0.39, abs=0.005)
    assert confidence(0.65) == pytest.approx(0.83, abs=0.005)
    assert confidence(0.83) < 0.95 < confidence(0.84)


def test_the_shape_of_the_returns_counts() -> None:
    """Mirrored around their mean, returns keep their ratio, but large losses become gains."""

    losses = -np.random.default_rng(1).exponential(0.01, 500)
    losses += 0.0008 - losses.mean()
    gains = 2 * losses.mean() - losses
    assert sharpe_ratio(gains) == pytest.approx(sharpe_ratio(losses))
    assert deflated_sharpe_ratio(losses, 2) < deflated_sharpe_ratio(gains, 2)
    # Worked out step by step.
    ratio = losses.mean() / losses.std(ddof=1)
    deviations = (losses - losses.mean()) / losses.std()
    skewness, kurtosis = (deviations**3).mean(), (deviations**4).mean()
    luck = best_by_luck(2, 500) / math.sqrt(252)
    error = math.sqrt((1 - skewness * ratio + (kurtosis - 1) / 4 * ratio**2) / 499)
    expected = 0.5 * (1 + math.erf((ratio - luck) / error / math.sqrt(2)))
    assert deflated_sharpe_ratio(losses, 2) == pytest.approx(expected)
