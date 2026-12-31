"""How orders are cut: exact sums, the volume curve, and the trade-off of Almgren and Chriss."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from config.settings import ExecutionEngineSettings, load_settings
from execution_engine.contracts import Algorithm, Liquidity
from execution_engine.scheduling import (
    almgren_chriss_shares,
    choose_algorithm,
    measure_schedule,
    plan,
    split,
)

SETTINGS = load_settings().execution_engine
LIQUID = Liquidity(instrument_id=1, price=100.0, volatility=0.02, volume=1_300_000)
ALGORITHMS: tuple[Algorithm, ...] = ("vwap", "twap", "almgren_chriss")


def _with(**changes: object) -> ExecutionEngineSettings:
    return SETTINGS.model_copy(update=changes)


def _objective(schedule: list[float], settings: ExecutionEngineSettings) -> float:
    measured = measure_schedule(schedule, LIQUID, settings)
    return measured.expected_cost + settings.risk_aversion * measured.standard_deviation**2


@pytest.mark.parametrize(
    ("quantity", "shares", "expected"),
    [
        (10, (0.5, 0.3, 0.2), (5, 3, 2)),
        # Exact: 3.5, 2.1, 1.4. The one missing share goes to the largest remainder.
        (7, (0.5, 0.3, 0.2), (4, 2, 1)),
        # Exact: 0.5, 1.0, 1.5, 2.0. The tie goes to the earlier interval.
        (5, (0.1, 0.2, 0.3, 0.4), (1, 1, 1, 2)),
        (2, (1, 1, 1), (1, 1, 0)),
        (0, (0.5, 0.5), (0, 0)),
        # More shares than a float can count exactly.
        (10**17 + 1, (1, 1), (5 * 10**16 + 1, 5 * 10**16)),
    ],
)
def test_split_rounds_by_the_largest_remainder(
    quantity: int, shares: tuple[float, ...], expected: tuple[int, ...]
) -> None:
    assert split(quantity, shares) == expected


def test_split_is_exact_for_any_order() -> None:
    generator = np.random.default_rng(8)
    for _ in range(300):
        shares = generator.random(int(generator.integers(1, 30))).tolist()
        quantity = int(generator.integers(0, 5000))
        parts = split(quantity, shares)
        assert sum(parts) == quantity
        exact = [quantity * share / math.fsum(shares) for share in shares]
        assert all(abs(part - e) < 1 + 1e-9 for part, e in zip(parts, exact, strict=True))


@pytest.mark.parametrize("shares", [(), (0.0, 0.0), (0.5, -0.1), (0.5, math.nan)])
def test_split_refuses_shares_that_mean_nothing(shares: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="shares must be"):
        split(10, shares)


@pytest.mark.parametrize(
    ("preferred", "volume", "volatility", "chosen"),
    [
        ("vwap", 1000, 0.0, "vwap"),
        ("vwap", 0, 0.01, "twap"),
        ("almgren_chriss", 1000, 0.01, "almgren_chriss"),
        ("almgren_chriss", 0, 0.01, "twap"),
        ("almgren_chriss", 1000, 0.0, "twap"),
        ("twap", 1000, 0.01, "twap"),
    ],
)
def test_equal_parts_replace_an_algorithm_that_lacks_its_data(
    preferred: Algorithm, volume: float, volatility: float, chosen: Algorithm
) -> None:
    liquidity = Liquidity(1, price=100.0, volatility=volatility, volume=volume)
    assert choose_algorithm(preferred, liquidity) == chosen
    assert plan(1300, preferred, liquidity, SETTINGS) == plan(1300, chosen, liquidity, SETTINGS)


def test_vwap_takes_the_same_share_of_the_volume_in_every_interval() -> None:
    parts = plan(13_000, "vwap", LIQUID, SETTINGS)
    volumes = [share * LIQUID.volume for share in SETTINGS.volume_curve]
    assert [part / volume for part, volume in zip(parts, volumes, strict=True)] == pytest.approx(
        [0.01] * 13
    )


def test_twap_trades_equal_parts() -> None:
    assert plan(1300, "twap", LIQUID, SETTINGS) == (100,) * 13


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_very_small_orders_are_complete(algorithm: Algorithm) -> None:
    for quantity in range(1, 13):
        parts = plan(quantity, algorithm, LIQUID, SETTINGS)
        assert len(parts) == 13
        assert sum(parts) == quantity
        assert min(parts) >= 0


def test_an_order_without_shares_is_refused() -> None:
    with pytest.raises(ValueError, match="positive number of whole shares"):
        plan(0, "twap", LIQUID, SETTINGS)


def test_cost_and_risk_of_a_schedule_by_hand() -> None:
    settings = _with(half_spread=0.001, temporary_impact=1.0, permanent_impact=0.5)
    liquidity = Liquidity(1, price=100.0, volatility=0.02, volume=10_000)
    measured = measure_schedule([60, 40, 0, 0], liquidity, settings)
    # Average speed 25 of 2500 shares: impact 100 * 0.02 * sqrt(0.01) = $0.2, so $0.008 per share.
    # Temporary 0.008 * (60^2 + 40^2) = 41.6. Spread 100 * 100 * 0.001 = 10.
    # Permanent 100 * 100 * 0.5 * 0.02 * (100 / 2) / 10000 = 0.5.
    assert measured.expected_cost == pytest.approx(41.6 + 10 + 0.5)
    # An interval moves the price by 100 * 0.02 / sqrt(4) = $1, once while 40 shares are left.
    assert measured.standard_deviation == pytest.approx(40)


def test_the_linear_impact_costs_the_same_as_the_real_one_at_the_average_speed() -> None:
    settings = _with(half_spread=0.0, permanent_impact=0.0)
    # 1000 of 100000 shares in each interval: 100 * 0.02 * sqrt(0.01) = $0.2 for each of 13000.
    assert measure_schedule([1000] * 13, LIQUID, settings).expected_cost == pytest.approx(2600)


def test_two_intervals_have_the_best_split_of_a_parabola() -> None:
    settings = _with(volume_curve=(0.5, 0.5), risk_aversion=0.001)
    liquidity = Liquidity(1, price=100.0, volatility=0.02, volume=10_000)
    # Slope s = 100 * 0.02 * sqrt(0.01) / 50 = 0.004, risk r = 0.001 * (100 * 0.02)^2 / 2 = 0.002.
    # s * (x^2 + (1 - x)^2) + r * (1 - x)^2 is smallest at x = (s + r) / (2 * s + r) = 0.6.
    assert almgren_chriss_shares(100, liquidity, settings) == pytest.approx((0.6, 0.4))


def test_almgren_chriss_without_fear_of_risk_trades_equal_parts() -> None:
    settings = _with(risk_aversion=1e-15)
    assert almgren_chriss_shares(13_000, LIQUID, settings) == pytest.approx([1 / 13] * 13, rel=1e-6)
    assert plan(13_000, "almgren_chriss", LIQUID, settings) == (1000,) * 13


def test_more_risk_aversion_or_volatility_trades_earlier() -> None:
    def after_three(risk_aversion: float, volatility: float) -> float:
        shares = almgren_chriss_shares(
            13_000, replace(LIQUID, volatility=volatility), _with(risk_aversion=risk_aversion)
        )
        assert list(shares) == sorted(shares, reverse=True)
        return sum(shares[:3])

    assert 3 / 13 < after_three(1e-6, 0.02) < after_three(1e-5, 0.02) < after_three(1e-4, 0.02)
    assert after_three(1e-6, 0.01) < after_three(1e-6, 0.02) < after_three(1e-6, 0.04)


@pytest.mark.parametrize("risk_aversion", [1e-7, 1e-6, 1e-5, 1e-4])
def test_no_random_change_improves_the_almgren_chriss_schedule(risk_aversion: float) -> None:
    settings = _with(risk_aversion=risk_aversion)
    best = 13_000 * np.array(almgren_chriss_shares(13_000, LIQUID, settings))
    lowest = _objective(best.tolist(), settings)
    generator = np.random.default_rng(2001)
    for size in np.repeat([1e-3, 1e-2, 0.1, 0.5], 100):
        changed = best * (1 + size * generator.uniform(-1, 1, len(best)))
        changed *= best.sum() / changed.sum()
        assert _objective(changed.tolist(), settings) > lowest


def test_almgren_chriss_pays_more_than_equal_parts_for_less_risk() -> None:
    patient = measure_schedule(plan(13_000, "twap", LIQUID, SETTINGS), LIQUID, SETTINGS)
    fast = measure_schedule(plan(13_000, "almgren_chriss", LIQUID, SETTINGS), LIQUID, SETTINGS)
    assert fast.expected_cost > patient.expected_cost
    assert fast.standard_deviation < patient.standard_deviation


def test_extreme_input_does_not_overflow() -> None:
    # The sinh of the textbook formula overflows above 710.
    settings = _with(volume_curve=(1 / 390,) * 390, risk_aversion=1.0)
    liquidity = Liquidity(1, price=1e5, volatility=0.99, volume=1e12)
    assert plan(10**9, "almgren_chriss", liquidity, settings)[0] > 0.999 * 10**9
    free = _with(temporary_impact=0.0)
    assert plan(500, "almgren_chriss", LIQUID, free) == (500,) + (0,) * 12


def test_almgren_chriss_shares_need_volume_and_volatility() -> None:
    with pytest.raises(ValueError, match="known volume"):
        almgren_chriss_shares(100, replace(LIQUID, volume=0), SETTINGS)
    with pytest.raises(ValueError, match="known volatility"):
        almgren_chriss_shares(100, replace(LIQUID, volatility=0), SETTINGS)
