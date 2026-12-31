"""The cost of a fill, with numbers worked out by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest

from config.settings import load_settings
from execution_engine.slippage_models import SquareRootImpact

MODEL = SquareRootImpact(half_spread=0.0002, temporary_impact=1.0, permanent_impact=0.3)


def _cost(
    quantity: float = 100,
    *,
    model: SquareRootImpact = MODEL,
    interval_volume: float = 10_000,
    traded_before: float = 0,
    session_volume: float = 100_000,
    volatility: float = 0.01,
) -> float:
    return model.cost(
        quantity,
        interval_volume=interval_volume,
        traded_before=traded_before,
        session_volume=session_volume,
        volatility=volatility,
    )


def test_the_cost_is_the_sum_of_spread_temporary_and_permanent_impact() -> None:
    # 1% of the volume: 0.01 * sqrt(0.01) = 0.001. Permanent: 0.003 * (950 + 50) / 100000 = 0.00003.
    assert _cost(100, traded_before=950) == pytest.approx(0.0002 + 0.001 + 0.00003, rel=1e-12)


def test_without_volatility_only_the_spread_is_left() -> None:
    assert _cost(volatility=0) == 0.0002


def test_four_times_the_size_has_twice_the_temporary_impact() -> None:
    model = SquareRootImpact(half_spread=0, temporary_impact=1, permanent_impact=0)
    assert _cost(400, model=model) == pytest.approx(2 * _cost(100, model=model), rel=1e-12)


def test_permanent_impact_in_dollars_does_not_depend_on_how_an_order_is_cut() -> None:
    model = SquareRootImpact(half_spread=0, temporary_impact=0, permanent_impact=0.3)
    whole = 1000 * _cost(1000, model=model)
    first = 300 * _cost(300, model=model)
    second = 700 * _cost(700, model=model, traded_before=300)
    assert first + second == pytest.approx(whole, rel=1e-12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"quantity": 0}, "quantity"),
        ({"quantity": -1}, "quantity"),
        ({"quantity": math.nan}, "quantity"),
        ({"quantity": 10_001}, "at most the volume"),
        ({"interval_volume": 0}, "volume of the interval"),
        ({"session_volume": 0}, "session_volume"),
        ({"session_volume": -5}, "session_volume"),
        ({"traded_before": -1}, "traded_before"),
        ({"volatility": -0.01}, "volatility"),
        ({"volatility": math.nan}, "volatility"),
    ],
)
def test_nonsense_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _cost(**changes)


def test_a_cost_of_the_whole_price_is_refused() -> None:
    model = SquareRootImpact(half_spread=0, temporary_impact=2, permanent_impact=0)
    # The whole volume of the interval: 2 * 0.5 * sqrt(1) = 1, and just below it for 0.49.
    with pytest.raises(ValueError, match="would make a sale worth nothing"):
        _cost(10_000, model=model, volatility=0.5)
    assert _cost(10_000, model=model, volatility=0.49) == pytest.approx(0.98)


def test_a_negative_cost_setting_is_refused() -> None:
    with pytest.raises(ValueError, match="not negative"):
        SquareRootImpact(half_spread=-0.0001, temporary_impact=1, permanent_impact=0)


def test_the_model_uses_the_configured_costs() -> None:
    settings = load_settings().execution_engine
    assert SquareRootImpact.from_settings(settings) == SquareRootImpact(0.0002, 1.0, 0.314)
