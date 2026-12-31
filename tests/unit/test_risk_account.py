"""The account as the risk engine sees it: nothing held may go unseen."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from risk_engine.account import AccountHistory, Exposure

CLOSE = datetime(2026, 3, 2, 21, tzinfo=UTC)
NAN = float("nan")


def _history(**changes: Any) -> AccountHistory:
    values: dict[str, Any] = {
        "sessions": (CLOSE, CLOSE + timedelta(days=1)),
        "values": np.array([1000.0, 800.0]),
        "positions": {3: 200.0, 1: 400.0},
        "cash": 200.0,
    }
    return AccountHistory(**(values | changes))


def test_weights_are_shares_of_the_whole_account_in_the_given_order() -> None:
    weights = _history().weights((1, 2, 3))

    assert weights is not None
    assert weights.tolist() == [0.5, 0.0, 0.25]  # The other quarter is cash.


def test_a_position_that_the_strategy_does_not_know_is_refused() -> None:
    with pytest.raises(ValueError, match=r"does not: \[3\]"):
        _history().weights((1, 2))


def test_an_account_without_positions_has_no_weights() -> None:
    assert _history(positions={}, cash=800.0).weights((1, 2)) is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sessions": (CLOSE,)}, "one value for each session"),
        ({"sessions": (), "values": np.array([])}, "one value for each session"),
        ({"sessions": (CLOSE, CLOSE)}, "in order and unique"),
        ({"sessions": (datetime(2026, 3, 2), datetime(2026, 3, 3))}, "timezone-aware"),
        ({"values": np.array([1000.0, 0.0])}, "worth something"),
        ({"values": np.array([NAN, 800.0])}, "worth something"),
        ({"positions": {1: -400.0}, "cash": 1200.0}, "positions must be positive"),
        ({"positions": {1: NAN}}, "positions must be positive"),
        ({"cash": -1.0}, "cash must not be negative"),
        ({"cash": NAN}, "cash must not be negative"),
        # Weights of a total that is too large would hide part of the risk.
        ({"cash": 150.0}, "add up to the last value"),
    ],
)
def test_an_account_that_does_not_add_up_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _history(**changes)


def test_the_hash_covers_every_close_and_value() -> None:
    changed = [
        _history(values=np.array([np.nextafter(1000.0, 0), 800.0])),
        _history(sessions=(CLOSE - timedelta(days=1), CLOSE + timedelta(days=1))),
    ]
    assert _history().data_hash == _history().data_hash
    assert len({_history().data_hash, *(other.data_hash for other in changed)}) == 3


@pytest.mark.parametrize("wrong", [(NAN, 1, 1), (1, NAN, 1), (1, 1, float("inf")), (-1, 1, 1)])
def test_an_exposure_that_cannot_be_compared_is_refused(wrong: tuple[float, ...]) -> None:
    """``NaN > limit`` is false, so an unknown risk would look like a small one."""

    with pytest.raises(ValueError, match="must be finite"):
        Exposure(*wrong)
