"""Stored portfolio identities, and the refusal of anything but the best allowed weights."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from portfolio_optimization.artifacts import PortfolioRecord, problem_from_json, problem_json
from portfolio_optimization.contracts import (
    OptimizationError,
    PortfolioProblem,
    RegimeStatus,
    TargetPortfolio,
)

AS_OF = datetime(2026, 12, 4, 21, tzinfo=UTC)
BEST = np.array([0.625, 0.375])


def _problem(**changes: Any) -> PortfolioProblem:
    """The optimizer tests' two assets; 62.5% and 37.5% are best, as worked out by hand there."""

    values: dict[str, Any] = {
        "instrument_ids": (7, 3),
        "expected_returns": np.array([0.015, 0.010]),
        "covariance": np.array([[0.003, 0.0005], [0.0005, 0.002]]),
        "risk_aversion": 5.0,
        "max_weight": 1.0,
        "cost_per_side": 0.0005,
    }
    return PortfolioProblem(**(values | changes))


def _record(**changes: Any) -> PortfolioRecord:
    values: dict[str, Any] = {
        "optimizer_name": "mean_variance",
        "optimizer_version": 1,
        "problem": _problem(),
        "target": TargetPortfolio((7, 3), BEST, cash_weight=0.0, turnover=None),
        "regimes": RegimeStatus(None, 0, 17, "regime"),
        "settings": {"risk_aversion": 5.0, "regime_effect": "covariance"},
        "calibration_config": {"lookback_sessions": 1260, "drift_policy": "zero"},
        "input_hash": "a" * 64,
        "as_of": AS_OF,
    }
    return PortfolioRecord(**(values | changes))


def test_key_is_deterministic_and_pinned() -> None:
    key = _record().portfolio_key
    # A changed encoding would orphan every stored run, so it is written out here in full.
    encoded = (
        '{"as_of":"2026-12-04T21:00:00+00:00",'
        '"calibration_config":{"drift_policy":"zero","lookback_sessions":1260},'
        f'"input_hash":"{"a" * 64}",'
        '"instrument_ids":[7,3],'
        '"optimizer_name":"mean_variance","optimizer_version":1,'
        '"problem":{"cost_per_side":0.0005,"covariance":[[0.003,0.0005],[0.0005,0.002]],'
        '"expected_returns":[0.015,0.01],"max_weight":1.0,"previous_weights":null,'
        '"risk_aversion":5.0},'
        '"regimes":{"fallback_reason":null,"model_age_sessions":17,"risk_estimate":"regime",'
        '"signal_age_sessions":0},'
        '"settings":{"regime_effect":"covariance","risk_aversion":5.0}}'
    )
    assert key == hashlib.sha256(encoded.encode()).hexdigest()
    reordered = {"regime_effect": "covariance", "risk_aversion": 5.0}
    assert _record(settings=reordered).portfolio_key == key
    local = AS_OF.astimezone(timezone(timedelta(hours=-5)))
    assert _record(as_of=local).portfolio_key == key


def _nudged(name: str) -> PortfolioProblem:
    """The problem with the last bit of one of its arrays changed."""

    return _problem(**{name: np.nextafter(getattr(_problem(), name), 1.0)})


def _swapped() -> dict[str, Any]:
    return {
        "problem": _problem(instrument_ids=(3, 7)),
        "target": TargetPortfolio((3, 7), BEST, cash_weight=0.0, turnover=None),
    }


@pytest.mark.parametrize(
    ("changes", "same_family"),
    [
        ({"optimizer_name": "other"}, False),
        ({"optimizer_version": 2}, False),
        ({"settings": {"risk_aversion": 5.0, "regime_effect": "none"}}, False),
        ({"calibration_config": {"lookback_sessions": 1259, "drift_policy": "zero"}}, False),
        (_swapped(), False),
        ({"problem": _nudged("expected_returns")}, True),
        ({"problem": _nudged("covariance")}, True),
        ({"problem": _problem(risk_aversion=np.nextafter(5.0, 6.0))}, True),
        ({"problem": _problem(max_weight=0.9)}, True),
        ({"problem": _problem(cost_per_side=0.0)}, True),
        (
            {
                "problem": _problem(previous_weights=BEST),
                "target": TargetPortfolio((7, 3), BEST, cash_weight=0.0, turnover=0.0),
            },
            True,
        ),
        ({"regimes": RegimeStatus(None, 0, 18, "regime")}, True),
        ({"regimes": RegimeStatus(None, 0, 17, "normal")}, True),
        ({"regimes": RegimeStatus("stale: 3 sessions", 3, 17)}, True),
        ({"input_hash": "b" * 64}, True),
        ({"as_of": AS_OF + timedelta(microseconds=1)}, True),
    ],
)
def test_every_input_changes_the_key(changes: dict[str, Any], same_family: bool) -> None:
    base, changed = _record(), _record(**changes)
    assert changed.portfolio_key != base.portfolio_key
    assert (changed.family_key == base.family_key) is same_family


@pytest.mark.parametrize("previous", [None, np.array([1 / 3, 2 / 3]), np.array([0.1, 0.7])])
def test_problem_survives_json_bit_for_bit(previous: np.ndarray | None) -> None:
    problem = _problem(
        expected_returns=np.array([0.1 + 0.2, -0.0]) / 100, previous_weights=previous
    )
    text = json.dumps(problem_json(problem))
    rebuilt = problem_from_json(json.loads(text), (7, 3))
    assert json.dumps(problem_json(rebuilt)) == text
    assert rebuilt.expected_returns.tobytes() == problem.expected_returns.tobytes()
    assert rebuilt.instrument_ids == (7, 3)


def test_only_the_best_allowed_portfolio_can_become_a_record() -> None:
    """A solve stopped after one iteration gives 54% and 46%, which add up to one but are wrong."""

    unfinished = TargetPortfolio((7, 3), np.array([0.54, 0.46]), cash_weight=0.0, turnover=None)
    with pytest.raises(OptimizationError, match="could be better"):
        _record(target=unfinished)
    with pytest.raises(OptimizationError, match="above max_weight"):
        _record(problem=_problem(max_weight=0.6))
    # Rounding in the weights is accepted, and is not part of the identity.
    rounded = np.array([0.625 + 1e-9, 0.375 - 1e-9])
    target = TargetPortfolio((7, 3), rounded, cash_weight=0.0, turnover=None)
    assert _record(target=target).portfolio_key == _record().portfolio_key


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"optimizer_name": ""}, "name"),
        ({"optimizer_name": "x" * 65}, "name"),
        ({"optimizer_version": 0}, "version"),
        ({"input_hash": "A" * 64}, "input_hash"),
        ({"as_of": datetime(2026, 12, 4)}, "timezone-aware"),
        ({"problem": _problem(instrument_ids=(3, 7))}, "same instruments"),
        ({"target": TargetPortfolio((7, 3), BEST, cash_weight=0.0, turnover=0.1)}, "turnover"),
        ({"problem": _problem(previous_weights=BEST)}, "turnover"),
    ],
)
def test_invalid_records_are_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _record(**changes)


def test_nonfinite_settings_cannot_be_hashed() -> None:
    record = replace(_record(), settings={"risk_aversion": float("nan")})
    with pytest.raises(ValueError):
        _ = record.portfolio_key
