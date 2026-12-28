"""Stored identities of risk decisions and kill switch events, and records that are refused."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord, in_order
from risk_engine.contracts import LimitCheck, RiskDecision, RiskMeasure
from risk_engine.kill_switch import Trip

CLOSE = datetime(2026, 12, 4, 21, tzinfo=UTC)
NEW_YORK = timezone(timedelta(hours=-5))
PROPOSED = (
    RiskMeasure("scaled_historical", 1, 0.03, 0.04),
    RiskMeasure("parametric", 21, 0.1, 0.125),
)
HELD = (RiskMeasure("scaled_historical", 1, 0.02, 0.025),)
CHECKS = (
    LimitCheck("value_at_risk", "breached", 0.03, 0.025, "too risky"),
    LimitCheck("instrument_weight", "passed", 0.25, 0.25, "fine", "SPY"),
    LimitCheck("group_weight", "passed", 0.6, 0.75, "fine", "equity"),
    LimitCheck("group_weight", "passed", 0.2, 0.3, "fine", "commodity"),
    LimitCheck("kill_switch", "warning", 0.12, 0.15, "falling"),
    LimitCheck("regime_signal", "warning", 3, 5, "old"),
    LimitCheck("regime_model", "passed", None, 1, "unused"),
    LimitCheck("input_data", "passed", 0, 0, "same"),
)


def _decision(**changes: Any) -> DecisionRecord:
    values: dict[str, Any] = {
        "portfolio_key": "a" * 64,
        "engine_version": 1,
        "settings": {"risk_engine": {"max_var": 0.025, "groups": {"bond": ("TLT", "IEF")}}},
        "proposed": PROPOSED,
        "held": HELD,
        "checks": CHECKS,
    }
    values |= changes
    decision = RiskDecision(values.pop("proposed"), values.pop("held"), values.pop("checks"))
    return DecisionRecord(decision=decision, **values)


def _trip(**changes: Any) -> TripRecord:
    values: dict[str, Any] = {
        "family_key": "b" * 64,
        "engine_version": 1,
        "trip": Trip(CLOSE, 0.16),
        "max_drawdown": 0.15,
        "data_hash": "c" * 64,
    }
    return TripRecord(**(values | changes))


def _reset(**changes: Any) -> ResetRecord:
    values: dict[str, Any] = {
        "trip": _trip(),
        "session": CLOSE + timedelta(days=3),
        "person": "A. Person",
        "reason": "Losses reviewed",
    }
    return ResetRecord(**(values | changes))


def _with_check(position: int, **changes: Any) -> tuple[LimitCheck, ...]:
    """The checks with one of them changed."""

    changed = replace(CHECKS[position], **changes)
    return (*CHECKS[:position], changed, *CHECKS[position + 1 :])


def test_keys_are_pinned() -> None:
    """A changed encoding would orphan every stored row, so each is written out here in full."""

    checks = ",".join(
        f'{{"limit_value":{limit},"measured":{measured},"reason":"{reason}","result":"{result}",'
        f'"rule":"{rule}","subject":{subject}}}'
        for rule, result, measured, limit, reason, subject in (
            ("value_at_risk", "breached", "0.03", "0.025", "too risky", "null"),
            ("instrument_weight", "passed", "0.25", "0.25", "fine", '"SPY"'),
            ("group_weight", "passed", "0.6", "0.75", "fine", '"equity"'),
            ("group_weight", "passed", "0.2", "0.3", "fine", '"commodity"'),
            ("kill_switch", "warning", "0.12", "0.15", "falling", "null"),
            ("regime_signal", "warning", "3.0", "5.0", "old", "null"),
            ("regime_model", "passed", "null", "1.0", "unused", "null"),
            ("input_data", "passed", "0.0", "0.0", "same", "null"),
        )
    )
    decision = (
        f'{{"checks":[{checks}],"engine_version":1,'
        '"held":[{"cvar":0.025,"horizon_sessions":1,"method":"scaled_historical","var":0.02}],'
        f'"portfolio_key":"{"a" * 64}",'
        '"proposed":[{"cvar":0.04,"horizon_sessions":1,"method":"scaled_historical","var":0.03},'
        '{"cvar":0.125,"horizon_sessions":21,"method":"parametric","var":0.1}],'
        '"settings":{"risk_engine":{"groups":{"bond":["TLT","IEF"]},"max_var":0.025}}}'
    )
    trip = (
        f'{{"data_hash":"{"c" * 64}","drawdown":0.16,"engine_version":1,'
        f'"family_key":"{"b" * 64}","max_drawdown":0.15,"session":"2026-12-04T21:00:00+00:00"}}'
    )
    trip_key = hashlib.sha256(trip.encode()).hexdigest()
    reset = (
        '{"person":"A. Person","reason":"Losses reviewed","session":"2026-12-07T21:00:00+00:00",'
        f'"trip_key":"{trip_key}"}}'
    )
    assert _decision().decision_key == hashlib.sha256(decision.encode()).hexdigest()
    assert _trip().trip_key == trip_key
    assert _reset().reset_key == hashlib.sha256(reset.encode()).hexdigest()


@pytest.mark.parametrize(
    "changes",
    [
        {"portfolio_key": "b" * 64},
        {"engine_version": 2},
        {"settings": {"risk_engine": {"max_var": 0.03, "groups": {"bond": ("TLT", "IEF")}}}},
        {"proposed": PROPOSED[:1]},
        {"proposed": (PROPOSED[0], replace(PROPOSED[1], method="monte_carlo"))},
        {"proposed": (PROPOSED[0], replace(PROPOSED[1], horizon_sessions=1))},
        {"proposed": (PROPOSED[0], replace(PROPOSED[1], var=0.1000000001))},
        {"proposed": (PROPOSED[0], replace(PROPOSED[1], cvar=0.1250000001))},
        {"held": ()},
        {"held": (replace(HELD[0], cvar=0.026),)},
        {"checks": _with_check(3, rule="instrument_weight")},
        {"checks": _with_check(3, subject="bond")},
        {"checks": _with_check(3, result="warning")},
        {"checks": _with_check(3, measured=0.2000000001)},
        {"checks": _with_check(3, limit=0.31)},
        {"checks": _with_check(3, reason="fine.")},
        {"checks": CHECKS[::-1]},
    ],
)
def test_every_part_of_a_decision_changes_its_key(changes: dict[str, Any]) -> None:
    assert _decision(**changes).decision_key != _decision().decision_key


@pytest.mark.parametrize(
    "changes",
    [
        {"family_key": "d" * 64},
        {"engine_version": 2},
        {"trip": Trip(CLOSE + timedelta(days=1), 0.16)},
        {"trip": Trip(CLOSE, 0.1600000001)},
        {"max_drawdown": 0.14},
        {"data_hash": "d" * 64},
    ],
)
def test_every_part_of_a_trip_changes_its_key_and_that_of_its_reset(
    changes: dict[str, Any],
) -> None:
    assert _trip(**changes).trip_key != _trip().trip_key
    assert _reset(trip=_trip(**changes)).reset_key != _reset().reset_key


@pytest.mark.parametrize(
    "changes",
    [{"session": CLOSE}, {"person": "B. Person"}, {"reason": "Losses reviewed."}],
)
def test_every_part_of_a_reset_changes_its_key(changes: dict[str, Any]) -> None:
    assert _reset(**changes).reset_key != _reset().reset_key


def test_how_a_record_was_built_does_not_change_its_key() -> None:
    """Stored rows come back as floats, in no order, with any time zone."""

    assert _decision(proposed=PROPOSED[::-1]).decision_key == _decision().decision_key
    assert _decision(checks=_with_check(5, measured=3.0)).decision_key == _decision().decision_key
    assert _trip(trip=Trip(CLOSE.astimezone(NEW_YORK), 0.16)).trip_key == _trip().trip_key
    local = (CLOSE + timedelta(days=3)).astimezone(NEW_YORK)
    assert _reset(session=local).reset_key == _reset().reset_key


def test_measures_are_ordered_by_method_and_horizon() -> None:
    ordered = [
        RiskMeasure("scaled_historical", 1, 0.03, 0.04),
        RiskMeasure("historical", 1, 0.03, 0.04),
        RiskMeasure("parametric", 1, 0.03, 0.04),
        RiskMeasure("parametric", 21, 0.03, 0.04),
        RiskMeasure("monte_carlo", 1, 0.03, 0.04),
        RiskMeasure("monte_carlo", 21, 0.03, 0.04),
    ]
    assert in_order(ordered[::-1]) == tuple(ordered)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"portfolio_key": "A" * 64}, "portfolio_key"),
        ({"engine_version": 0}, "engine_version"),
        ({"proposed": (*PROPOSED, RiskMeasure("parametric", 21, 0.2, 0.3))}, "only once"),
        ({"held": (*HELD, *PROPOSED[1:], *PROPOSED[1:])}, "only once"),
    ],
)
def test_invalid_decisions_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _decision(**changes)


def test_settings_that_are_not_numbers_cannot_be_hashed() -> None:
    with pytest.raises(ValueError):
        _ = _decision(settings={"max_var": float("nan")}).decision_key


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"family_key": "b" * 63}, "family_key"),
        ({"data_hash": ""}, "data_hash"),
        ({"engine_version": 0}, "engine_version"),
        ({"trip": Trip(CLOSE, 0.15)}, "only above"),
        ({"max_drawdown": 0.0}, "only above"),
    ],
)
def test_invalid_trips_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _trip(**changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"session": datetime(2026, 12, 7)}, "timezone-aware"),
        ({"session": CLOSE - timedelta(days=1)}, "before it tripped"),
        ({"person": " "}, "name of a person"),
        ({"reason": ""}, "a reason"),
    ],
)
def test_invalid_resets_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _reset(**changes)
