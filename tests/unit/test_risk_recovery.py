"""When trading may go on after a halt: each condition alone, at its exact limit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import pytest

from portfolio_optimization.contracts import RegimeStatus
from risk_engine.kill_switch import Trip
from risk_engine.recovery import RecoveryFinding, RecoveryRefused, TripNow, judge_recovery
from risk_engine.trading_state import State
from tests.unit.test_risk_limits import BOND, CURRENT, EQUAL, EQUITY, SETTINGS, _measure, _spread

FELL = Trip(datetime(2020, 3, 9, 20, tzinfo=UTC), 0.17)
SOLD = dict.fromkeys(EQUAL, 0.0)


def _judge(
    weights: Mapping[str, float] = EQUAL,
    *,
    var: float = 0.02,
    trips: Sequence[TripNow] = (),
    regimes: RegimeStatus = CURRENT,
    state: State | None = "halted",
    books_match: bool = True,
) -> tuple[RecoveryFinding, ...]:
    """A halt by hand of a portfolio that is fine, unless told otherwise."""

    return judge_recovery(
        weights,
        measures=[_measure(var)],
        trips=trips,
        regimes=regimes,
        state=state,
        books_match=books_match,
        settings=SETTINGS,
        refit_interval_sessions=63,
    )


def _unmet(findings: Sequence[RecoveryFinding]) -> list[str]:
    return [item.reason for item in findings if not item.met]


def test_a_halt_by_hand_has_no_trigger_but_every_other_condition() -> None:
    assert [item.reason for item in _judge()] == [
        "one-day VaR at 99% is 2.00%, limit 2.50%",
        "SPY holds 5.00%, limit 25.00%",
        "equity holds 60.00%, limit 75.00%",
        "bond holds 25.00%, limit 100.00%",
        "commodity holds 15.00%, limit 30.00%",
        "sessions since the latest regime probability: 0, limit 5",
        "missed refits of the regime model: 0, limit 1; it is 17 sessions old",
        "our books match the broker's",
        "no emergency liquidation is running",
    ]
    assert not _unmet(_judge())


@pytest.mark.parametrize(
    ("drawdown", "var", "resolved"),
    [
        (0.15, 0.02, True),
        (0.1501, 0.02, False),
        (0.1501, 0.0125, True),
        (0.1501, 0.0126, False),
        # A trip that this account cannot show is resolved by little risk only.
        (None, 0.0125, True),
        (None, 0.0126, False),
    ],
)
def test_a_trip_is_resolved_by_a_recovered_value_or_by_little_risk(
    drawdown: float | None, var: float, resolved: bool
) -> None:
    assert (not _unmet(_judge(var=var, trips=[TripNow(FELL, drawdown)]))) is resolved


def test_after_a_full_sale_the_lasting_drawdown_does_not_matter() -> None:
    assert not _unmet(_judge(SOLD, var=0.0, trips=[TripNow(FELL, 0.17)]))


def test_one_unresolved_trip_of_two_is_enough_to_refuse() -> None:
    later = Trip(datetime(2020, 6, 1, 20, tzinfo=UTC), 0.16)
    findings = _judge(trips=[TripNow(FELL, 0.14), TripNow(later, 0.155)])
    assert findings[0].met
    assert _unmet(findings) == [
        "the trip of 2020-06-01 is not resolved: its drawdown is 15.50% now, limit 15.00%, and the "
        "one-day VaR of the holdings is 2.00%, limit 1.25%; one of the two must be within its limit"
    ]


OTHERS = tuple(symbol for symbol in EQUAL if symbol != "TLT")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"var": 0.0251}, "one-day VaR at 99% is 2.51%, limit 2.50%"),
        ({"weights": _spread(0.2501, ("TLT",), OTHERS)}, "TLT holds 25.01%, limit 25.00%"),
        ({"weights": _spread(0.7501, EQUITY, BOND)}, "equity holds 75.01%, limit 75.00%"),
        ({"regimes": RegimeStatus("no_history: none")}, "no_history: none"),
        (
            {"regimes": RegimeStatus(None, 0, 127)},
            "missed refits of the regime model: 2, limit 1; it is 127 sessions old",
        ),
        ({"books_match": False}, "our books do not match the broker's"),
        ({"state": "liquidating"}, "an emergency liquidation is still running"),
    ],
)
def test_each_condition_alone_refuses(changes: dict[str, object], reason: str) -> None:
    """Even with a trip that is resolved in both ways."""

    given = {"var": 0.012, "trips": [TripNow(FELL, 0.01)]} | changes
    assert _unmet(_judge(**given)) == [reason]  # type: ignore[arg-type]


def test_a_warning_does_not_refuse() -> None:
    assert not _unmet(_judge(regimes=RegimeStatus("stale: 5 sessions", 5, 64)))


def test_a_refusal_names_all_that_is_missing_and_nothing_else() -> None:
    refused = RecoveryRefused(_judge(var=0.03, books_match=False))
    assert str(refused) == (
        "trading cannot go on yet: one-day VaR at 99% is 3.00%, limit 2.50%; "
        "our books do not match the broker's"
    )
    assert len(refused.findings) == 9
