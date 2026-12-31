"""The trading state: what leads from one state to another, and that nothing else does."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, get_args

import pytest

from risk_engine.trading_state import (
    CONFIRMATIONS,
    Authorization,
    Cause,
    Confirmed,
    State,
    StateEvent,
    next_event,
    require_confirmation,
)

CLOSE = datetime(2026, 3, 2, 21, tzinfo=UTC)
TRIP = "c" * 64

# Written out by hand on purpose. A pair that is not here must be refused.
ALLOWED: dict[tuple[State | None, Cause], State] = {
    (None, "opened"): "active",
    ("active", "kill_switch"): "halted",
    ("active", "manual_halt"): "halted",
    ("active", "reconciliation"): "halted",
    ("halted", "kill_switch"): "halted",
    ("halted", "reconciliation"): "halted",
    ("halted", "liquidation_started"): "liquidating",
    ("halted", "recovery"): "active",
    ("liquidating", "kill_switch"): "liquidating",
    ("liquidating", "manual_halt"): "halted",
    ("liquidating", "reconciliation"): "halted",
    ("liquidating", "liquidation_completed"): "halted",
    ("liquidating", "liquidation_failed"): "halted",
}
OPENED = StateEvent(0, "active", "opened", CLOSE, "first deposit")
HALTED = StateEvent(1, "halted", "manual_halt", CLOSE, "a check", "Dana")
LAST: dict[State | None, StateEvent | None] = {
    None: None,
    "active": OPENED,
    "halted": HALTED,
    "liquidating": StateEvent(2, "liquidating", "liquidation_started", CLOSE, "exit", "Dana"),
}


@pytest.mark.parametrize("cause", get_args(Cause))
@pytest.mark.parametrize("before", [None, *get_args(State)])
def test_every_cause_in_every_state(before: State | None, cause: Cause) -> None:
    last, after = LAST[before], ALLOWED.get((before, cause))
    if after is None:
        with pytest.raises(ValueError, match=f"{cause} is not possible while trading is"):
            next_event(last, cause, CLOSE, "test", person="Dana", trip_key=TRIP)
        return
    event = next_event(last, cause, CLOSE, "test", person="Dana", trip_key=TRIP)
    assert event.state == after
    assert event.position == (0 if last is None else last.position + 1)


@pytest.mark.parametrize("cause", get_args(Cause))
@pytest.mark.parametrize("position", [0, 5])
def test_only_opening_and_recovery_lead_to_active(cause: Cause, position: int) -> None:
    """Also for an entry that is built directly, such as one read from an edited table."""

    allowed = {("opened", 0), ("recovery", 5)}
    if (cause, position) in allowed:
        StateEvent(position, "active", cause, CLOSE, "test", "Dana", TRIP)
        return
    with pytest.raises(ValueError, match=r"cannot lead to active|trading becomes active by"):
        StateEvent(position, "active", cause, CLOSE, "test", "Dana", TRIP)


def test_a_recovery_cannot_be_dated_before_the_halt() -> None:
    """Its checks would look at a time before the trouble. A late halt is still a halt."""

    earlier = CLOSE - timedelta(days=1)
    with pytest.raises(ValueError, match="must not be dated before"):
        next_event(HALTED, "recovery", earlier, "all fine", person="Dana")
    assert next_event(HALTED, "recovery", CLOSE, "all fine", person="Dana").state == "active"
    assert next_event(OPENED, "kill_switch", earlier, "VaR", trip_key=TRIP).state == "halted"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"person": None}, "needs the name of a person"),
        ({"person": " "}, "must not be empty"),
        ({"trip_key": ""}, "must not be empty"),
        ({"cause": "kill_switch"}, "needs its trip"),
        ({"cause": "kill_switch", "trip_key": ""}, "must not be empty"),
        ({"cause": "unknown"}, "cannot lead to"),
        ({"state": "paused"}, "cannot lead to paused"),
        ({"reason": "  "}, "needs a reason"),
        ({"position": -1}, "position"),
        ({"session": datetime(2026, 3, 2, 21)}, "timezone-aware"),
    ],
)
def test_an_entry_that_makes_no_sense_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(HALTED, **changes)


def test_an_edited_entry_no_longer_matches_its_key() -> None:
    event = StateEvent(4, "halted", "kill_switch", CLOSE, "VaR 3%", "Dana", TRIP)
    edited = [
        replace(event, position=5),
        replace(event, state="liquidating"),
        replace(event, cause="reconciliation"),
        replace(event, session=CLOSE + timedelta(seconds=1)),
        replace(event, reason="VaR 2%"),
        replace(event, person="Robin"),
        replace(event, person=None),
        replace(event, trip_key="d" * 64),
        # The same text in total, but moved to the next field.
        replace(event, reason="VaR 3%Da", person="na"),
        replace(event, reason="VaR 3%4:Dana", person=None),
    ]
    assert len({event.event_key, *(other.event_key for other in edited)}) == 11


def test_the_key_does_not_depend_on_the_time_zone() -> None:
    tokyo = datetime.fromisoformat("2026-03-03T06:00:00+09:00")
    assert replace(HALTED, session=tokyo).event_key == HALTED.event_key


@pytest.mark.parametrize("action", get_args(Confirmed))
def test_only_the_exact_text_confirms_an_action(action: Confirmed) -> None:
    text = CONFIRMATIONS[action]
    require_confirmation(action, text)

    others = [other for name, other in CONFIRMATIONS.items() if name != action]
    for wrong in ("", "yes", text.lower(), f" {text}", f"{text}\n", text.replace(" ", "  ")):
        others.append(wrong)
    for typed in others:
        with pytest.raises(ValueError, match=f'type exactly "{text}"'):
            require_confirmation(action, typed)


@pytest.mark.parametrize(("person", "reason"), [("", "why"), (" ", "why"), ("Dana", "\n")])
def test_an_authorization_needs_a_person_and_a_reason(person: str, reason: str) -> None:
    with pytest.raises(ValueError, match="name of a person and a reason"):
        Authorization(person, reason)
