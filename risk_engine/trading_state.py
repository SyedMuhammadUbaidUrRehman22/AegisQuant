"""Whether orders may be sent, as a pure rule: the states and what leads from one to another.

- ``active``: accepted portfolios may trade.
- ``halted``: nothing trades by itself. A named person may authorize sales that reduce risk.
- ``liquidating``: an emergency liquidation sells. Nothing else trades.

A tripped kill switch, a person or books that do not match the broker's can halt trading. Only a
person can start a liquidation, and it always ends in ``halted``, whether it worked or not. The only
way back to ``active`` is a recovery, which has its own rules in ``recovery.py``.

The states are stored as a log that is only added to. The last entry is the state. If there is no
entry, or if it cannot be read or verified, nothing may trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from data_pipeline.schema.hashing import sha256_bytes

State = Literal["active", "halted", "liquidating"]
Cause = Literal[
    "opened",
    "kill_switch",
    "manual_halt",
    "reconciliation",
    "liquidation_started",
    "liquidation_completed",
    "liquidation_failed",
    "recovery",
]
Confirmed = Literal["risk_reduction", "liquidation", "recovery"]

# What each cause leads to, by the state before. A pair that is missing is not allowed.
TRANSITIONS: dict[Cause, dict[State | None, State]] = {
    "opened": {None: "active"},
    "kill_switch": {"active": "halted", "halted": "halted", "liquidating": "liquidating"},
    "manual_halt": {"active": "halted", "liquidating": "halted"},
    "reconciliation": {"active": "halted", "halted": "halted", "liquidating": "halted"},
    "liquidation_started": {"halted": "liquidating"},
    "liquidation_completed": {"liquidating": "halted"},
    "liquidation_failed": {"liquidating": "halted"},
    "recovery": {"halted": "active"},
}
# Causes that need the name of a person. The others are found by the system.
BY_A_PERSON: frozenset[Cause] = frozenset({"manual_halt", "liquidation_started", "recovery"})
# What a person has to type for each action, so that none happens by accident.
CONFIRMATIONS: dict[Confirmed, str] = {
    "risk_reduction": "REDUCE RISK",
    "liquidation": "LIQUIDATE EVERYTHING",
    "recovery": "RESUME TRADING",
}


class TradingStateUnreadable(Exception):
    """The stored state is missing or does not match its identity, so nothing may trade."""


@dataclass(frozen=True)
class Authorization:
    """Who decided something and why.

    The name is recorded as it was given. Nothing proves it until there are logins (Stage 10).
    """

    person: str
    reason: str

    def __post_init__(self) -> None:
        if not self.person.strip() or not self.reason.strip():
            raise ValueError("an authorization needs the name of a person and a reason")


@dataclass(frozen=True)
class StateEvent:
    """One entry of the log: from the close ``session`` on, trading is in ``state``.

    ``position`` counts the entries from 0. ``person`` is None if the system found the cause.
    ``trip_key`` names the trip of the kill switch behind it, if there is one.
    """

    position: int
    state: State
    cause: Cause
    session: datetime
    reason: str
    person: str | None = None
    trip_key: str | None = None

    def __post_init__(self) -> None:
        if self.position < 0:
            raise ValueError("position must not be negative")
        if self.session.utcoffset() is None:
            raise ValueError("session must be timezone-aware")
        if not self.reason.strip():
            raise ValueError("a change of the trading state needs a reason")
        if self.cause in BY_A_PERSON and self.person is None:
            raise ValueError(f"{self.cause} needs the name of a person")
        if self.cause == "kill_switch" and self.trip_key is None:
            raise ValueError("a halt by the kill switch needs its trip")
        # An empty text would have the same identity as None.
        if any(text is not None and not text.strip() for text in (self.person, self.trip_key)):
            raise ValueError("person and trip_key must not be empty; leave them out instead")
        if self.state not in TRANSITIONS.get(self.cause, {}).values():
            raise ValueError(f"{self.cause} cannot lead to {self.state}")
        if self.state == "active" and (self.cause == "opened") != (self.position == 0):
            raise ValueError("trading becomes active by opening the account, later by a recovery")

    @property
    def event_key(self) -> str:
        """SHA-256 of the whole entry, so an edited row no longer matches it."""

        fields = (
            str(self.position),
            self.state,
            self.cause,
            self.session.astimezone(UTC).isoformat(),
            self.reason,
            self.person or "",
            self.trip_key or "",
        )
        # Every part is preceded by its length, so moving text between parts changes the key.
        return sha256_bytes("".join(f"{len(part)}:{part}" for part in fields).encode())


def next_event(
    last: StateEvent | None,
    cause: Cause,
    session: datetime,
    reason: str,
    *,
    person: str | None = None,
    trip_key: str | None = None,
) -> StateEvent:
    """The entry after ``last``. Raises ``ValueError`` if ``cause`` is not allowed in its state.

    A recovery must not be dated before ``last``, because its checks would not see what happened
    since. A halt may be, because a trip that is found late must still stop trading.
    """

    before = None if last is None else last.state
    state = TRANSITIONS[cause].get(before)
    if state is None:
        raise ValueError(f"{cause} is not possible while trading is {before or 'not opened'}")
    position = 0 if last is None else last.position + 1
    event = StateEvent(position, state, cause, session, reason, person, trip_key)
    if cause == "recovery" and last is not None and session < last.session:
        raise ValueError("a recovery must not be dated before the last change of the trading state")
    return event


def require_confirmation(action: Confirmed, typed: str) -> None:
    """Raise ``ValueError`` unless a person typed exactly what ``action`` asks for."""

    if typed != CONFIRMATIONS[action]:
        raise ValueError(f'to confirm, type exactly "{CONFIRMATIONS[action]}"')
