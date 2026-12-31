"""Content-addressed identities of risk decisions and kill switch events (no database access).

Each key is the SHA-256 of a whole record. Results such as a VaR are included, because they cannot
be recomputed without the prices behind them. An edited row therefore no longer matches its key.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast, get_args

from data_pipeline.schema.hashing import sha256_bytes
from risk_engine.contracts import LimitCheck, Method, RiskDecision, RiskMeasure, is_above
from risk_engine.kill_switch import Trip

_HASH = re.compile(r"[0-9a-f]{64}")
_METHODS: tuple[str, ...] = get_args(Method)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    """Canonical JSON without NaN or Infinity. Float text round-trips float64 bit for bit."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _require_hash(name: str, value: str) -> None:
    if _HASH.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _require_version(engine_version: int) -> None:
    if engine_version < 1:
        raise ValueError("engine_version must be positive")


def _utc(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat()


def in_order(measures: Sequence[RiskMeasure]) -> tuple[RiskMeasure, ...]:
    """By method, in the order of the contract, then by horizon. Stored rows have no order."""

    return tuple(
        sorted(measures, key=lambda item: (_METHODS.index(item.method), item.horizon_sessions))
    )


def measure_json(measure: RiskMeasure) -> dict[str, Any]:
    """A measure exactly as it is hashed and stored."""

    return {
        "method": measure.method,
        "horizon_sessions": int(measure.horizon_sessions),
        "var": float(measure.var),
        "cvar": float(measure.cvar),
    }


def check_json(check: LimitCheck) -> dict[str, Any]:
    """A check exactly as it is hashed and stored."""

    return {
        "rule": check.rule,
        "subject": check.subject,
        "result": check.result,
        "measured": None if check.measured is None else float(check.measured),
        "limit_value": float(check.limit),
        "reason": check.reason,
    }


@dataclass(frozen=True, eq=False)
class DecisionRecord:
    """The judgement on one stored portfolio, traceable to its code and settings.

    ``settings`` holds everything configured that the decision depends on. Raise ``engine_version``
    when a change to the code changes a decision or a trip. Compare records by ``decision_key``;
    ``==`` is object identity.
    """

    portfolio_key: str
    engine_version: int
    settings: Mapping[str, Any]
    decision: RiskDecision

    def __post_init__(self) -> None:
        _require_hash("portfolio_key", self.portfolio_key)
        _require_version(self.engine_version)
        for measures in (self.decision.proposed, self.decision.held):
            if len({(item.method, item.horizon_sessions) for item in measures}) != len(measures):
                raise ValueError("a method can measure each horizon only once")

    @property
    def settings_json(self) -> dict[str, Any]:
        """The settings as plain JSON types, exactly as hashed."""

        return cast(dict[str, Any], json.loads(_canonical(dict(self.settings))))

    @property
    def decision_key(self) -> str:
        """Hash of the whole decision, without the outcome, because that follows from the checks."""

        decision = self.decision
        return sha256_bytes(
            _canonical(
                {
                    "portfolio_key": self.portfolio_key,
                    "engine_version": int(self.engine_version),
                    "settings": self.settings_json,
                    "proposed": [measure_json(item) for item in in_order(decision.proposed)],
                    "held": [measure_json(item) for item in in_order(decision.held)],
                    "checks": [check_json(item) for item in decision.checks],
                }
            )
        )


@dataclass(frozen=True)
class TripRecord:
    """A trip of the kill switch, traceable to its code, limit and data.

    ``family_key`` is ``ACCOUNT_KEY`` for the real account, or Stage 6's key of a strategy for a
    trip from before there was one. ``data_hash`` is the hash of the account's closes and values,
    or of the strategy's returns, that the drawdown was computed from.
    """

    family_key: str
    engine_version: int
    trip: Trip
    max_drawdown: float
    data_hash: str

    def __post_init__(self) -> None:
        _require_hash("family_key", self.family_key)
        _require_hash("data_hash", self.data_hash)
        _require_version(self.engine_version)
        if not (self.max_drawdown > 0 and is_above(self.trip.drawdown, self.max_drawdown)):
            raise ValueError("a kill switch trips only above a positive max_drawdown")

    @property
    def session(self) -> datetime:
        return self.trip.session

    @property
    def trip_key(self) -> str:
        return sha256_bytes(
            _canonical(
                {
                    "family_key": self.family_key,
                    "engine_version": int(self.engine_version),
                    "session": _utc(self.session),
                    "drawdown": float(self.trip.drawdown),
                    "max_drawdown": float(self.max_drawdown),
                    "data_hash": self.data_hash,
                }
            )
        )


@dataclass(frozen=True)
class ResetRecord:
    """The reset of ``trip`` by a person. From the close ``session`` on, drawdown is counted anew.

    It is stored as part of a recovery, which resets all open trips and checks its conditions first.
    The name is recorded as it was given. Nothing proves it until there are logins (Stage 10).
    """

    trip: TripRecord
    session: datetime
    person: str
    reason: str

    def __post_init__(self) -> None:
        if self.session.utcoffset() is None:
            raise ValueError("session must be timezone-aware")
        if self.session < self.trip.session:
            raise ValueError("a kill switch cannot be reset before it tripped")
        if not self.person.strip() or not self.reason.strip():
            raise ValueError("a reset needs the name of a person and a reason")

    @property
    def reset_key(self) -> str:
        return sha256_bytes(
            _canonical(
                {
                    "trip_key": self.trip.trip_key,
                    "session": _utc(self.session),
                    "person": self.person,
                    "reason": self.reason,
                }
            )
        )
