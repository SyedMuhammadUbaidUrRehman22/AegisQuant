"""Immutable storage of risk decisions and kill switch events for Stage 7."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, Engine, Row, and_, insert, select, true
from sqlalchemy.dialects.postgresql import insert as pg_insert

from risk_engine.artifacts import (
    DecisionRecord,
    ResetRecord,
    TripRecord,
    check_json,
    in_order,
    measure_json,
)
from risk_engine.contracts import LimitCheck, RiskDecision, RiskMeasure
from risk_engine.kill_switch import Trip
from risk_engine.tables import (
    kill_switch_resets,
    kill_switch_trips,
    risk_checks,
    risk_decisions,
    risk_measures,
)


def _load_decision(connection: Connection, portfolio_key: str) -> DecisionRecord:
    row = connection.execute(
        select(risk_decisions).where(risk_decisions.c.portfolio_key == portfolio_key)
    ).one_or_none()
    if row is None:
        raise KeyError(f"portfolio {portfolio_key} has not been judged")
    measures = connection.execute(
        select(risk_measures).where(risk_measures.c.portfolio_key == portfolio_key)
    ).all()
    checks = connection.execute(
        select(risk_checks)
        .where(risk_checks.c.portfolio_key == portfolio_key)
        .order_by(risk_checks.c.position)
    ).all()

    def measured(holdings: str) -> tuple[RiskMeasure, ...]:
        return in_order(
            [
                RiskMeasure(item.method, item.horizon_sessions, item.var, item.cvar)
                for item in measures
                if item.holdings == holdings
            ]
        )

    try:
        record = DecisionRecord(
            portfolio_key=portfolio_key,
            engine_version=row.engine_version,
            settings=row.settings,
            decision=RiskDecision(
                proposed=measured("proposed"),
                held=measured("held"),
                checks=tuple(
                    LimitCheck(
                        rule=item.rule,
                        result=item.result,
                        measured=item.measured,
                        limit=item.limit_value,
                        reason=item.reason,
                        subject=item.subject,
                    )
                    for item in checks
                ),
            ),
        )
        verified = (record.decision_key, record.decision.outcome) == (row.decision_key, row.outcome)
    except (TypeError, ValueError) as error:
        raise ValueError(f"stored decision on {portfolio_key} is invalid: {error}") from error
    if not verified:
        raise ValueError(f"stored decision on {portfolio_key} does not match its identity")
    return record


def _event(row: Row[Any]) -> TripRecord | ResetRecord:
    """A stored trip, or its reset if ``row`` has one."""

    try:
        trip = TripRecord(
            family_key=row.family_key,
            engine_version=row.engine_version,
            trip=Trip(row.session, row.drawdown),
            max_drawdown=row.max_drawdown,
            data_hash=row.data_hash,
        )
        verified = trip.trip_key == row.trip_key
        if row.reset_key is None:
            event: TripRecord | ResetRecord = trip
        else:
            event = ResetRecord(trip, row.reset_session, row.person, row.reset_reason)
            verified = verified and event.reset_key == row.reset_key
    except ValueError as error:
        raise ValueError(f"stored kill switch trip {row.trip_key} is invalid: {error}") from error
    if not verified:
        raise ValueError(f"stored kill switch trip {row.trip_key} does not match its identity")
    return event


def _events(
    connection: Connection, family_key: str | None, as_of: datetime | None
) -> list[TripRecord | ResetRecord]:
    """Each trip in order of its session, or its reset if there is one, as known at ``as_of``.

    None stands for all strategies or for all dates.
    """

    trips, resets = kill_switch_trips, kill_switch_resets
    reset_of_trip = resets.c.trip_key == trips.c.trip_key
    chosen = true() if family_key is None else trips.c.family_key == family_key
    if as_of is not None:
        reset_of_trip = and_(reset_of_trip, resets.c.session <= as_of)
        chosen = and_(chosen, trips.c.session <= as_of)
    rows = connection.execute(
        select(
            trips,
            resets.c.reset_key,
            resets.c.session.label("reset_session"),
            resets.c.person,
            resets.c.reason.label("reset_reason"),
        )
        .select_from(trips.outerjoin(resets, reset_of_trip))
        .where(chosen)
        .order_by(trips.c.session)
    ).all()
    return [_event(row) for row in rows]


def _latest(events: Sequence[TripRecord | ResetRecord]) -> TripRecord | ResetRecord | None:
    """The last trip that was not reset. If there is none, the last event."""

    candidates = _open(events) or events
    return candidates[-1] if candidates else None


def _open(events: Sequence[TripRecord | ResetRecord]) -> tuple[TripRecord, ...]:
    return tuple(event for event in events if isinstance(event, TripRecord))


class RiskRepository:
    """Rows are only added, never changed. Reading an edited row raises."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def save_decision(self, record: DecisionRecord) -> bool:
        """Insert a decision with its measures and checks in one transaction: all or nothing.

        Returns whether it was new. Saving the same decision again adds nothing. A decision is
        final, so another one on the same portfolio raises.
        """

        key, decision = record.portfolio_key, record.decision
        with self._engine.begin() as connection:
            created = connection.execute(
                pg_insert(risk_decisions)
                .values(
                    portfolio_key=key,
                    decision_key=record.decision_key,
                    engine_version=record.engine_version,
                    settings=record.settings_json,
                    outcome=decision.outcome,
                )
                .on_conflict_do_nothing(index_elements=(risk_decisions.c.portfolio_key,))
                .returning(risk_decisions.c.portfolio_key)
            ).first()
            if created is None:
                stored = _load_decision(connection, key)
                if stored.decision_key != record.decision_key:
                    raise ValueError(
                        f"portfolio {key} is already judged as {stored.decision.outcome}, and a "
                        "decision is final"
                    )
                return False
            connection.execute(
                insert(risk_measures),
                [
                    {"portfolio_key": key, "holdings": holdings, **measure_json(item)}
                    for holdings, measures in (
                        ("proposed", decision.proposed),
                        ("held", decision.held),
                    )
                    for item in measures
                ],
            )
            connection.execute(
                insert(risk_checks),
                [
                    {"portfolio_key": key, "position": position, **check_json(item)}
                    for position, item in enumerate(decision.checks)
                ],
            )
        return True

    def load_decision(self, portfolio_key: str) -> DecisionRecord:
        """The stored decision on a portfolio. Raises ``KeyError`` if it has not been judged."""

        with self._engine.connect() as connection:
            return _load_decision(connection, portfolio_key)

    def is_accepted(self, portfolio_key: str) -> bool | None:
        """Whether a portfolio was accepted, or None if it has not been judged."""

        try:
            return self.load_decision(portfolio_key).decision.accepted
        except KeyError:
            return None

    def save_trip(self, record: TripRecord) -> bool:
        """Insert a trip and return whether it was new. Saving the same trip again adds nothing.

        A switch that has tripped cannot trip again before it is reset, and after a reset only later
        closes count. A trip that contradicts the stored events raises.
        """

        trips, key = kill_switch_trips, record.trip_key
        with self._engine.begin() as connection:
            if connection.scalar(select(trips.c.trip_key).where(trips.c.trip_key == key)):
                return False
            last = _latest(_events(connection, record.family_key, None))
            if isinstance(last, TripRecord):
                raise ValueError(
                    f"the kill switch already tripped on {_day(last.session)} and is not reset"
                )
            if last is not None and record.session <= last.session:
                raise ValueError(
                    f"the kill switch was reset on {_day(last.session)}, so a trip on "
                    f"{_day(record.session)} no longer counts"
                )
            connection.execute(
                insert(trips).values(
                    trip_key=key,
                    family_key=record.family_key,
                    engine_version=record.engine_version,
                    session=record.session,
                    drawdown=float(record.trip.drawdown),
                    max_drawdown=float(record.max_drawdown),
                    data_hash=record.data_hash,
                )
            )
        return True

    def save_reset(self, record: ResetRecord) -> bool:
        """Insert the reset of a stored trip and return whether it was new.

        Saving the same reset again adds nothing. A trip can be reset only once, so another reset of
        it raises.
        """

        resets, trip_key = kill_switch_resets, record.trip.trip_key
        with self._engine.begin() as connection:
            created = connection.execute(
                pg_insert(resets)
                .values(
                    trip_key=trip_key,
                    reset_key=record.reset_key,
                    session=record.session,
                    person=record.person,
                    reason=record.reason,
                )
                .on_conflict_do_nothing(index_elements=(resets.c.trip_key,))
                .returning(resets.c.trip_key)
            ).first()
            if created is not None:
                return True
            stored = connection.execute(
                select(resets.c.reset_key, resets.c.person).where(resets.c.trip_key == trip_key)
            ).one()
        if stored.reset_key != record.reset_key:
            raise ValueError(
                f"the trip of {_day(record.trip.session)} was already reset by {stored.person}"
            )
        return False

    def latest_event(self, family_key: str, as_of: datetime) -> TripRecord | ResetRecord | None:
        """What last happened to a strategy's kill switch, as known at the close ``as_of``.

        A trip blocks every new portfolio. After a reset, drawdown is counted from its session. None
        means that the switch has never tripped. Later events are never returned. If a trip was not
        reset, it is returned even if a later one was.
        """

        _require_aware(as_of)
        with self._engine.connect() as connection:
            return _latest(_events(connection, family_key, as_of))

    def open_trips(self, as_of: datetime) -> tuple[TripRecord, ...]:
        """The trips of all strategies that were not reset by the close ``as_of``, oldest first.

        Each one blocks every strategy. Otherwise changing one setting would be a way around it,
        because that makes another strategy, whose own switch has not tripped.
        """

        _require_aware(as_of)
        with self._engine.connect() as connection:
            return _open(_events(connection, None, as_of))


def _require_aware(as_of: datetime) -> None:
    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
