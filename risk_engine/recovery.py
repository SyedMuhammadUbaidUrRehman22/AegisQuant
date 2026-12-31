"""Whether trading may go on after a halt, as a pure rule.

Every condition must be met: each trip of the kill switch is resolved, what is held now is within
all limits, our books match the broker's, and no emergency liquidation is running. A trip is
resolved once the drawdown is back within its limit or the holdings carry little risk. The second
way is needed because a drawdown never recovers after a full sale.

The kill switch itself is not among the limits, because ending its block is what is being decided.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC

from config.settings import RiskEngineSettings
from portfolio_optimization.contracts import RegimeStatus
from risk_engine.contracts import RiskMeasure, deciding_measure, is_above
from risk_engine.kill_switch import Trip
from risk_engine.limits import check_holdings
from risk_engine.trading_state import State


@dataclass(frozen=True)
class RecoveryFinding:
    """One condition of a recovery and whether it is met."""

    met: bool
    reason: str


@dataclass(frozen=True)
class TripNow:
    """An open trip and the fall from its own peak until now.

    ``drawdown`` is None if the account cannot show it, as for a trip from before it was opened.
    """

    trip: Trip
    drawdown: float | None


class RecoveryRefused(Exception):
    """Trading stays halted. ``findings`` holds every condition, the message those not met."""

    def __init__(self, findings: Sequence[RecoveryFinding]) -> None:
        self.findings = tuple(findings)
        unmet = "; ".join(item.reason for item in self.findings if not item.met)
        super().__init__(f"trading cannot go on yet: {unmet}")


def judge_recovery(
    weights: Mapping[str, float],
    *,
    measures: Sequence[RiskMeasure],
    trips: Sequence[TripNow],
    regimes: RegimeStatus,
    state: State | None,
    books_match: bool,
    settings: RiskEngineSettings,
    refit_interval_sessions: int,
) -> tuple[RecoveryFinding, ...]:
    """Every condition of a recovery. Trading may go on only if all are met.

    ``weights`` are the shares of the whole account by symbol, all zero if nothing is held, and
    ``measures`` is their risk. ``trips`` are all open ones; a halt by hand has none. ``state`` is
    None if the account was never opened.
    """

    checks = check_holdings(
        weights,
        measures=measures,
        regimes=regimes,
        settings=settings,
        refit_interval_sessions=refit_interval_sessions,
    )
    var = deciding_measure(measures).var
    books = "our books match the broker's"
    running = "no emergency liquidation is running"
    return (
        *(_trip_finding(item, var, settings) for item in trips),
        *(RecoveryFinding(check.result != "breached", check.reason) for check in checks),
        RecoveryFinding(
            books_match, books if books_match else "our books do not match the broker's"
        ),
        RecoveryFinding(
            state != "liquidating",
            running if state != "liquidating" else "an emergency liquidation is still running",
        ),
    )


def _trip_finding(item: TripNow, var: float, settings: RiskEngineSettings) -> RecoveryFinding:
    recovered = item.drawdown is not None and not is_above(item.drawdown, settings.max_drawdown)
    met = recovered or not is_above(var, settings.recovery_max_var)
    now = "unknown" if item.drawdown is None else f"{item.drawdown:.2%}"
    day = item.trip.session.astimezone(UTC).date().isoformat()
    return RecoveryFinding(
        met,
        f"the trip of {day} is {'resolved' if met else 'not resolved'}: its drawdown is {now} now, "
        f"limit {settings.max_drawdown:.2%}, and the one-day VaR of the holdings is {var:.2%}, "
        f"limit {settings.recovery_max_var:.2%}; one of the two must be within its limit",
    )
