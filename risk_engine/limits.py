"""Judge a proposed portfolio, or what is held, by the rules of ``risk_engine.contracts``.

Pure functions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC

from config.settings import RiskEngineSettings
from portfolio_optimization.contracts import MAX_CASH_WEIGHT, RegimeStatus
from risk_engine.contracts import (
    LimitCheck,
    Result,
    RiskDecision,
    RiskMeasure,
    Rule,
    deciding_measure,
    is_above,
)
from risk_engine.kill_switch import KillSwitch


def judge(
    weights: Mapping[str, float],
    *,
    proposed: Sequence[RiskMeasure],
    held: Sequence[RiskMeasure],
    switch: KillSwitch,
    regimes: RegimeStatus,
    data_changed: bool,
    settings: RiskEngineSettings,
    refit_interval_sessions: int,
) -> RiskDecision:
    """The decision on ``weights``, which are given by symbol.

    ``proposed`` measures these weights and ``held`` the current holdings; it is empty before the
    first purchase. ``switch`` is the kill switch after the same close. ``regimes`` says how regimes
    entered the portfolio, whose model is refitted every ``refit_interval_sessions``.
    ``data_changed`` says whether the data behind the portfolio changed after it was stored.
    """

    total = math.fsum(weights.values())
    if not (min(weights.values()) >= 0 and abs(total - 1) <= MAX_CASH_WEIGHT):
        raise ValueError("weights must be nonnegative and sum to one")
    checks = _risk_checks(weights, proposed, settings)
    checks += [
        check_kill_switch(switch, settings),
        _signal_check(regimes, settings.max_signal_age_sessions),
        _model_check(regimes, refit_interval_sessions, settings.max_missed_refits),
        _data_check(data_changed),
    ]
    return RiskDecision(tuple(proposed), tuple(held), tuple(checks))


def check_holdings(
    weights: Mapping[str, float],
    *,
    measures: Sequence[RiskMeasure],
    regimes: RegimeStatus,
    settings: RiskEngineSettings,
    refit_interval_sessions: int,
) -> tuple[LimitCheck, ...]:
    """What is really held, by every rule except the kill switch and the data of a portfolio.

    ``weights`` are shares of the whole account. The rest is cash, which a proposed portfolio may
    not have.
    """

    if not (min(weights.values()) >= 0 and math.fsum(weights.values()) <= 1 + MAX_CASH_WEIGHT):
        raise ValueError("weights of holdings must be nonnegative and sum to at most one")
    return (
        *_risk_checks(weights, measures, settings),
        _signal_check(regimes, settings.max_signal_age_sessions),
        _model_check(regimes, refit_interval_sessions, settings.max_missed_refits),
    )


def _risk_checks(
    weights: Mapping[str, float], measures: Sequence[RiskMeasure], settings: RiskEngineSettings
) -> list[LimitCheck]:
    """The limits on VaR, on the largest weight and on each group."""

    grouped = {symbol for group in settings.groups.values() for symbol in group.instruments}
    ungrouped = sorted(set(weights) - grouped)
    if ungrouped:
        raise ValueError(f"no group limit covers {ungrouped}")
    var = deciding_measure(measures).var
    largest = max(weights, key=lambda symbol: weights[symbol])
    checks = [
        _check(
            "value_at_risk",
            var,
            settings.max_var,
            f"one-day VaR at {100 * settings.confidence:g}% is {var:.2%}, "
            f"limit {settings.max_var:.2%}",
        ),
        _weight_check("instrument_weight", largest, weights[largest], settings.max_weight),
    ]
    for name, group in settings.groups.items():
        share = math.fsum(weights.get(symbol, 0.0) for symbol in group.instruments)
        checks.append(_weight_check("group_weight", name, share, group.max_weight))
    return checks


def _check(
    rule: Rule,
    measured: float,
    limit: float,
    reason: str,
    *,
    subject: str | None = None,
    otherwise: Result = "passed",
) -> LimitCheck:
    """A breach if ``measured`` is above ``limit``, ``otherwise`` what the caller says."""

    result: Result = "breached" if is_above(measured, limit) else otherwise
    return LimitCheck(rule, result, measured, limit, reason, subject)


def _weight_check(rule: Rule, subject: str, weight: float, limit: float) -> LimitCheck:
    reason = f"{subject} holds {weight:.2%}, limit {limit:.2%}"
    return _check(rule, weight, limit, reason, subject=subject)


def check_kill_switch(switch: KillSwitch, settings: RiskEngineSettings) -> LimitCheck:
    """A trip is a breach until it is reset, whatever the drawdown is by now."""

    result: Result = "passed"
    reason = f"drawdown is {switch.drawdown:.2%}, limit {settings.max_drawdown:.2%}"
    if switch.trip is not None:
        result = "breached"
        day = switch.trip.session.astimezone(UTC).date().isoformat()
        reason = f"tripped on {day} at a drawdown of {switch.trip.drawdown:.2%} and not reset since"
    elif is_above(switch.drawdown, settings.warn_drawdown):
        result = "warning"
        reason += f", warning at {settings.warn_drawdown:.2%}"
    return LimitCheck("kill_switch", result, switch.drawdown, settings.max_drawdown, reason)


def _signal_check(regimes: RegimeStatus, limit: int) -> LimitCheck:
    """The latest regime probability must exist and be recent, unless regimes are switched off.

    A recent one that is unusable only warns, because the deciding VaR does not need regimes.
    """

    age, fallback = regimes.signal_age_sessions, regimes.fallback_reason
    if age is None:
        if fallback is None:
            return LimitCheck("regime_signal", "passed", None, limit, "regimes are switched off")
        return LimitCheck("regime_signal", "breached", None, limit, fallback)
    reason = f"sessions since the latest regime probability: {age}, limit {limit}"
    if fallback is not None:
        reason += f"; {fallback}"
    otherwise: Result = "passed" if fallback is None else "warning"
    return _check("regime_signal", age, limit, reason, otherwise=otherwise)


def _model_check(regimes: RegimeStatus, refit_interval_sessions: int, limit: int) -> LimitCheck:
    """Refits that the regime model missed: 0 up to one interval old, 1 up to two, and so on."""

    age = regimes.model_age_sessions
    if age is None:
        return LimitCheck("regime_model", "passed", None, limit, "no regime model is in use")
    missed = (age - 1) // refit_interval_sessions
    reason = f"missed refits of the regime model: {missed}, limit {limit}; it is {age} sessions old"
    return _check(
        "regime_model", missed, limit, reason, otherwise="warning" if missed else "passed"
    )


def _data_check(changed: bool) -> LimitCheck:
    """``measured`` is 1 if the data changed and 0 if not, so the limit is 0."""

    reason = "the data are those that the portfolio was made from"
    if changed:
        reason = "the data changed after the portfolio was stored"
    return _check("input_data", float(changed), 0.0, reason)
