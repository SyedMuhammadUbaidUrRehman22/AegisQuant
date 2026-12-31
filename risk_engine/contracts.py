"""Shared Stage 7 contract: units, VaR, the decision on a portfolio, and what a veto does.

Units. Losses are positive decimals of portfolio value: a VaR of 0.025 is a loss of 2.5%, and a
drawdown of 0.15 is a value 15% below its peak. Stage 6 reports drawdowns as negative numbers.
Nothing is annualized.

VaR and CVaR. The VaR at 99% is the loss that is exceeded with a probability of 1%. It does not say
how large such a loss is, so CVaR goes with it: the average of the worst 1% of losses. Among ``n``
equally likely losses, VaR is the ``k``-th largest and CVaR the average of the ``k`` largest, where
``k`` is ``(1 - confidence) * (n + 1)``, rounded down. A new loss like the others then exceeds VaR
with a probability of ``k / (n + 1)``.

Methods. ``scaled_historical`` decides: the returns that the weights would have had in the past,
rescaled to today's volatility. It keeps the extreme losses that really happened, reacts within
days, and uses neither regimes nor the optimizer's covariance. The other methods only inform.
``historical`` does not rescale, so it reacts slowly. ``parametric`` uses the optimizer's covariance
and ``monte_carlo`` Stage 5's scenarios; their Gaussian returns understate extreme losses.

Decision. Every rule is checked. A value above its limit is a breach, and a warning is only logged.
Any breach is a veto, with one exception: a portfolio above the VaR limit is accepted if its VaR and
its CVaR are both below those of the current holdings. Otherwise a veto in a crash would keep the
riskier portfolio.

Changed data. If the returns or regimes behind a portfolio changed after it was stored, it is vetoed
whatever its risk is, because its weights were made for other data.

Veto. The current holdings stay, and the next portfolio starts from them. A decision is final:
nothing that happens later accepts a vetoed portfolio.

Kill switch. It follows the value of the real account, cash included, and trips at the first close
at which the drawdown is above its limit. From then on trading is halted and every portfolio is
vetoed, even a safer one or one of another strategy. A trip sells nothing. A person can still
authorize sales that reduce risk, or an emergency liquidation (``execution_engine``). Drawdown is
counted daily and after costs, from the highest value since the account was opened or last reset.
Only a recovery ends the block: a person confirms it, every condition of ``recovery.py`` is met,
and all open trips are reset together.

Timing. A portfolio decided at the close of session ``d`` is judged with data up to that close. Its
orders trade from session ``d + 1`` on. A switch that trips at the close of ``d + 1`` comes too
late for what was filled by then. What is still open is cancelled, and the next portfolio is
blocked. The evaluation of Stage 7 has no orders: there, a portfolio is traded in full at the close
of ``d + 1`` and the switch follows a strategy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

Method = Literal["scaled_historical", "historical", "parametric", "monte_carlo"]
Rule = Literal[
    "value_at_risk",
    "instrument_weight",
    "group_weight",
    "kill_switch",
    "regime_signal",
    "regime_model",
    "input_data",
]
Result = Literal["passed", "warning", "breached"]
Outcome = Literal["accepted", "accepted_reducing_risk", "vetoed"]

DECIDING_METHOD: Method = "scaled_historical"
DECIDING_HORIZON_SESSIONS = 1
RULES: frozenset[Rule] = frozenset(get_args(Rule))

# Regimes may be switched off or have no history. Everything else can always be measured.
_MAY_BE_UNMEASURED: frozenset[Rule] = frozenset({"regime_signal", "regime_model"})
_ROUNDING = 1e-12


@dataclass(frozen=True)
class RiskMeasure:
    """VaR and CVaR of one portfolio over the next ``horizon_sessions``, by one method."""

    method: Method
    horizon_sessions: int
    var: float
    cvar: float

    def __post_init__(self) -> None:
        if self.horizon_sessions < 1:
            raise ValueError("horizon_sessions must be positive")
        if not (abs(self.var) < 1 and abs(self.cvar) < 1):
            raise ValueError("var and cvar must be decimals between -1 and 1, not percent")
        if self.cvar < self.var - _ROUNDING:
            raise ValueError("cvar averages the losses from var upwards, so it cannot be smaller")


@dataclass(frozen=True)
class LimitCheck:
    """One rule applied to one portfolio, whether it passed or not.

    ``subject`` is the instrument or group that was measured, None for the whole portfolio.
    ``measured`` is None only for a regime rule with nothing to measure. ``reason`` is what a person
    reads in the log.
    """

    rule: Rule
    result: Result
    measured: float | None
    limit: float
    reason: str
    subject: str | None = None

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("a check needs a reason")
        if self.measured is None:
            if self.rule not in _MAY_BE_UNMEASURED:
                raise ValueError(f"{self.rule} must be measured")
        elif not math.isfinite(self.measured):
            raise ValueError(f"{self.rule} must be measured as a finite number")
        elif is_above(self.measured, self.limit) and self.result != "breached":
            raise ValueError(f"{self.rule} is above its limit, which is a breach")
        if not math.isfinite(self.limit):
            raise ValueError(f"{self.rule} needs a finite limit")


@dataclass(frozen=True)
class RiskDecision:
    """The judgement on one proposed portfolio.

    ``proposed`` and ``held`` measure the proposed weights and the current holdings at the same
    close. ``held`` is empty if nothing is held. ``checks`` holds every rule at least once.
    """

    proposed: tuple[RiskMeasure, ...]
    held: tuple[RiskMeasure, ...]
    checks: tuple[LimitCheck, ...]

    def __post_init__(self) -> None:
        unchecked = RULES.difference(check.rule for check in self.checks)
        if unchecked:
            raise ValueError(f"a decision needs every rule; unchecked: {sorted(unchecked)}")
        if len({(check.rule, check.subject) for check in self.checks}) != len(self.checks):
            raise ValueError("a rule can judge the same subject only once")
        var = deciding_measure(self.proposed).var
        if any(check.rule == "value_at_risk" and check.measured != var for check in self.checks):
            raise ValueError("the VaR limit must judge the deciding VaR of the proposed weights")
        if self.held:
            deciding_measure(self.held)

    @property
    def breaches(self) -> tuple[LimitCheck, ...]:
        return tuple(check for check in self.checks if check.result == "breached")

    @property
    def reduces_risk(self) -> bool:
        """Whether VaR and CVaR are both below those of the current holdings."""

        if not self.held:
            return False
        proposed, held = deciding_measure(self.proposed), deciding_measure(self.held)
        return proposed.var < held.var and proposed.cvar < held.cvar

    @property
    def outcome(self) -> Outcome:
        """Follows from the checks, so no decision can accept what a rule forbids."""

        broken = {check.rule for check in self.breaches}
        if not broken:
            return "accepted"
        if broken == {"value_at_risk"} and self.reduces_risk:
            return "accepted_reducing_risk"
        return "vetoed"

    @property
    def accepted(self) -> bool:
        return self.outcome != "vetoed"


def is_above(measured: float, limit: float) -> bool:
    """Whether a limit is broken. Smaller differences than ``_ROUNDING`` are floating-point noise:
    computed as 1 - 0.85, a fall of 15% is a little more than 0.15."""

    return measured > limit + _ROUNDING


def deciding_measure(measures: Sequence[RiskMeasure]) -> RiskMeasure:
    """The one-day measure that the VaR limit applies to; raises unless there is exactly one."""

    found = [
        item
        for item in measures
        if (item.method, item.horizon_sessions) == (DECIDING_METHOD, DECIDING_HORIZON_SESSIONS)
    ]
    if len(found) != 1:
        raise ValueError(f"need one one-day {DECIDING_METHOD} measure, found {len(found)}")
    return found[0]
