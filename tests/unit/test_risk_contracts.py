"""Stage 7 contract: a decision's outcome follows from its checks, and gaps in it are refused."""

from __future__ import annotations

from typing import Any

import pytest

from risk_engine.contracts import (
    RULES,
    LimitCheck,
    RiskDecision,
    RiskMeasure,
    Rule,
    deciding_measure,
)


def _measure(var: float, cvar: float, **changes: Any) -> RiskMeasure:
    values: dict[str, Any] = {"method": "scaled_historical", "horizon_sessions": 1}
    return RiskMeasure(var=var, cvar=cvar, **(values | changes))


def _check(rule: Rule, **changes: Any) -> LimitCheck:
    values: dict[str, Any] = {
        "result": "passed",
        "measured": 0.02,
        "limit": 0.025,
        "reason": "within the limit",
    }
    return LimitCheck(rule=rule, **(values | changes))


PROPOSED = _measure(0.02, 0.03)
RISKIER = _measure(0.05, 0.07)


def _decision(
    *changed: LimitCheck, proposed: RiskMeasure = PROPOSED, held: tuple[RiskMeasure, ...] = ()
) -> RiskDecision:
    """Every rule passes, except where ``changed`` says otherwise."""

    others = RULES.difference(check.rule for check in changed)
    return RiskDecision((proposed,), held, (*map(_check, sorted(others)), *changed))


def test_warnings_do_not_stop_a_portfolio() -> None:
    warning = _check("regime_signal", result="warning", measured=3, limit=5, reason="3 days old")
    for decision in (_decision(), _decision(warning)):
        assert decision.outcome == "accepted"
        assert decision.breaches == ()


@pytest.mark.parametrize(
    ("held", "outcome"),
    [
        ((), "vetoed"),  # A first portfolio has nothing to be compared with.
        ((_measure(0.031, 0.061),), "accepted_reducing_risk"),
        ((_measure(0.030, 0.061),), "vetoed"),  # Same VaR.
        ((_measure(0.031, 0.060),), "vetoed"),  # Same CVaR.
        ((_measure(0.050, 0.055),), "vetoed"),  # Lower VaR, but larger losses beyond it.
        ((_measure(0.026, 0.080),), "vetoed"),  # Lower CVaR, but larger VaR.
    ],
)
def test_a_var_above_the_limit_needs_lower_var_and_cvar(
    held: tuple[RiskMeasure, ...], outcome: str
) -> None:
    breach = _check("value_at_risk", result="breached", measured=0.03, reason="3.0% above 2.5%")
    decision = _decision(breach, proposed=_measure(0.03, 0.06), held=held)
    assert decision.breaches == (breach,)
    assert decision.outcome == outcome
    assert decision.accepted is (outcome != "vetoed")


@pytest.mark.parametrize("rule", sorted(RULES - {"value_at_risk"}))
def test_lower_risk_excuses_no_other_breach(rule: Rule) -> None:
    other = _check(rule, result="breached", measured=0.03, reason="above the limit")
    var = _check("value_at_risk", result="breached", measured=0.03, reason="3.0% above 2.5%")
    alone = _decision(other, held=(RISKIER,))
    together = _decision(other, var, proposed=_measure(0.03, 0.04), held=(RISKIER,))
    assert alone.reduces_risk and together.reduces_risk
    assert alone.outcome == together.outcome == "vetoed"


def test_a_tripped_switch_vetoes_after_the_loss_was_recovered() -> None:
    tripped = _check(
        "kill_switch", result="breached", measured=0.08, limit=0.15, reason="tripped at 15.4%"
    )
    assert _decision(tripped, held=(RISKIER,)).outcome == "vetoed"


@pytest.mark.parametrize("rule", sorted(RULES))
def test_a_rule_that_was_not_checked_is_refused(rule: Rule) -> None:
    checks = tuple(_check(other) for other in sorted(RULES - {rule}))
    with pytest.raises(ValueError, match=rf"unchecked: \['{rule}'\]"):
        RiskDecision((PROPOSED,), (), checks)


def test_each_group_is_judged_once() -> None:
    equity, bond = (_check("group_weight", subject=name) for name in ("equity", "bond"))
    assert _decision(equity, bond).outcome == "accepted"
    with pytest.raises(ValueError, match="only once"):
        _decision(equity, bond, equity)


def test_the_var_limit_judges_the_deciding_var() -> None:
    with pytest.raises(ValueError, match="deciding VaR of the proposed weights"):
        _decision(_check("value_at_risk", measured=0.019))


@pytest.mark.parametrize(
    "measures",
    [
        (),
        (_measure(0.02, 0.03, method="parametric"),),
        (_measure(0.02, 0.03, horizon_sessions=21),),
        (PROPOSED, PROPOSED),
    ],
)
def test_exactly_one_measure_decides(measures: tuple[RiskMeasure, ...]) -> None:
    checks = tuple(map(_check, sorted(RULES)))
    with pytest.raises(ValueError, match="need one one-day scaled_historical"):
        RiskDecision(measures, (), checks)
    if measures:
        with pytest.raises(ValueError, match="need one one-day scaled_historical"):
            RiskDecision((PROPOSED,), measures, checks)


def test_the_deciding_measure_is_found_among_the_others() -> None:
    informing = (
        _measure(0.01, 0.02, method="historical"),
        _measure(0.06, 0.07, horizon_sessions=21),
    )
    assert deciding_measure((informing[0], PROPOSED, informing[1])) is PROPOSED


@pytest.mark.parametrize(
    ("rule", "changes", "message"),
    [
        ("value_at_risk", {"measured": 0.0251}, "above its limit, which is a breach"),
        ("kill_switch", {"measured": 0.16, "limit": 0.15, "result": "warning"}, "is a breach"),
        ("value_at_risk", {"measured": None}, "must be measured"),
        ("kill_switch", {"measured": None, "result": "breached"}, "must be measured"),
        ("group_weight", {"measured": float("nan")}, "finite number"),
        ("group_weight", {"limit": float("inf")}, "finite limit"),
        ("regime_signal", {"measured": None, "limit": float("nan")}, "finite limit"),
        ("regime_model", {"reason": " "}, "needs a reason"),
    ],
)
def test_checks_that_hide_something_are_refused(
    rule: Rule, changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _check(rule, **changes)


def test_a_limit_itself_is_allowed_and_regimes_may_have_nothing_to_measure() -> None:
    _check("value_at_risk", measured=0.025)
    _check("regime_signal", measured=None, reason="regimes are switched off")
    _check("regime_signal", measured=None, result="breached", reason="no regime history")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"var": 2.5, "cvar": 3.1}, "not percent"),
        ({"cvar": 3.1}, "not percent"),
        ({"var": float("nan")}, "not percent"),
        ({"cvar": float("nan")}, "not percent"),
        ({"var": 0.031}, "cannot be smaller"),
        ({"horizon_sessions": 0}, "must be positive"),
    ],
)
def test_impossible_measures_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _measure(**({"var": 0.02, "cvar": 0.03} | changes))


def test_equal_losses_and_gains_are_valid_measures() -> None:
    assert _measure(0.1, 0.1 - 1e-16).cvar < 0.1  # Rounding can put an average below its values.
    assert _measure(-0.002, -0.001).var < 0  # Even the worst days were gains.
