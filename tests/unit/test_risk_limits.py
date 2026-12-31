"""The limit check just below, at and above every limit, with the evaluated settings."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from portfolio_optimization.contracts import RegimeStatus
from risk_engine.contracts import LimitCheck, RiskDecision, RiskMeasure, Rule
from risk_engine.evaluation import protocol
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.limits import check_holdings, judge

SETTINGS = protocol.LIMITS
EQUITY, BOND, COMMODITY = (SETTINGS.groups[name].instruments for name in SETTINGS.groups)
EQUAL = dict.fromkeys((*EQUITY, *BOND, *COMMODITY), 0.05)
CURRENT = RegimeStatus(signal_age_sessions=0, model_age_sessions=17)
TRIPPED = KillSwitch(0.846, 1.0, Trip(datetime(2020, 3, 9, 20, tzinfo=UTC), 0.154))


def _measure(var: float) -> RiskMeasure:
    return RiskMeasure("scaled_historical", 1, var, 1.3 * var)


def _judge(
    weights: dict[str, float] = EQUAL,
    *,
    var: float = 0.012,
    held: float | None = None,
    switch: KillSwitch | None = None,
    regimes: RegimeStatus = CURRENT,
    data_changed: bool = False,
) -> RiskDecision:
    """Judge a portfolio that is fine unless told otherwise; ``held`` is the VaR of the holdings."""

    return judge(
        weights,
        proposed=[_measure(var)],
        held=[] if held is None else [_measure(held)],
        switch=switch or KillSwitch(),
        regimes=regimes,
        data_changed=data_changed,
        settings=SETTINGS,
        refit_interval_sessions=63,
    )


def _find(decision: RiskDecision, rule: Rule, subject: str | None = None) -> LimitCheck:
    (found,) = (
        check
        for check in decision.checks
        if check.rule == rule and subject in (None, check.subject)
    )
    return found


def _spread(share: float, inside: tuple[str, ...], outside: tuple[str, ...]) -> dict[str, float]:
    """``share`` divided equally over ``inside`` and the rest over ``outside``."""

    weights = dict.fromkeys(inside, share / len(inside))
    return weights | dict.fromkeys(outside, (1 - share) / len(outside))


def test_equal_weight_passes_every_rule() -> None:
    decision = _judge()
    assert decision.outcome == "accepted"
    assert [(check.rule, check.subject, check.result) for check in decision.checks] == [
        ("value_at_risk", None, "passed"),
        ("instrument_weight", "SPY", "passed"),
        ("group_weight", "equity", "passed"),
        ("group_weight", "bond", "passed"),
        ("group_weight", "commodity", "passed"),
        ("kill_switch", None, "passed"),
        ("regime_signal", None, "passed"),
        ("regime_model", None, "passed"),
        ("input_data", None, "passed"),
    ]
    shares = [_find(decision, "group_weight", name).measured for name in SETTINGS.groups]
    assert shares == pytest.approx([0.60, 0.25, 0.15])


@pytest.mark.parametrize(
    ("var", "outcome"), [(0.0249, "accepted"), (0.025, "accepted"), (0.0251, "vetoed")]
)
def test_var_limit(var: float, outcome: str) -> None:
    assert _judge(var=var).outcome == outcome


@pytest.mark.parametrize(
    ("share", "outcome"), [(0.2499, "accepted"), (0.25, "accepted"), (0.2501, "vetoed")]
)
def test_limit_on_one_instrument(share: float, outcome: str) -> None:
    others = tuple(symbol for symbol in EQUAL if symbol != "TLT")
    decision = _judge(_spread(share, ("TLT",), others))
    assert _find(decision, "instrument_weight").subject == "TLT"
    assert decision.outcome == outcome
    assert len(decision.breaches) == (outcome == "vetoed")


@pytest.mark.parametrize(
    ("name", "inside", "limit"), [("equity", EQUITY, 0.75), ("commodity", COMMODITY, 0.30)]
)
def test_limits_on_groups(name: str, inside: tuple[str, ...], limit: float) -> None:
    for share, outcome in (
        (limit - 1e-4, "accepted"),
        (limit, "accepted"),
        (limit + 1e-4, "vetoed"),
    ):
        decision = _judge(_spread(share, inside, BOND))
        assert _find(decision, "group_weight", name).measured == pytest.approx(share)
        assert decision.outcome == outcome
        assert [check.subject for check in decision.breaches] == [name] * (outcome == "vetoed")


def test_bonds_have_no_limit_as_a_group() -> None:
    assert _judge(_spread(1.0, BOND, EQUITY)).outcome == "accepted"


@pytest.mark.parametrize(
    ("drawdown", "result"),
    [(0.0999, "passed"), (0.10, "passed"), (0.1001, "warning"), (0.15, "warning")],
)
def test_a_drawdown_only_warns_until_the_switch_trips(drawdown: float, result: str) -> None:
    decision = _judge(switch=KillSwitch(1 - drawdown))
    assert _find(decision, "kill_switch").result == result
    assert decision.outcome == "accepted"


def test_a_tripped_switch_blocks_even_a_much_safer_portfolio() -> None:
    decision = _judge(var=0.001, held=0.05, switch=TRIPPED)
    assert decision.reduces_risk
    assert [check.rule for check in decision.breaches] == ["kill_switch"]
    assert decision.outcome == "vetoed"


def test_changed_data_veto_even_a_much_safer_portfolio() -> None:
    decision = _judge(var=0.001, held=0.05, data_changed=True)
    assert decision.reduces_risk
    (breach,) = decision.breaches
    assert (breach.rule, breach.measured, breach.limit) == ("input_data", 1, 0)
    assert decision.outcome == "vetoed"


def test_a_fall_blocks_portfolios_until_the_reset() -> None:
    """The value goes to 0.95, 0.893, 0.839, 0.873 and 0.960. Only a reset ends the block."""

    switch, outcomes = KillSwitch(), []
    for day, daily_return in enumerate([-0.05, -0.06, -0.06, 0.04, 0.10]):
        session = datetime(2020, 3, 2, 21, tzinfo=UTC) + timedelta(days=day)
        switch = switch.after_close(session, daily_return, SETTINGS.max_drawdown)
        outcomes.append(_judge(switch=switch).outcome)
    assert outcomes == ["accepted", "accepted", "vetoed", "vetoed", "vetoed"]
    assert _judge(switch=switch.reset()).outcome == "accepted"


def test_a_switch_that_should_have_tripped_is_refused() -> None:
    """For example one that was followed with a looser limit."""

    with pytest.raises(ValueError, match="kill_switch is above its limit"):
        _judge(switch=KillSwitch(0.8))


@pytest.mark.parametrize(
    ("regimes", "signal", "model", "outcome"),
    [
        (RegimeStatus(), "passed", "passed", "accepted"),
        (RegimeStatus(None, 0, 63), "passed", "passed", "accepted"),
        (RegimeStatus(None, 0, 64), "passed", "warning", "accepted"),
        (RegimeStatus(None, 0, 126), "passed", "warning", "accepted"),
        (RegimeStatus(None, 0, 127), "passed", "breached", "vetoed"),
        (RegimeStatus("thin_state: 40 sessions", 0, 17), "warning", "passed", "accepted"),
        (RegimeStatus("stale: 1 session", 1, 18), "warning", "passed", "accepted"),
        (RegimeStatus("stale: 5 sessions", 5, 64), "warning", "warning", "accepted"),
        # Above 126 sessions the model is a veto, even if it is so old only because the signal is.
        (RegimeStatus("stale: 5 sessions", 5, 127), "warning", "breached", "vetoed"),
        (RegimeStatus("stale: 6 sessions", 6, 23), "breached", "passed", "vetoed"),
        (RegimeStatus("no_history: none"), "breached", "passed", "vetoed"),
    ],
)
def test_old_or_missing_regimes(
    regimes: RegimeStatus, signal: str, model: str, outcome: str
) -> None:
    decision = _judge(regimes=regimes)
    assert _find(decision, "regime_signal").result == signal
    assert _find(decision, "regime_model").result == model
    assert decision.outcome == outcome


@pytest.mark.parametrize(
    ("held", "switch", "outcome"),
    [
        (None, None, "vetoed"),
        (0.029, None, "vetoed"),
        (0.031, None, "accepted_reducing_risk"),
        (0.031, TRIPPED, "vetoed"),
    ],
)
def test_a_var_above_the_limit_is_accepted_only_if_it_lowers_risk(
    held: float | None, switch: KillSwitch | None, outcome: str
) -> None:
    assert _judge(var=0.03, held=held, switch=switch).outcome == outcome


def test_reasons_tell_a_person_what_was_found() -> None:
    weights = {"SPY": 0.5, "QQQ": 0.4, "TLT": 0.1}
    regimes = RegimeStatus("stale: no run since 2020-02-20", 12, 139)
    decision = _judge(weights, var=0.0312, switch=TRIPPED, regimes=regimes, data_changed=True)
    assert [check.reason for check in decision.breaches] == [
        "one-day VaR at 99% is 3.12%, limit 2.50%",
        "SPY holds 50.00%, limit 25.00%",
        "equity holds 90.00%, limit 75.00%",
        "tripped on 2020-03-09 at a drawdown of 15.40% and not reset since",
        "sessions since the latest regime probability: 12, limit 5; stale: no run since 2020-02-20",
        "missed refits of the regime model: 2, limit 1; it is 139 sessions old",
        "the data changed after the portfolio was stored",
    ]
    warning = _find(_judge(switch=KillSwitch(0.88)), "kill_switch")
    assert warning.reason == "drawdown is 12.00%, limit 15.00%, warning at 10.00%"


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ({"SPY": 0.5, "XLV": 0.5}, r"no group limit covers \['XLV'\]"),
        ({"SPY": 1.1, "TLT": -0.1}, "nonnegative and sum to one"),
        ({"SPY": 0.5, "TLT": 0.6}, "nonnegative and sum to one"),
        # Cash belongs to real holdings only.
        ({"SPY": 0.5, "TLT": 0.4}, "nonnegative and sum to one"),
        ({"SPY": 0.5, "TLT": math.nan}, "nonnegative and sum to one"),
        ({"SPY": math.nan, "TLT": 0.5}, "nonnegative and sum to one"),
    ],
)
def test_portfolios_that_the_limits_cannot_judge_are_refused(
    weights: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _judge(weights)


def _check_held(weights: dict[str, float], var: float = 0.012) -> tuple[LimitCheck, ...]:
    return check_holdings(
        weights,
        measures=[_measure(var)],
        regimes=CURRENT,
        settings=SETTINGS,
        refit_interval_sessions=63,
    )


@pytest.mark.parametrize("invested", [0.0, 0.4, 1.0])
def test_holdings_may_be_partly_or_wholly_cash(invested: float) -> None:
    """The limits apply to shares of the whole account, so cash lowers each of them."""

    checks = _check_held({symbol: invested * share for symbol, share in EQUAL.items()})
    assert {check.result for check in checks} == {"passed"}
    shares = [check.measured for check in checks if check.rule == "group_weight"]
    assert shares == pytest.approx([0.60 * invested, 0.25 * invested, 0.15 * invested])


def test_holdings_are_checked_by_all_rules_that_do_not_need_a_portfolio() -> None:
    kept = [check for check in _judge().checks if check.rule not in ("kill_switch", "input_data")]
    assert list(_check_held(EQUAL)) == kept


@pytest.mark.parametrize("wrong", [-0.1, 0.6, math.nan])
def test_impossible_holdings_are_refused(wrong: float) -> None:
    with pytest.raises(ValueError, match="nonnegative and sum to at most one"):
        _check_held({"SPY": 0.5, "TLT": wrong})
