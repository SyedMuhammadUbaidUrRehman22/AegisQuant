"""Stage 7 evaluation: vetoes and resets by hand, a second calculation, and no look-ahead."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date

import numpy as np
import pytest

from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeCalibration,
    RegimeSource,
    ReturnPanel,
    calibrate_panel,
    horizon_covariance,
)
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import Measures, measure
from portfolio_optimization.evaluation.simulation import simulate
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from risk_engine.contracts import LimitCheck, Outcome
from risk_engine.evaluation import protocol
from risk_engine.evaluation.coverage import (
    Coverage,
    check_coverage,
    describe_coverage,
    forecast_risk,
    next_losses,
)
from risk_engine.evaluation.replay import Judgement, ReplayedTrip, replay
from risk_engine.evaluation.report import WITH, WITHOUT, EvaluationReport, evaluate
from risk_engine.kill_switch import KillSwitch
from risk_engine.limits import check_kill_switch
from tests.unit.test_monte_carlo_calibration import (
    FAMILY,
    _model,
    _panel,
    _probability_rows,
    _Reader,
    _stamp,
)
from tests.unit.test_portfolio_estimates import LASTING

SYMBOLS = ("SPY", "QQQ", "TLT", "IEF", "SHY", "GLD")
SESSIONS, LOOKBACK = 481, 200
DECISIONS = tuple(range(206, 459, 21))
EARLY_DECISIONS = tuple(range(0, 337, 21))
EQUAL = np.full(6, 1 / 6)


def _day(session: int) -> date:
    return _stamp(session).date()


def _accept(*_: object) -> tuple[Outcome, tuple[LimitCheck, ...]]:
    return "accepted", ()


def _drawdown_only(*given: object) -> tuple[Outcome, tuple[LimitCheck, ...]]:
    switch = given[-1]
    assert isinstance(switch, KillSwitch)
    check = check_kill_switch(switch, protocol.LIMITS)
    return "vetoed" if check.result == "breached" else "accepted", (check,)


# --- The replay, by hand -------------------------------------------------------------------------


def test_without_a_veto_it_is_stage_6s_simulation() -> None:
    rng = np.random.default_rng(4)
    values = rng.normal(0, 0.02, (120, 3))
    targets = {session: rng.dirichlet(np.ones(3)) for session in (10, 31, 52, 73)}
    seen: list[list[FloatArray]] = [[], []]

    def buy(record: list[FloatArray]) -> Callable[[int, FloatArray | None], FloatArray]:
        def decide(session: int, held: FloatArray | None) -> FloatArray:
            record.append(np.zeros(3) if held is None else held)
            return targets[session]

        return decide

    ours = replay(_panel(values), tuple(targets), buy(seen[0]), _accept)
    theirs = simulate(values, tuple(targets), buy(seen[1]))
    assert (ours.sessions[0], len(ours.sessions)) == (theirs.first_session, len(theirs.returns))
    np.testing.assert_allclose(ours.returns[ours.sessions], theirs.returns, atol=1e-14)
    np.testing.assert_allclose(ours.turnover[ours.sessions], theirs.turnover, atol=1e-14)
    np.testing.assert_allclose(ours.cost[ours.sessions], theirs.cost, atol=1e-16)
    np.testing.assert_allclose(seen[0], seen[1], atol=1e-14)
    held = [theirs.holdings(values, session) for session in ours.sessions]
    np.testing.assert_allclose(ours.weights[ours.sessions], held, atol=1e-14)
    assert not ours.weights[:11].any() and not ours.returns[ours.sessions[-1] + 1 :].any()


def test_after_a_veto_nothing_is_traded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decided in sessions 0, 2 and 4 and traded one session later. The second is vetoed."""

    monkeypatch.setattr(stage_6, "HOLDING_SESSIONS", 2)
    returns = [[9, 9], [9, 9], [0.1, 0], [0, 0.2], [-0.5, 0.1], [1, 0], [0.5, 0], [0, 1], [9, 9]]
    seen: list[FloatArray | None] = []

    def buy(session: int, held: FloatArray | None) -> FloatArray:
        seen.append(held)
        return np.array([0.8, 0.2] if session else [0.5, 0.5])

    def judge(session: int, *_: object) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        return "vetoed" if session == 2 else "accepted", ()

    result = replay(_panel(np.log1p(np.array(returns))), (0, 2, 4), buy, judge)
    # $50 of each become $55 and $50, then $55 and $60, and without a trade $27.50 and $66.
    assert seen[0] is None
    np.testing.assert_allclose(seen[1:], [[55 / 105, 50 / 105], [27.5 / 93.5, 66 / 93.5]])
    # In session 5 they are worth $55 and $66. 80% of $121 is $96.80, so $41.80 change hands.
    after_trade = 121 - 0.0418
    last = after_trade * (0.8 * 1.5 + 0.2)
    dollars = [100, 105, 115, 93.5, after_trade, last, last + after_trade * 0.2]
    np.testing.assert_allclose(result.returns[2:8], np.divide(dollars[1:], dollars[:-1]) - 1)
    np.testing.assert_allclose(result.turnover, np.eye(9)[5] * 41.8 / 121)
    np.testing.assert_allclose(result.weights[5], [0.8, 0.2])
    assert result.sessions == range(2, 8) and result.returns[8] == 0
    assert [item.outcome for item in result.judgements] == ["accepted", "vetoed", "accepted"]


def test_if_the_first_portfolio_is_vetoed_nothing_is_held_until_the_next() -> None:
    values = np.full((60, 2), 0.01)
    given: list[FloatArray | None] = []

    def buy(_: int, held: FloatArray | None) -> FloatArray:
        given.append(held)
        return np.array([0.5, 0.5])

    def judge(session: int, *_: object) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        return "vetoed" if session == 0 else "accepted", ()

    result = replay(_panel(values), (0, 21), buy, judge)
    assert given == [None, None]
    assert not result.weights[:22].any() and not result.returns[:23].any()
    np.testing.assert_allclose(result.returns[23:44], math.expm1(0.01))
    # The first purchase is free, whenever it happens.
    assert not result.cost.any() and result.sessions == range(2, 44)


@pytest.mark.parametrize(
    ("fall", "vetoed", "reset", "cost"),
    [
        # At the close of a decision the trip counts at once. 63 sessions later is a decision.
        (21, [21, 42, 63], 84, 0),
        # At the close of the trade it comes too late, and at decision 84 it is 62 sessions old.
        # The cost of replacing 30% counts as a loss, here and after the reset.
        (22, [42, 63, 84], 105, 0.0003),
    ],
)
def test_a_trip_blocks_until_the_first_decision_after_63_sessions(
    fall: int, vetoed: list[int], reset: int, cost: float
) -> None:
    values = np.zeros((149, 2))
    values[fall] = math.log(0.84)
    values[reset + 5] = math.log(0.90)  # Together 24% below the first peak, but only 10% new.
    values[-1] = math.log(0.94)  # With this one 15.4% since the reset.
    decisions = tuple(range(0, 127, 21))
    targets = {21: np.array([0.2, 0.8])}
    result = replay(
        _panel(values),
        decisions,
        lambda session, _: targets.get(session, EQUAL[:2] * 3),
        _drawdown_only,
    )
    assert [item.day for item in result.judgements if item.outcome == "vetoed"] == [
        _day(session) for session in vetoed
    ]
    first, second = result.trips
    left, left_after_reset = 0.84 * (1 - cost), 0.90 * 0.94 * (1 - cost)
    assert first == ReplayedTrip(_day(fall), pytest.approx(1 - left), _day(reset))
    assert second == ReplayedTrip(_day(148), pytest.approx(1 - left_after_reset), None)
    # The portfolio of session 21 is bought unless the switch tripped by then.
    np.testing.assert_allclose(result.weights[22], [0.5, 0.5] if fall == 21 else [0.2, 0.8])


# --- The VaR against the losses, by hand ---------------------------------------------------------


@pytest.mark.parametrize(
    ("breaches", "conclusion"),
    [
        (0, "The VaR overstates risk"),
        (23, "The VaR overstates risk"),
        (24, "Consistent with 1%"),
        (46, "Consistent with 1%"),
        (47, "The VaR understates risk"),
    ],
)
def test_conclusion_follows_the_protocols_table(breaches: int, conclusion: str) -> None:
    losses = np.zeros(protocol.RETURN_COUNT)
    losses[:breaches] = 0.021
    losses[breaches : breaches + 9] = 0.02  # As large as the VaR is not above it.
    result = check_coverage(losses, np.full(len(losses), 0.02), 0.99)
    assert (result.forecasts, result.breaches, result.conclusion) == (3486, breaches, conclusion)
    assert result.expected == pytest.approx(34.86)


@pytest.mark.parametrize(("sessions", "most"), [(1, 1), (3, 2), (4, 3), (8, 4)])
def test_coverage_by_hand(monkeypatch: pytest.MonkeyPatch, sessions: int, most: int) -> None:
    """Breaches on days 0, 2, 3 and 6."""

    monkeypatch.setattr(protocol, "CLUSTER_SESSIONS", sessions)
    losses = np.array([0.03, 0.0, 0.05, 0.04, -0.01, 0.01, 0.06, 0.01])
    var = np.array([0.02, 0.01, 0.04, 0.03, 0.02, 0.05, 0.05, 0.02])
    days = [_day(session) for session in range(8)]
    periods = {"start": (days[0], days[2]), "end": (days[5], days[7]), "other": (days[3], days[4])}
    result = describe_coverage(losses, np.column_stack([var, var + 0.02]), 0.95, days, periods)
    assert result == Coverage(
        breaches=4,
        expected=pytest.approx(0.4),
        breaches_in={"start": 2, "end": 1, "other": 1},
        most_in_cluster=most,
        breach_loss=pytest.approx((0.03 + 0.05 + 0.04 + 0.06) / 4),
        breach_cvar=pytest.approx((0.04 + 0.06 + 0.05 + 0.07) / 4),
    )
    none = describe_coverage(losses, np.ones((8, 2)), 0.95, days, {})
    assert (none.breaches, none.most_in_cluster, none.breach_loss) == (0, 0, None)


def test_a_loss_is_that_of_the_weights_held_the_close_before() -> None:
    log_returns = np.log1p(np.array([[9.0, 9.0], [0.10, -0.20], [-0.5, 0.0], [0.0, 0.3]]))
    weights = np.array([[0.5, 0.5], [0.4, 0.6], [1.0, 0.0], [7.0, 7.0]])
    np.testing.assert_allclose(next_losses([0, 1, 2], weights, log_returns), [0.05, 0.2, 0.0])


# --- The whole evaluation on a made-up market ----------------------------------------------------


def _history(changed_from: int = SESSIONS) -> tuple[ReturnPanel, RegimeSource]:
    """Six ETFs, calm and stressed in turn, with a slow fall. Two refits fail near the end.

    From ``changed_from`` on, everything is different.
    """

    rng = np.random.default_rng(8)
    stressed = (np.arange(SESSIONS) // 50) % 2 == 1
    market = np.where(stressed, 0.026, 0.008) * rng.standard_normal(SESSIONS)
    market[230:262] -= 0.013
    noise = rng.normal(0, [0.002, 0.004, 0.003, 0.002, 0.0005, 0.005], (SESSIONS, 6))
    values = np.outer(market, [1.0, 1.2, 0.35, 0.2, 0.03, 0.4]) + noise
    second = np.where(stressed, 0.9, 0.2)
    probabilities = np.column_stack([1 - second, second])
    values[changed_from:] *= -2
    probabilities[changed_from:] = probabilities[changed_from:, ::-1]
    models = [
        _model(str(refit), trained_through=_stamp(refit), transition=LASTING) for refit in REFITS
    ]
    rows = [
        row
        for refit, end, model in zip(REFITS, (*REFITS[1:], SESSIONS - 1), models, strict=True)
        for row in _probability_rows(probabilities[refit + 1 : end + 1], [model], first=refit + 1)
    ]
    return _panel(values), RegimeSource(_Reader(rows, models), FAMILY, "SPY", min_state_sessions=20)


# Every 63 sessions. Those of sessions 377 and 440 are missing.
REFITS = (-1, 62, 125, 188, 251, 314)


@pytest.fixture(scope="module", autouse=True)
def _made_up_periods() -> Iterator[None]:
    """The crises and the calm year, moved to the made-up sessions."""

    periods = {"calm": (400, 449), "covid": (240, 290), "rate_hikes": (350, 399)}
    dated = {name: (_day(first), _day(last)) for name, (first, last) in periods.items()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage_6, "EXIT_PERIODS", dated)
        patch.setattr(protocol, "CRISES", dated)
        yield


def _evaluate(
    history: tuple[ReturnPanel, RegimeSource], losses: Sequence[int] = range(208, SESSIONS)
) -> EvaluationReport:
    return evaluate(
        *history,
        symbols=SYMBOLS,
        decisions=[_day(session) for session in DECISIONS],
        loss_days=[_day(session) for session in losses],
        early_decisions=[_day(session) for session in EARLY_DECISIONS],
        lookback_sessions=LOOKBACK,
        refit_interval_sessions=63,
    )


@pytest.fixture(scope="module")
def report() -> EvaluationReport:
    return _evaluate(_history())


@dataclass
class SecondReplay:
    """Results of ``count_dollars``, by session."""

    dollars: dict[int, float] = field(default_factory=dict)
    replaced: dict[int, float] = field(default_factory=dict)
    vetoes: dict[int, set[str]] = field(default_factory=dict)
    warnings: dict[int, set[str]] = field(default_factory=dict)
    reducing: list[int] = field(default_factory=list)
    trips: list[tuple[int, float, int | None]] = field(default_factory=list)


def second_var(
    weights: FloatArray, returns: FloatArray, level: float = 0.99
) -> tuple[float, float]:
    """The deciding VaR and CVaR from the protocol's text. ``returns`` are simple."""

    daily = [float(value) for value in returns @ weights]
    variance = sum(value**2 for value in daily[:60]) / 60
    ratios = []
    for value in daily[60:]:
        ratios.append(value / math.sqrt(variance))
        variance = 0.94 * variance + 0.06 * value**2
    losses = sorted((-ratio * math.sqrt(variance) for ratio in ratios), reverse=True)
    size = int((1 - level) * (len(losses) + 1) + 1e-9)
    return losses[size - 1], sum(losses[:size]) / size


def count_dollars(
    prices: FloatArray,
    symbols: Sequence[str],
    decisions: Sequence[int],
    buy: Callable[[int, FloatArray | None], FloatArray],
    model_age: Callable[[int], int] | None,
    lookback: int | None,
) -> SecondReplay:
    """The replay with the engine once more, in shares and dollars, with the limits typed by hand.

    ``model_age`` is None for a strategy without regimes. ``lookback`` is None for 2008, when only
    the drawdown counts. It shares no code with the risk engine.
    """

    equity = {"SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "VNQ", "XLE", "XLF", "XLK", "XLP", "XLU"}
    commodities = {"GLD", "SLV", "USO"}
    simple = prices[1:] / prices[:-1] - 1  # Row s - 1 is the return of session s.
    result, shares, order, counted_from = SecondReplay(), np.zeros(len(symbols)), None, 0
    for session in range(decisions[0], decisions[-1] + 23):
        worth = shares * prices[session]
        total = float(worth.sum())
        if order is not None:
            if total == 0:
                total, counted_from = 1_000_000.0, session
            else:
                sold = float(np.maximum(worth - order * total, 0).sum())
                bought = float(np.maximum(order * total - worth, 0).sum())
                result.replaced[session] = (sold + bought) / 2 / total
                total -= 0.0005 * (sold + bought)
            shares, order = order / order.sum() * total / prices[session], None
        blocked = bool(result.trips) and result.trips[-1][2] is None
        fall = 0.0
        if total > 0:
            result.dollars[session] = total
            fall = 1 - total / max(result.dollars[day] for day in range(counted_from, session + 1))
            if fall > 0.15 and not blocked:
                blocked = True
                result.trips.append((session, fall, None))
        if session not in decisions:
            continue
        if blocked and session >= result.trips[-1][0] + 63:
            result.trips[-1] = (*result.trips[-1][:2], session)
            blocked, counted_from, fall = False, session, 0.0
        held = shares * prices[session] / total if total > 0 else None
        wanted = buy(session, held)
        broken = {"kill_switch"} if blocked else set[str]()
        reduces = False
        if lookback is not None:
            known = simple[session - lookback : session]
            var, cvar = second_var(wanted, known)
            if held is not None:
                held_var, held_cvar = second_var(held, known)
                reduces = var < held_var and cvar < held_cvar
            share = dict(zip(symbols, wanted.tolist(), strict=True))
            if var > 0.025:
                broken.add("value_at_risk")
            if max(share.values()) > 0.25 + 1e-12:
                broken.add("instrument_weight")
            if (
                sum(share[symbol] for symbol in equity & set(symbols)) > 0.75 + 1e-12
                or sum(share[symbol] for symbol in commodities & set(symbols)) > 0.30 + 1e-12
            ):
                broken.add("group_weight")
        missed = 0 if model_age is None else (model_age(session) - 1) // 63
        if missed > 1:
            broken.add("regime_model")
        warned = {"kill_switch"} if fall > 0.10 and not blocked else set[str]()
        if warned or missed == 1:
            result.warnings[session] = warned | ({"regime_model"} if missed == 1 else set())
        if broken == {"value_at_risk"} and reduces:
            result.reducing.append(session)
        elif broken:
            result.vetoes[session] = broken
            continue
        order = wanted
    return result


def test_a_second_calculation_gives_the_same_trips_vetoes_and_figures(
    report: EvaluationReport,
) -> None:
    panel, regimes = _history()
    prices = np.exp(panel.values.cumsum(axis=0))
    cash = np.expm1(panel.values[:, SYMBOLS.index("SHY")])

    def optimize(session: int, held: FloatArray | None) -> FloatArray:
        problem, _ = build_problem(_calibrate(panel, regimes, session), OPTIMIZED["regime"], None)
        return optimize_mean_variance(replace(problem, previous_weights=held)).weights

    def age(session: int) -> int:
        return session - max(refit for refit in REFITS if refit < session)

    second = {
        "regime": count_dollars(prices, SYMBOLS, DECISIONS, optimize, age, LOOKBACK),
        "equal_weight": count_dollars(prices, SYMBOLS, DECISIONS, _equal, None, LOOKBACK),
        "equal_weight_2008": count_dollars(prices, SYMBOLS, EARLY_DECISIONS, _equal, None, None),
    }
    assert list(report.replays) == list(second)
    for name, theirs in second.items():
        ours = report.replays[name]
        assert {
            item.day: {check.rule for check in item.failed if check.result == "breached"}
            for item in ours.with_outcome("vetoed")
        } == {_day(session): rules for session, rules in theirs.vetoes.items()}
        assert {
            item.day: warned
            for item in ours.judgements
            if (warned := {check.rule for check in item.failed if check.result == "warning"})
        } == {_day(session): rules for session, rules in theirs.warnings.items()}
        reducing = [item.day for item in ours.with_outcome("accepted_reducing_risk")]
        assert reducing == [_day(session) for session in theirs.reducing]
        assert ours.trips == tuple(
            ReplayedTrip(
                _day(tripped),
                pytest.approx(fall, rel=1e-9),
                None if reset is None else _day(reset),
            )
            for tripped, fall, reset in theirs.trips
        )
        decisions = DECISIONS if name != "equal_weight_2008" else EARLY_DECISIONS
        sessions = list(range(decisions[0] + 2, decisions[-1] + 23))
        worth = np.array(
            [theirs.dollars.get(day, 1_000_000.0) for day in (sessions[0] - 1, *sessions)]
        )
        turnover = np.array([theirs.replaced.get(day, 0.0) for day in sessions])
        expected = measure(worth[1:] / worth[:-1] - 1, cash[sessions], turnover, 0.001 * turnover)
        _assert_same(ours.measures["all"][WITH], expected)
    # The market is made so that the comparison covers every way to decide.
    rules = [broken for item in second.values() for broken in item.vetoes.values()]
    for expected_rules in ({"value_at_risk"}, {"kill_switch"}, {"value_at_risk", "kill_switch"}):
        assert expected_rules in rules
    assert any("regime_model" in broken for broken in second["regime"].vetoes.values())
    assert [{"kill_switch"}, {"regime_model"}] == list(second["regime"].warnings.values())[:2]
    assert second["regime"].reducing and 206 in second["equal_weight"].vetoes
    assert all(any(reset for _, _, reset in item.trips) for item in second.values())


def _equal(*_: object) -> FloatArray:
    return EQUAL


def _calibrate(panel: ReturnPanel, regimes: RegimeSource, session: int) -> CalibratedMarket:
    rows = slice(session + 1 - LOOKBACK, session + 1)
    window = ReturnPanel(
        panel.instrument_ids, panel.sessions[rows], panel.values[rows], panel.sessions[session]
    )
    return calibrate_panel(window, drift="zero", regimes=regimes)


def _assert_same(ours: Measures, theirs: Measures) -> None:
    assert asdict(ours) == pytest.approx(asdict(theirs), rel=1e-7)


def test_the_tested_losses_are_those_of_regime_without_the_engine(report: EvaluationReport) -> None:
    panel, regimes = _history()

    def optimize(session: int, held: FloatArray | None) -> FloatArray:
        problem, _ = build_problem(_calibrate(panel, regimes, session), OPTIMIZED["regime"], None)
        return optimize_mean_variance(replace(problem, previous_weights=held)).weights

    held = simulate(panel.values, DECISIONS, optimize)
    simple = np.expm1(panel.values)
    breaches = []
    for session in range(208, SESSIONS):
        weights = held.holdings(panel.values, session - 1)
        var, _ = second_var(weights, simple[session - LOOKBACK : session])
        if (loss := -float(simple[session] @ weights)) > var:
            breaches.append((_day(session), loss, var))
    assert (
        len(breaches)
        == report.test.breaches
        == report.coverage["99%"]["scaled_historical"].breaches
    )
    for ours, (day, loss, var) in zip(report.breaches, breaches, strict=True):
        assert (ours.day, ours.loss, ours.var) == (
            day,
            pytest.approx(loss, rel=1e-7),
            pytest.approx(var, rel=1e-7),
        )
    assert (report.test.forecasts, report.first_loss) == (273, _day(208))
    assert report.last_loss == report.replays["regime"].last_return == _day(480)
    without = report.replays["regime"].measures["all"][WITHOUT]
    assert without.total_return == pytest.approx(np.prod(1 + held.returns) - 1, rel=1e-7)
    assert without.turnover == pytest.approx(held.turnover.sum(), rel=1e-7)


def test_other_methods_use_the_optimizers_risk_estimate() -> None:
    """Session 260 is stressed, so regimes supply the covariance. Session 340 is calm."""

    panel, regimes = _history()
    closes, weights = [260, 340], np.zeros((SESSIONS, 6))
    weights[260], weights[340] = [0.25, 0.25, 0.2, 0.1, 0.1, 0.1], EQUAL
    forecasts = forecast_risk(closes, weights, lambda day: _calibrate(panel, regimes, day))
    assert set(forecasts) == {
        (level, method)
        for level in (0.99, 0.95)
        for method in ("scaled_historical", "historical", "parametric", "monte_carlo")
    }
    for row, close in enumerate(closes):
        calibrated = _calibrate(panel, regimes, close)
        assert isinstance(calibrated.regimes, RegimeCalibration)
        used = calibrated.regimes.parameters if close == 260 else calibrated.market.parameters
        covariance = np.expm1(horizon_covariance(used, 1))
        deviation = math.sqrt(weights[close] @ covariance @ weights[close])
        past = np.expm1(panel.values[close + 1 - LOOKBACK : close + 1])
        for level, quantile, size in ((0.99, 2.3263479, 2), (0.95, 1.6448536, 10)):
            found = {method: rows[row] for (at, method), rows in forecasts.items() if at == level}
            assert found["scaled_historical"] == pytest.approx(
                second_var(weights[close], past, level)
            )
            losses = np.sort(past @ weights[close])[:size] * -1
            assert found["historical"] == pytest.approx([losses[-1], losses.mean()])
            assert found["parametric"][0] == pytest.approx(quantile * deviation, rel=1e-6)
            assert found["monte_carlo"][0] == pytest.approx(quantile * deviation, rel=0.15)


def test_later_returns_change_nothing_earlier(report: EvaluationReport) -> None:
    """From session 312 on, everything is replaced. Decision 311 is the last that cannot know."""

    changed = _evaluate(_history(changed_from=312), losses=range(250, 330))
    last = _day(311)
    for name, ours in report.replays.items():
        theirs = changed.replays[name]
        for item, other in zip(ours.judgements, theirs.judgements, strict=True):
            assert item.day > last or item == other
        assert [replace(trip, reset=None) for trip in ours.trips if trip.day <= last] == [
            replace(trip, reset=None) for trip in theirs.trips if trip.day <= last
        ]
    known = [item for item in report.breaches if _day(250) <= item.day <= last]
    assert known == [item for item in changed.breaches if item.day <= last] and known
    assert report.replays["regime"] != changed.replays["regime"]


def test_a_repeated_run_is_identical(report: EvaluationReport) -> None:
    again = _evaluate(_history())
    assert again == report and again.to_json() == report.to_json()


def test_the_first_decision_needs_its_whole_history() -> None:
    panel, regimes = _history()
    with pytest.raises(ValueError, match="needs 208 returns"):
        evaluate(
            panel,
            regimes,
            symbols=SYMBOLS,
            decisions=[_day(206)],
            loss_days=[_day(208)],
            early_decisions=[_day(0)],
            lookback_sessions=208,
            refit_interval_sessions=63,
        )


def test_crises_are_measured_on_their_own_sessions(report: EvaluationReport) -> None:
    for name in ("regime", "equal_weight"):
        measures = report.replays[name].measures
        assert {period: item[WITH].sessions for period, item in measures.items()} == {
            "all": 273,
            "covid": 51,
            "rate_hikes": 50,
        }
        assert all(list(item) == [WITHOUT, WITH] for item in measures.values())
    early = report.replays["equal_weight_2008"]
    assert (early.first_return, early.last_return) == (_day(2), _day(358))
    assert list(early.measures) == ["all"] and early.measures["all"][WITH].sessions == 357
    assert {tuple(item.breaches_in) for item in report.coverage["95%"].values()} == {
        ("calm", "covid", "rate_hikes")
    }


def test_report_is_written_in_readable_units(report: EvaluationReport) -> None:
    text = report.to_markdown()
    test, deciding = report.test, report.coverage["99%"]["scaled_historical"]
    assert f"**{report.conclusion}.** {test.breaches} losses were above the deciding VaR" in text
    assert "VaR at 99%, 2.7 breaches expected:" in text and "VaR at 95%, 13.7 breaches" in text
    counts = " | ".join(str(count) for count in deciding.breaches_in.values())
    assert (
        f"| `scaled_historical` | {deciding.breaches} | {counts} | {deciding.most_in_cluster} "
        f"| {deciding.breach_loss:.2%} | {deciding.breach_cvar:.2%} |"
    ) in text
    result = report.replays["regime"]
    whole, crisis = result.measures["all"][WITH], result.measures["covid"][WITHOUT]
    # The whole time is given per year and a crisis in total.
    assert (
        f"| `all`, per year | with the engine | {whole.annual_return:.1%} | {whole.volatility:.1%} "
        f"| {whole.worst_drawdown:.1%} | {whole.turnover * 252 / 273:.0%} |"
    ) in text
    assert (
        f"| `covid` | without the engine | {crisis.total_return:.1%} | {crisis.volatility:.1%} "
        f"| {crisis.worst_drawdown:.1%} | {crisis.turnover:.0%} |"
    ) in text
    stored = json.loads(report.to_json())
    assert stored["test"]["breaches"] == test.breaches
    assert stored["replays"]["regime"]["trips"][0]["day"] == result.trips[0].day.isoformat()
    assert stored["coverage"]["95%"]["monte_carlo"]["breaches"] >= 0


def test_events_are_listed_in_the_order_they_happened(report: EvaluationReport) -> None:
    risky = LimitCheck("value_at_risk", "breached", 0.031, 0.025, "the VaR is 3.1%")
    warned = LimitCheck("kill_switch", "warning", 0.12, 0.15, "the drawdown is 12%")
    blocked = LimitCheck("kill_switch", "breached", 0.152, 0.15, "tripped on day 4")
    by_hand = replace(
        report.replays["regime"],
        judgements=(
            Judgement(date(2024, 1, 1), "accepted", ()),
            Judgement(date(2024, 1, 2), "accepted", (warned,)),
            Judgement(date(2024, 1, 3), "accepted_reducing_risk", (risky, warned)),
            Judgement(date(2024, 1, 4), "vetoed", (risky, blocked)),
        ),
        trips=(
            ReplayedTrip(date(2024, 1, 4), 0.152, date(2024, 1, 6)),
            ReplayedTrip(date(2024, 1, 9), 0.16, None),
        ),
    )
    text = replace(report, replays={"regime": by_hand}).to_markdown()
    assert "\n`regime`, 4 decisions, returns from 2024-07-27 to 2025-04-25:\n" in text
    assert text.splitlines()[-7:] == [
        "Vetoed: 1. Accepted above the VaR limit because they reduce risk: 1. "
        "Kill switch trips: 2.",
        "",
        "- 2024-01-02 accepted with a warning: the drawdown is 12%",
        "- 2024-01-03 accepted because it reduces risk: the VaR is 3.1%",
        "- 2024-01-04 tripped at a drawdown of 15.20%, reset on 2024-01-06",
        "- 2024-01-04 vetoed: the VaR is 3.1%; tripped on day 4",
        "- 2024-01-09 tripped at a drawdown of 16.00%, never reset",
    ]
