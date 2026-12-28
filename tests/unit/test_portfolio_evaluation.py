"""Stage 6 evaluation: trades, costs and measures by hand, every strategy, and no look-ahead."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from monte_carlo.calibration import (
    RegimeCalibration,
    RegimeSource,
    ReturnPanel,
    estimate_ewma_parameters,
    horizon_covariance,
)
from portfolio_optimization.contracts import (
    FloatArray,
    OptimizationError,
    PortfolioProblem,
    TargetPortfolio,
    drift_weights,
)
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.evaluation import protocol
from portfolio_optimization.evaluation import report as report_module
from portfolio_optimization.evaluation.measures import (
    Measures,
    SharpeTest,
    compare_sharpe_ratios,
    measure,
    sharpe_ratio,
)
from portfolio_optimization.evaluation.report import EvaluationReport, evaluate
from portfolio_optimization.evaluation.simulation import Simulation, simulate
from portfolio_optimization.evaluation.strategies import (
    OPTIMIZED,
    inverse_volatility_weights,
    strategy_inputs,
)
from tests.unit.test_monte_carlo_calibration import (
    FAMILY,
    _model,
    _probability_rows,
    _Reader,
    _stamp,
)
from tests.unit.test_portfolio_estimates import LASTING, _calibrate, _returns_and_probabilities

STRATEGIES = [*OPTIMIZED, "equal_weight", "inverse_volatility"]
DECISIONS = (206, 227, 248, 269, 290)
PERIOD = range(262, 278)  # Decision 269 is one of them, and it is traded in session 270.
Evaluated = tuple[EvaluationReport, dict[str, Simulation]]


# --- Trades and costs ----------------------------------------------------------------------------


def _two_trades(monkeypatch: pytest.MonkeyPatch) -> tuple[Simulation, FloatArray, list[object]]:
    """Decide in sessions 0 and 2, trade in 1 and 3, and hold the last portfolio two sessions."""

    monkeypatch.setattr(protocol, "HOLDING_SESSIONS", 2)
    returns = [[0.5, 0.5], [0.3, -0.3], [0.1, 0.0], [0.0, 0.2], [-0.5, 0.1], [1.0, 0.0], [9.0, 9.0]]
    values, seen = np.log1p(np.array(returns)), list[object]()

    def decide(session: int, holdings: FloatArray | None) -> FloatArray:
        seen.append((session, holdings))
        return np.array([0.5, 0.5] if holdings is None else [0.8, 0.2])

    return simulate(values, [0, 2], decide), values, seen


def test_returns_and_costs_match_dollars_counted_by_hand(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _, seen = _two_trades(monkeypatch)
    # Bought with $100: $50 of each. They become $55 and $50 in session 2, $55 and $60 in session 3.
    (first, nothing), (second, holdings) = seen  # type: ignore[misc]
    assert (first, nothing, second) == (0, None, 2)
    np.testing.assert_allclose(holdings, [55 / 105, 50 / 105], rtol=1e-12)
    # Then 80% of $115 is $92, so $37 change hands. That costs 0.05% to sell and 0.05% to buy.
    after_trade = 115 - 0.037
    halved = after_trade * (0.8 * 0.5 + 0.2 * 1.1)
    doubled = after_trade * (0.8 * 1.0 + 0.2 * 1.1)
    assert result.first_session == 2 and result.trades == (1, 3)
    np.testing.assert_allclose(
        result.returns,
        [105 / 100 - 1, after_trade / 105 - 1, halved / after_trade - 1, doubled / halved - 1],
        rtol=1e-12,
    )
    np.testing.assert_allclose(result.turnover, [0, 37 / 115, 0, 0], rtol=1e-12)
    np.testing.assert_allclose(result.cost, [0, 0.037 / 115, 0, 0], rtol=1e-12)
    np.testing.assert_array_equal(result.targets, [[0.5, 0.5], [0.8, 0.2]])


def test_holdings_after_each_close(monkeypatch: pytest.MonkeyPatch) -> None:
    result, values, _ = _two_trades(monkeypatch)
    for session, expected in (
        (1, [0.5, 0.5]),
        (2, [55 / 105, 50 / 105]),
        (3, [0.8, 0.2]),  # The second trade is done at this close.
        (4, [0.4 / 0.62, 0.22 / 0.62]),
    ):
        np.testing.assert_allclose(result.holdings(values, session), expected, rtol=1e-12)
    with pytest.raises(ValueError, match="before the first trade"):
        result.holdings(values, 0)


# --- Strategies ----------------------------------------------------------------------------------


def test_each_strategy_solves_the_problem_in_the_protocol() -> None:
    calibrated = _calibrate()  # Ends in stress, with a probability of 90%.
    inputs, returns = strategy_inputs(calibrated), calibrated.panel.values
    assert isinstance(calibrated.regimes, RegimeCalibration) and inputs.regimes_used
    daily = calibrated.market.parameters.covariance
    normal = np.expm1(21 * daily)
    regime = np.expm1(horizon_covariance(calibrated.regimes.parameters, 21))
    recent = np.expm1(21 * estimate_ewma_parameters(calibrated.panel, 0.97).parameters.covariance)
    implied = 5 * normal.mean(axis=1)
    historical = np.expm1(21 * (returns.mean(axis=0) + np.diag(daily) / 2))
    expected = {
        "regime": (implied, regime, 5.0),
        "ewma": (implied, recent, 5.0),
        "regime_risk_aversion": (implied, normal, 5.0 * 1.9),
        "minimum_variance": (np.zeros(5), normal, 5.0),
        "historical_returns": (historical, normal, 5.0),
    }
    assert list(inputs.problems) == list(expected)
    for name, (mean, covariance, risk_aversion) in expected.items():
        problem = inputs.problems[name]
        np.testing.assert_allclose(problem.expected_returns, mean, rtol=1e-10)
        np.testing.assert_allclose(problem.covariance, covariance, rtol=1e-10)
        assert problem.risk_aversion == pytest.approx(risk_aversion)
        assert (problem.max_weight, problem.cost_per_side) == (0.25, 0.0005)
        assert inputs.at_normal_risk(name) == (covariance is normal)
    np.testing.assert_array_equal(inputs.targets["equal_weight"], np.full(5, 0.2))
    np.testing.assert_array_equal(
        inputs.targets["inverse_volatility"],
        inverse_volatility_weights(np.sqrt(np.diag(inputs.normal_covariance)), 0.25),
    )


def test_calm_markets_leave_both_strategies_at_normal_risk() -> None:
    inputs = strategy_inputs(_calibrate(350))
    assert inputs.at_normal_risk("regime") and inputs.at_normal_risk("ewma")


@pytest.mark.parametrize(
    ("max_weight", "expected"),
    [
        (1.0, [100 / 190, 50 / 190, 20 / 190, 10 / 190, 10 / 190]),
        # One round: the other 60% are shared 50 : 20 : 10 : 10.
        (0.4, [0.4, 0.6 * 50 / 90, 0.6 * 20 / 90, 0.6 * 10 / 90, 0.6 * 10 / 90]),
        # Two rounds: the first excess pushes the second asset above the limit as well.
        (0.3, [0.3, 0.3, 0.2, 0.1, 0.1]),
        (0.2, [0.2, 0.2, 0.2, 0.2, 0.2]),
    ],
)
def test_inverse_volatility_shares_the_excess(max_weight: float, expected: list[float]) -> None:
    volatility = np.array([0.01, 0.02, 0.05, 0.1, 0.1])
    weights = inverse_volatility_weights(volatility, max_weight)
    np.testing.assert_allclose(weights, expected, rtol=1e-12)


# --- Measures and the test -----------------------------------------------------------------------


def test_measures_match_hand_computed_values() -> None:
    returns, cash = np.array([-0.2, 0.5, -0.5, 0.1]), np.array([0.01, 0.0, 0.02, 0.01])
    result = measure(returns, cash, np.array([0.0, 0.3, 0.0, 0.1]), np.array([0, 3e-4, 0, 1e-4]))
    # $1 becomes 0.8, 1.2, 0.6 and 0.66. The largest fall is from 1.2 to 0.6.
    assert result.sessions == 4
    assert result.total_return == pytest.approx(-0.34)
    assert result.annual_return == pytest.approx(0.66**63 - 1)
    assert result.volatility == pytest.approx(statistics.stdev(returns) * math.sqrt(252))
    excess = [-0.21, 0.5, -0.52, 0.09]
    expected = statistics.mean(excess) / statistics.stdev(excess) * math.sqrt(252)
    assert result.sharpe_ratio == pytest.approx(expected)
    assert result.worst_drawdown == pytest.approx(-0.5)
    assert (result.turnover, result.cost) == pytest.approx((0.4, 4e-4))
    # A loss on the first session is a fall from the starting value.
    nothing = np.zeros(2)
    assert measure(np.array([-0.1, 0.05]), nothing, nothing, nothing).worst_drawdown == (
        pytest.approx(-0.1)
    )


def _two_series(sessions: int = 100) -> tuple[FloatArray, FloatArray]:
    noise = np.random.default_rng(3).normal(0, 0.01, (sessions, 2))
    return 0.0004 + noise[:, 0], 0.0002 + 0.9 * noise[:, 0] + 0.3 * noise[:, 1]


def test_interval_matches_resampling_session_by_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "BOOTSTRAP_REPLICATIONS", 200)
    regime, ewma = _two_series()
    differences = []
    # Five blocks of 21 cover 100 sessions. A block that starts at session 90 ends at session 10.
    for starts in np.random.default_rng(0).integers(100, size=(200, 5)):
        drawn = [(start + step) % 100 for start in starts for step in range(21)]
        differences.append(sharpe_ratio(regime[drawn]) - sharpe_ratio(ewma[drawn]))
    result = compare_sharpe_ratios(regime, ewma)
    assert (result.low, result.high) == pytest.approx(np.percentile(differences, [2.5, 97.5]))
    assert result.difference == pytest.approx(sharpe_ratio(regime) - sharpe_ratio(ewma))
    assert result == compare_sharpe_ratios(regime, ewma)


def test_conclusion_follows_the_interval() -> None:
    regime, ewma = _two_series(1000)
    assert compare_sharpe_ratios(regime, regime) == SharpeTest(0.0, 0.0, 0.0)
    assert compare_sharpe_ratios(regime, regime).conclusion == "No clear difference"
    assert compare_sharpe_ratios(ewma + 0.01, ewma).conclusion == "Regimes helped"
    assert compare_sharpe_ratios(ewma, ewma + 0.01).conclusion == "Regimes hurt"
    assert SharpeTest(0.1, -0.01, 0.2).conclusion == "No clear difference"
    assert SharpeTest(-0.1, -0.2, 0.01).conclusion == "No clear difference"


# --- The whole evaluation, on made-up prices -----------------------------------------------------


def _day(session: int) -> date:
    return _stamp(session).date()


def _history(changed_from: int = 320, *, regimes: bool = True) -> tuple[ReturnPanel, RegimeSource]:
    """Five assets, calm and stressed in turn. From ``changed_from`` on, everything is different."""

    values, probabilities = _returns_and_probabilities(320)
    values[changed_from:] *= -3
    probabilities[changed_from:] = probabilities[changed_from:, ::-1]
    model = _model(transition=LASTING)
    rows = _probability_rows(probabilities, [model]) if regimes else []
    sessions = tuple(_stamp(session) for session in range(320))
    return (
        ReturnPanel((1, 2, 3, 4, 5), sessions, values, sessions[-1]),
        RegimeSource(_Reader(rows, [model]), FAMILY, "SPY", min_state_sessions=20),
    )


def _evaluate(history: tuple[ReturnPanel, RegimeSource]) -> Evaluated:
    return evaluate(
        *history,
        decisions=[_day(session) for session in DECISIONS],
        periods={"stress": (_day(PERIOD[0]), _day(PERIOD[-1]))},
        lookback_sessions=200,
        cash_column=0,
    )


@pytest.fixture(scope="module")
def evaluated() -> Evaluated:
    return _evaluate(_history())


def test_report_covers_every_strategy_date_and_period(evaluated: Evaluated) -> None:
    (panel, _), (report, simulations) = _history(), evaluated
    assert (report.first_decision, report.last_decision) == (_day(206), _day(290))
    # Traded in session 207, held from 208. The last portfolio is held from 292 to 312.
    assert (report.first_return, report.last_return) == (_day(208), _day(312))
    assert (report.decisions, report.regimes_unusable_dates) == (5, 0)
    assert list(simulations) == STRATEGIES
    assert {name: list(item) for name, item in report.measures.items()} == {
        "all": STRATEGIES,
        "stress": STRATEGIES,
    }

    cash = np.expm1(panel.values[208:313, 0])
    inside = slice(PERIOD[0] - 208, PERIOD[-1] - 208 + 1)
    for name, item in simulations.items():
        everything = (item.returns, cash, item.turnover, item.cost)
        assert report.measures["all"][name] == measure(*everything)
        assert report.measures["stress"][name] == measure(*(part[inside] for part in everything))
    excess = [simulations[name].returns - cash for name in ("regime", "ewma")]
    assert report.test == compare_sharpe_ratios(excess[0], excess[1])
    assert report.conclusion == report.test.conclusion
    assert report.correlation == pytest.approx(np.corrcoef(excess)[0, 1])

    # Session 269 is both a decision and in the period, and is solved once.
    solves = report.exit_test
    assert solves.solves == len(OPTIMIZED) * (len(DECISIONS) + len(PERIOD) - 1)
    assert solves.largest_sum_error < 1e-6
    assert 0 <= solves.smallest_weight and solves.largest_weight <= 0.25
    targets = np.concatenate([simulations[name].targets for name in OPTIMIZED])
    assert solves.largest_weight >= targets.max() > 0.2


def test_dates_at_normal_risk_are_counted(evaluated: Evaluated) -> None:
    """Sessions 200 to 249 are calm, the 50 before and after are stressed.

    Regimes notice at once: decisions 206, 227 and 248 are at normal risk. The EWMA is slower: 206
    is not at normal risk yet, and 269 still is.
    """

    report, _ = evaluated
    assert report.normal_risk_dates == {"regime": 3, "ewma": 3, "both": 2}


def test_later_data_changes_no_earlier_decision(evaluated: Evaluated) -> None:
    """Everything after the close of session 248, the third decision, is replaced."""

    _, simulations = evaluated
    _, changed = _evaluate(_history(changed_from=249))
    for name, item in simulations.items():
        np.testing.assert_array_equal(changed[name].targets[:3], item.targets[:3])
        np.testing.assert_array_equal(changed[name].returns[: 249 - 208], item.returns[: 249 - 208])
        later = np.abs(changed[name].targets[3:] - item.targets[3:]).max()
        assert (later > 1e-3) == (name != "equal_weight"), name


def test_missing_regimes_mean_normal_risk_and_are_counted() -> None:
    report, simulations = _evaluate(_history(regimes=False))
    assert report.regimes_unusable_dates == report.normal_risk_dates["regime"] == 5
    np.testing.assert_allclose(simulations["regime"].targets[0], 0.2, atol=1e-6)
    # Without regimes, both strategies that would use them solve the same problems.
    np.testing.assert_array_equal(
        simulations["regime"].targets, simulations["regime_risk_aversion"].targets
    )


def test_extra_sessions_are_solved_from_that_days_holdings(monkeypatch: pytest.MonkeyPatch) -> None:
    solved: list[PortfolioProblem] = []

    def record(problem: PortfolioProblem) -> TargetPortfolio:
        solved.append(problem)
        return optimize_mean_variance(problem)

    monkeypatch.setattr(report_module, "optimize_mean_variance", record)
    panel, regimes = _history()
    _, simulations = _evaluate((panel, regimes))
    targets = simulations["regime"].targets
    # The first strategy solves its five decisions, then the period's other sessions in order.
    extra = dict(zip([session for session in PERIOD if session != 269], solved[5:20], strict=True))
    for session, number, since in ((268, 2, 250), (270, 3, 271), (277, 3, 271)):
        expected = drift_weights(targets[number], panel.values[since : session + 1])
        np.testing.assert_array_equal(extra[session].previous_weights, expected)


def test_failed_solve_names_its_strategy_and_date(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter(range(100))

    def fail_later(problem: PortfolioProblem) -> TargetPortfolio:
        if next(calls) == 2:
            raise OptimizationError("the solver stopped")
        return optimize_mean_variance(problem)

    monkeypatch.setattr(report_module, "optimize_mean_variance", fail_later)
    with pytest.raises(OptimizationError, match=f"^regime on {_day(248)}: the solver stopped$"):
        _evaluate(_history())


def test_the_first_decision_needs_its_whole_history() -> None:
    panel, regimes = _history()
    with pytest.raises(ValueError, match="needs 208 returns"):
        evaluate(
            panel,
            regimes,
            decisions=[_day(206)],
            periods={},
            lookback_sessions=208,
            cash_column=0,
        )


def test_report_is_written_in_readable_units(evaluated: Evaluated) -> None:
    report, _ = evaluated
    two_years = Measures(
        sessions=504,
        total_return=0.21,
        annual_return=0.1,
        volatility=0.1234,
        sharpe_ratio=0.876,
        worst_drawdown=-0.25,
        turnover=0.8,
        cost=0.0008,
    )
    report = replace(
        report,
        test=SharpeTest(0.0123, -0.0456, 0.0789),
        measures={name: dict.fromkeys(STRATEGIES, two_years) for name in ("all", "stress")},
    )
    text = report.to_markdown()
    # The whole time is given per year and a period in total.
    assert text.count("| `ewma` | 10.0% | 12.3% | 0.88 | -25.0% | 40% | 0.040% |") == 1
    assert text.count("| `ewma` | 21.0% | 12.3% | 0.88 | -25.0% | 80% | 0.080% |") == 1
    assert "difference +0.012, 95% interval [-0.046, +0.079]" in text
    assert f"Exit test: {report.exit_test.solves} solves, all optimal." in text
    stored = json.loads(report.to_json())
    assert stored["first_decision"] == "2024-07-25"
    assert stored["measures"]["all"]["ewma"]["annual_return"] == 0.1
    assert stored["test"] == {"difference": 0.0123, "low": -0.0456, "high": 0.0789}
