"""The shuffle test: without a shift it is Stage 6, and a shift moves nothing but the signal."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from backtesting.evaluation import protocol, shuffle
from backtesting.evaluation.shuffle import (
    ShiftedRun,
    ShuffleInputs,
    ShuffleResult,
    read_inputs,
    run_shift,
    shuffle_signal,
)
from monte_carlo.calibration import (
    RegimeCalibration,
    RegimeSource,
    ReturnPanel,
    calibrate_panel,
    horizon_covariance,
)
from monte_carlo.contracts import RegimeParameters
from portfolio_optimization.contracts import (
    FloatArray,
    OptimizationError,
    PortfolioProblem,
    TargetPortfolio,
)
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.evaluation.report import evaluate
from portfolio_optimization.evaluation.simulation import Decide, Simulation, simulate
from tests.unit.test_monte_carlo_calibration import (
    CALM_FIRST,
    FAMILY,
    _model,
    _probability_rows,
    _Reader,
    _stamp,
)
from tests.unit.test_portfolio_estimates import LASTING, _returns_and_probabilities

SESSIONS, LOOKBACK = 320, 200
DECISIONS = (206, 227, 248, 269, 290)
FIRST, CIRCLE = 206, 85  # The signal covers sessions 206 to 290.
SHIFTS = (7, 30, 64)
History = tuple[ReturnPanel, RegimeSource]


def _probabilities() -> FloatArray:
    """Of the volatile regime, different on every session: about 20% in calm and 80% in stress."""

    _, blocks = _returns_and_probabilities(SESSIONS)
    noise = np.random.default_rng(5).uniform(-0.15, 0.15, SESSIONS)
    return np.where(blocks[:, 1] > 0.5, 0.8, 0.2) + noise


def _history(
    volatile: FloatArray | None = None, *, enough: float = 20.0, second_model: bool = False
) -> History:
    """Five assets. The ``second_model`` takes over in session 240 and names the states reversed."""

    values, _ = _returns_and_probabilities(SESSIONS)
    volatile = _probabilities() if volatile is None else volatile
    probabilities = np.column_stack([1.0 - volatile, volatile])
    models = [_model(transition=LASTING)]
    rows = _probability_rows(probabilities, models)
    if second_model:
        models.append(_model("b", means=CALM_FIRST[::-1], transition=LASTING[::-1, ::-1]))
        for row in rows:
            if row["bar_end_at"] >= _stamp(240):
                row["state"], row["model_key"] = 1 - row["state"], "b"
    sessions = tuple(_stamp(session) for session in range(SESSIONS))
    return (
        ReturnPanel((1, 2, 3, 4, 5), sessions, values, sessions[-1]),
        RegimeSource(_Reader(rows, models), FAMILY, "SPY", min_state_sessions=enough),
    )


def _history_with_a_gap() -> History:
    """The regimes are unusable on sessions 219 to 249, so on decisions 227 and 248.

    Of the last 200 sessions, at least 88.3 must have been volatile. It is 88 from session 219 on,
    when the first 20 are out of sight, until the next stress begins in session 250.
    """

    volatile = np.where(_probabilities() > 0.5, 0.8, 0.2)
    volatile[:20], volatile[50:70] = 0.8, 0.2
    return _history(volatile, enough=88.3)


def _days() -> list[date]:
    return [_stamp(session).date() for session in DECISIONS]


def _inputs(history: History) -> ShuffleInputs:
    return read_inputs(*history, decisions=_days(), lookback_sessions=LOOKBACK, cash_column=0)


@pytest.fixture(autouse=True)
def _short_circle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(protocol, "CLOSEST_SHIFT", 5)


@pytest.fixture
def solved(monkeypatch: pytest.MonkeyPatch) -> list[PortfolioProblem]:
    """Every problem that the optimizer gets, in order."""

    problems: list[PortfolioProblem] = []

    def record(problem: PortfolioProblem) -> TargetPortfolio:
        problems.append(problem)
        return optimize_mean_variance(problem)

    monkeypatch.setattr(shuffle, "optimize_mean_variance", record)
    return problems


# --- The real signal -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "history",
    [
        pytest.param(_history(), id="usable"),
        pytest.param(_history_with_a_gap(), id="unusable on two dates"),
        pytest.param(_history(second_model=True), id="states renamed"),
    ],
)
def test_without_a_shift_it_is_exactly_stage_6(
    history: History, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Simulation] = []

    def record(values: FloatArray, decisions: tuple[int, ...], decide: Decide) -> Simulation:
        made.append(simulate(values, decisions, decide))
        return made[-1]

    monkeypatch.setattr(shuffle, "simulate", record)
    run = run_shift(_inputs(history), 0)
    report, simulations = evaluate(
        *history, decisions=_days(), periods={}, lookback_sessions=LOOKBACK, cash_column=0
    )
    expected, (actual,) = simulations["regime"], made
    for name in ("targets", "returns", "turnover", "cost"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
    measures = report.measures["all"]["regime"]
    assert (run.sharpe_ratio, run.volatility) == (measures.sharpe_ratio, measures.volatility)
    # The comparison would prove little if regimes had no effect here.
    assert np.abs(expected.targets - simulations["ewma"].targets).max() > 0.01


def test_the_signal_is_the_probability_at_each_close() -> None:
    for second_model in (False, True):
        signal = _inputs(_history(second_model=second_model)).signal
        volatile = _probabilities()[FIRST : FIRST + CIRCLE]
        np.testing.assert_array_equal(signal, np.column_stack([1.0 - volatile, volatile]))


# --- The shifted signal --------------------------------------------------------------------------


def _expected_covariances(history: History, shift: int) -> list[FloatArray]:
    """By the definition in the protocol, from the made-up probabilities themselves."""

    panel, regimes = history
    volatile, expected = _probabilities(), []
    for session in DECISIONS:
        known = slice(session + 1 - LOOKBACK, session + 1)
        window = ReturnPanel(
            panel.instrument_ids, panel.sessions[known], panel.values[known], _stamp(session)
        )
        estimate = calibrate_panel(window, drift="zero", regimes=regimes)
        normal = np.expm1(21 * estimate.market.parameters.covariance)
        other = session + shift
        if other > DECISIONS[-1]:
            other -= CIRCLE
        assert isinstance(estimate.regimes, RegimeCalibration)
        parameters = RegimeParameters(
            initial=np.array([1.0 - volatile[other], volatile[other]]),
            transition=LASTING,
            regimes=estimate.regimes.parameters.regimes,
        )
        current = np.expm1(horizon_covariance(parameters, 21))
        expected.append(current if current.sum() > normal.sum() else normal)
    return expected


@pytest.mark.parametrize("shift", SHIFTS)
def test_a_shift_exchanges_only_the_probability(shift: int, solved: list[PortfolioProblem]) -> None:
    history = _history()
    inputs = _inputs(history)
    run_shift(inputs, 0)
    run_shift(inputs, shift)
    real, shifted = solved[:5], solved[5:]
    expected = _expected_covariances(history, shift)
    for problem, same, covariance in zip(shifted, real, expected, strict=True):
        np.testing.assert_allclose(problem.covariance, covariance, rtol=1e-10)
        np.testing.assert_array_equal(problem.expected_returns, same.expected_returns)
        assert problem.risk_aversion == same.risk_aversion == 5.0
    # A day more, a day less or the other direction would be noticed.
    for wrong in (shift + 1, shift - 1, CIRCLE - shift):
        other = _expected_covariances(history, wrong)
        assert not all(np.allclose(a, b, rtol=1e-6) for a, b in zip(other, expected, strict=True))


def test_names_of_the_states_do_not_matter() -> None:
    one, two = (_inputs(_history(second_model=second)) for second in (False, True))
    for shift in SHIFTS:
        first, second = run_shift(one, shift), run_shift(two, shift)
        assert first.sharpe_ratio == pytest.approx(second.sharpe_ratio, rel=1e-5)
        assert first.volatility == pytest.approx(second.volatility, rel=1e-5)
        assert first.risk_error == pytest.approx(second.risk_error, rel=1e-5)


def test_unusable_regimes_mean_normal_risk(solved: list[PortfolioProblem]) -> None:
    """On the date itself, and on the session that the signal comes from."""

    inputs = _inputs(_history_with_a_gap())
    unusable = np.flatnonzero(np.isnan(inputs.signal[:, 0]))
    assert list(unusable + FIRST) == list(range(219, 250))
    normal = [np.expm1(21 * item.market.parameters.covariance) for item in inputs.calibrated]

    def more_risk_than_normal(shift: int) -> list[bool]:
        solved.clear()
        run_shift(inputs, shift)
        return [
            not np.allclose(problem.covariance, covariance, rtol=1e-10)
            for problem, covariance in zip(solved, normal, strict=True)
        ]

    # Decisions 269 and 290 are in stress.
    assert more_risk_than_normal(0) == [False, False, False, True, True]
    # The signals come from sessions 231, 252, 273, 209 and 230. Stress of 252 and 273 meets two
    # decisions without regimes, 209 is calm, and 230 has no signal for decision 290.
    assert more_risk_than_normal(25) == [False, False, False, False, False]
    # They come from sessions 270, 206, 227, 248 and 269. The first and the last are in stress.
    assert more_risk_than_normal(64) == [True, False, False, False, True]
    assert shuffle_signal(inputs, SHIFTS).sessions_without_signal == 31


# --- Measures and the conclusion -----------------------------------------------------------------


def test_the_risk_error_matches_a_calculation_by_hand(solved: list[PortfolioProblem]) -> None:
    inputs = _inputs(_history())
    run = run_shift(inputs, 0)
    squares = []
    for session, problem in zip(DECISIONS, solved, strict=True):
        # Traded at the next close, held for the 21 sessions after it.
        held = range(session + 2, session + 23)
        happened = math.sqrt(
            sum((sum(math.expm1(r) for r in inputs.values[day]) / 5) ** 2 for day in held)
        )
        equal = np.full(5, 0.2)
        expected = math.sqrt(equal @ problem.covariance @ equal)
        squares.append((math.log(happened) - math.log(expected)) ** 2)
    assert run.risk_error == pytest.approx(sum(squares) / 5, rel=1e-10)


def _result(sharpe_ratios: list[float]) -> ShuffleResult:
    real, *shifted = (ShiftedRun(0, ratio, 0.1, 0.2) for ratio in sharpe_ratios)
    return ShuffleResult(real, tuple(shifted), 0)


def test_equally_good_counts_as_at_least_as_good() -> None:
    real = ShiftedRun(0, sharpe_ratio=0.5, volatility=0.10, risk_error=0.20)
    shifted = (
        replace(real, shift=1),
        ShiftedRun(2, sharpe_ratio=0.6, volatility=0.09, risk_error=0.21),
        ShiftedRun(3, sharpe_ratio=0.4, volatility=0.11, risk_error=0.19),
        ShiftedRun(4, sharpe_ratio=0.3, volatility=0.12, risk_error=0.18),
    )
    result = ShuffleResult(real, shifted, 0)
    assert result.as_good == {"sharpe_ratio": 2, "volatility": 2, "risk_error": 3}
    assert result.p_value == 3 / 5


@pytest.mark.parametrize(
    ("shifts", "most"), [(protocol.SHIFTS, protocol.MOST_AS_GOOD), (protocol.SHIFTS_PER_MARKET, 0)]
)
def test_the_conclusion_changes_after_the_locked_number(shifts: int, most: int) -> None:
    enough = _result([0.5] + [0.5] * most + [0.4] * (shifts - most))
    assert enough.as_good["sharpe_ratio"] == most
    assert enough.mattered and enough.conclusion == "The days of the signal mattered"
    too_many = _result([0.5] + [0.5] * (most + 1) + [0.4] * (shifts - most - 1))
    assert not too_many.mattered
    assert too_many.conclusion == "No sign that the days of the signal mattered"


def test_a_signal_that_never_changes_finds_nothing() -> None:
    result = shuffle_signal(_inputs(_history(np.full(SESSIONS, 0.6))), SHIFTS)
    assert result.as_good == {"sharpe_ratio": 3, "volatility": 3, "risk_error": 3}
    assert result.p_value == 1.0


# --- All runs together ---------------------------------------------------------------------------


def test_processes_change_nothing() -> None:
    inputs = _inputs(_history())
    result = shuffle_signal(inputs, SHIFTS)
    assert result == shuffle_signal(inputs, SHIFTS, workers=2)
    assert result.real == run_shift(inputs, 0)
    assert result.shifted == tuple(run_shift(inputs, shift) for shift in SHIFTS)
    assert len({run.sharpe_ratio for run in (result.real, *result.shifted)}) == 4


def test_shifts_close_to_the_real_signal_are_refused() -> None:
    inputs = _inputs(_history())
    for shift in (0, 4, CIRCLE - 4, CIRCLE):
        with pytest.raises(ValueError, match="less than 5 sessions away"):
            shuffle_signal(inputs, [30, shift])


def test_a_failed_solve_names_its_shift_and_session(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs, calls = _inputs(_history()), iter(range(100))

    def fail_later(problem: PortfolioProblem) -> TargetPortfolio:
        if next(calls) == 7:
            raise OptimizationError("the solver stopped")
        return optimize_mean_variance(problem)

    monkeypatch.setattr(shuffle, "optimize_mean_variance", fail_later)
    with pytest.raises(OptimizationError, match=r"^shift 7, session 248: the solver stopped$"):
        shuffle_signal(inputs, SHIFTS)


def test_the_first_decision_needs_its_whole_history() -> None:
    with pytest.raises(ValueError, match="needs 208 returns"):
        read_inputs(*_history(), decisions=_days(), lookback_sessions=208, cash_column=0)


def test_only_two_regimes_can_be_shifted() -> None:
    parameters = _inputs(_history()).calibrated[0].regimes
    assert isinstance(parameters, RegimeCalibration)
    one = replace(
        parameters.parameters,
        initial=np.ones(1),
        transition=np.ones((1, 1)),
        regimes=parameters.parameters.regimes[:1],
    )
    with pytest.raises(ValueError, match="exactly two regimes"):
        shuffle._calm_and_volatile(one)
