"""The shuffle test: does it matter on which days the regime signal shows high risk?

``regime`` runs once with its real signal and once for every shift. In a shifted run, each decision
gets the probability of the volatile regime from a fixed number of sessions later. After the last
session comes the first again. If the days matter, hardly any shifted run does as well as the real
one.

Only that probability is exchanged. The model of the date, its transition matrix and the covariances
of its regimes stay, and so does everything else that Stage 6 does: each run goes through its
``build_problem``, its optimizer and its ``simulate``. Every portfolio is traded, without a kill
switch.

Regimes can be unusable on a session, and Stage 6 then uses normal risk. In a shifted run:

- A decision whose own regimes are unusable stays at normal risk. There is nothing to put another
  probability into.
- A decision that gets the signal of a session without usable regimes uses normal risk too, because
  that is what was known on that session.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, date
from functools import partial

import numpy as np

from backtesting.evaluation import protocol
from monte_carlo.calibration import (
    CalibratedMarket,
    RegimeCalibration,
    RegimeSource,
    RegimeUnavailable,
    ReturnPanel,
    calibrate_panel,
)
from monte_carlo.contracts import RegimeParameters
from portfolio_optimization.contracts import FloatArray, OptimizationError, PortfolioProblem
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import measure
from portfolio_optimization.evaluation.simulation import simulate
from portfolio_optimization.evaluation.strategies import OPTIMIZED

_NO_SIGNAL = RegimeUnavailable("no_history", "the other session had no usable regimes")


@dataclass(frozen=True, eq=False)
class ShuffleInputs:
    """What ``regime`` needs for all of its decisions, whatever the shift.

    ``values`` are the daily log returns, ``cash`` the simple daily returns of cash, and
    ``decisions`` the rows of ``values`` at whose close is decided. ``calibrated`` has the risk
    estimate of each decision. ``signal`` has one row per session from the first decision to the
    last: the probabilities of the calm and of the volatile regime as known at that close, or NaN
    if the regimes were unusable.
    """

    values: FloatArray
    cash: FloatArray
    decisions: tuple[int, ...]
    calibrated: tuple[CalibratedMarket, ...]
    signal: FloatArray


@dataclass(frozen=True)
class ShiftedRun:
    """``regime`` with its signal from ``shift`` sessions later; 0 is the real run.

    The Sharpe ratio and the volatility are after costs and per year. ``risk_error`` is the mean
    squared error of the logarithm of equal weight's volatility over each holding period.
    """

    shift: int
    sharpe_ratio: float
    volatility: float
    risk_error: float


@dataclass(frozen=True)
class ShuffleResult:
    """The real run and the shifted ones. Only the Sharpe ratio decides."""

    real: ShiftedRun
    shifted: tuple[ShiftedRun, ...]
    sessions_without_signal: int

    @property
    def as_good(self) -> dict[str, int]:
        """How many shifted runs do at least as well as the real one, by each measure."""

        real, shifted = self.real, self.shifted
        return {
            "sharpe_ratio": sum(run.sharpe_ratio >= real.sharpe_ratio for run in shifted),
            "volatility": sum(run.volatility <= real.volatility for run in shifted),
            "risk_error": sum(run.risk_error <= real.risk_error for run in shifted),
        }

    @property
    def p_value(self) -> float:
        return (1 + self.as_good["sharpe_ratio"]) / (1 + len(self.shifted))

    @property
    def mattered(self) -> bool:
        return self.p_value <= protocol.SIGNIFICANCE

    @property
    def conclusion(self) -> str:
        if self.mattered:
            return "The days of the signal mattered"
        return "No sign that the days of the signal mattered"


def read_inputs(
    panel: ReturnPanel,
    regimes: RegimeSource,
    *,
    decisions: Sequence[date],
    lookback_sessions: int,
    cash_column: int | None,
) -> ShuffleInputs:
    """Estimate risk at every close from the first decision to the last, as Stage 6 does.

    The signal of a session is what ``regime`` would have known if it had decided on that day.
    Without a ``cash_column``, cash earns nothing.
    """

    days = [stamp.astimezone(UTC).date() for stamp in panel.sessions]
    decided = tuple(days.index(day) for day in decisions)
    first, last = decided[0], decided[-1]
    if first + 1 < lookback_sessions:
        raise ValueError(f"the first decision needs {lookback_sessions} returns behind it")
    calibrated = []
    signal = np.full((last - first + 1, 2), np.nan)
    for session in range(first, last + 1):
        known = slice(session + 1 - lookback_sessions, session + 1)
        window = ReturnPanel(
            panel.instrument_ids,
            panel.sessions[known],
            panel.values[known],
            panel.sessions[session],
        )
        estimate = calibrate_panel(window, drift="zero", regimes=regimes)
        if isinstance(estimate.regimes, RegimeCalibration):
            parameters = estimate.regimes.parameters
            signal[session - first] = parameters.initial[_calm_and_volatile(parameters)]
        if session in decided:
            calibrated.append(estimate)
    cash = np.zeros(len(days)) if cash_column is None else np.expm1(panel.values[:, cash_column])
    return ShuffleInputs(panel.values, cash, decided, tuple(calibrated), signal)


def shuffle_signal(
    inputs: ShuffleInputs, shifts: Sequence[int], *, workers: int = 1
) -> ShuffleResult:
    """Run ``regime`` with its real signal and with every one of ``shifts``."""

    sessions, closest = len(inputs.signal), protocol.CLOSEST_SHIFT
    if not all(closest <= shift <= sessions - closest for shift in shifts):
        raise ValueError(f"a shift is less than {closest} sessions away from the real signal")
    # The real run is made in the same way as the others, so that equal results are exactly equal.
    real, *shifted = run_all(partial(run_shift, inputs), (0, *shifts), workers)
    without_signal = int(np.isnan(inputs.signal[:, 0]).sum())
    return ShuffleResult(real, tuple(shifted), without_signal)


def run_shift(inputs: ShuffleInputs, shift: int) -> ShiftedRun:
    """Stage 6's ``regime``, with the signal from ``shift`` sessions later."""

    problems = {
        session: _problem(inputs, number, shift) for number, session in enumerate(inputs.decisions)
    }

    def decide(session: int, holdings: FloatArray | None) -> FloatArray:
        try:
            problem = replace(problems[session], previous_weights=holdings)
            return optimize_mean_variance(problem).weights
        except OptimizationError as error:
            raise OptimizationError(f"shift {shift}, session {session}: {error}") from error

    result = simulate(inputs.values, inputs.decisions, decide)
    held = slice(result.first_session, result.first_session + len(result.returns))
    measures = measure(result.returns, inputs.cash[held], result.turnover, result.cost)
    errors = [
        _log_volatility_error(problem.covariance, inputs.values, session)
        for session, problem in problems.items()
    ]
    return ShiftedRun(
        shift, measures.sharpe_ratio, measures.volatility, float(np.mean(np.square(errors)))
    )


def run_all[Item, Result](
    function: Callable[[Item], Result], items: Sequence[Item], workers: int
) -> list[Result]:
    """``function`` of every item, in order, on ``workers`` processes.

    Set ``OPENBLAS_NUM_THREADS=1`` before Python starts. Otherwise every process uses all cores.
    """

    if workers == 1:
        return [function(item) for item in items]
    with ProcessPoolExecutor(workers) as pool:
        # Every chunk carries a copy of ``function`` and its data, so there are not too many.
        chunk = max(1, len(items) // (20 * workers))
        return list(pool.map(function, items, chunksize=chunk))


def _problem(inputs: ShuffleInputs, number: int, shift: int) -> PortfolioProblem:
    """Stage 6's problem for one decision, still without current holdings."""

    calibrated = inputs.calibrated[number]
    if isinstance(calibrated.regimes, RegimeCalibration):
        own = inputs.decisions[number] - inputs.decisions[0]
        signal = inputs.signal[(own + shift) % len(inputs.signal)]
        calibrated = replace(calibrated, regimes=_with_signal(calibrated.regimes, signal))
    return build_problem(calibrated, OPTIMIZED["regime"], None)[0]


def _with_signal(
    regimes: RegimeCalibration, signal: FloatArray
) -> RegimeCalibration | RegimeUnavailable:
    """The same regimes with other probabilities for the last session."""

    if np.isnan(signal[0]):
        return _NO_SIGNAL
    initial = np.empty(2)
    initial[_calm_and_volatile(regimes.parameters)] = signal
    return replace(regimes, parameters=replace(regimes.parameters, initial=initial))


def _calm_and_volatile(parameters: RegimeParameters) -> list[int]:
    """The states of both regimes. Equal weight is most volatile in the volatile one."""

    if len(parameters.regimes) != 2:
        raise ValueError("the shuffle test needs exactly two regimes")
    volatile = int(np.argmax([item.covariance.sum() for item in parameters.regimes]))
    return [1 - volatile, volatile]


def _log_volatility_error(covariance: FloatArray, values: FloatArray, session: int) -> float:
    """Logarithm of equal weight's volatility over the holding period, minus what was expected.

    What happened is the root of the sum of its squared daily returns. What was expected follows
    from ``covariance``, whose average entry is the variance of equal weight.
    """

    start = session + stage_6.EXECUTION_DELAY_SESSIONS + 1
    daily = np.expm1(values[start : start + stage_6.HOLDING_SESSIONS]).mean(axis=1)
    return float(np.log(np.sum(daily**2)) - np.log(covariance.mean())) / 2.0
