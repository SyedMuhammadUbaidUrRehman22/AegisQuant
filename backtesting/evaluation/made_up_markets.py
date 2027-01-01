"""The test of the shuffle test: does it find a signal that matters, and only then?

It runs on made-up markets, in which the answer is known. They have the sessions and the decision
dates of the real test and the numbers in ``protocol``, and they go through the same code.

- **Returns.** The daily log returns are normally distributed. Each session belongs to one of two
  regimes, and a regime ends with the same probability on every session. Each market begins in the
  calm one.
- **Signal.** Someone knows all these numbers, but only sees the returns of the first stock. After
  each close, the signal is the probability of the volatile regime that follows from them.
- **Useless signal.** It comes from the first stock of another market, and says nothing about this
  one.
- **Cash** earns nothing, because the protocol names no interest.

The seeds were fixed before any result was known, and none of them was used in the study behind the
protocol.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import partial

import numpy as np
from numpy.typing import NDArray

from backtesting.evaluation import protocol
from backtesting.evaluation.shuffle import ShuffleResult, read_inputs, run_all, shuffle_signal
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.calibration import RegimeSource, ReturnPanel
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.measures import SESSIONS_PER_YEAR
from portfolio_optimization.evaluation.report import StoredRegimes
from regime_detection.hmm import GaussianHMM, filtered_proba
from regime_detection.persistence import ModelFamily, StoredRegimeModel

OWN_SIGNAL_SEEDS = range(9001, 9021)
OTHER_SIGNAL_SEEDS = range(9021, 9041)
# The markets from which those of ``OTHER_SIGNAL_SEEDS`` get their signals.
SIGNAL_SOURCE_SEEDS = range(9041, 9061)

_REGIMES = (protocol.CALM, protocol.VOLATILE)
_MODEL_KEY = "made-up"


@dataclass(frozen=True)
class CheckResult:
    """One result per market. A signal is found if it beats all of its shifted versions."""

    own_signal: tuple[ShuffleResult, ...]
    other_signal: tuple[ShuffleResult, ...]

    @property
    def found(self) -> int:
        return sum(result.mattered for result in self.own_signal)

    @property
    def found_by_chance(self) -> int:
        return sum(result.mattered for result in self.other_signal)

    @property
    def passed(self) -> bool:
        return (
            self.found >= protocol.FEWEST_FOUND
            and self.found_by_chance <= protocol.MOST_FOUND_BY_CHANCE
        )


def check_shuffle_test(*, workers: int = 1) -> CheckResult:
    """Run the shuffle test on all made-up markets. This takes minutes, see ``run_all``."""

    calendar = SessionCalendar(stage_6.CALENDAR_CODE)
    # The first session has no return.
    sessions = [calendar.bounds(day)[1] for day in stage_6.protocol_sessions(calendar)[1:]]
    shuffle = partial(_shuffle_market, sessions, stage_6.locked_rebalance_dates(calendar))
    own = [(seed, seed) for seed in OWN_SIGNAL_SEEDS]
    other = list(zip(OTHER_SIGNAL_SEEDS, SIGNAL_SOURCE_SEEDS, strict=True))
    results = run_all(shuffle, [*own, *other], workers)
    return CheckResult(tuple(results[: len(own)]), tuple(results[len(own) :]))


def _shuffle_market(
    sessions: Sequence[datetime], decisions: Sequence[date], seeds: tuple[int, int]
) -> ShuffleResult:
    panel, regimes = made_up_market(*seeds, sessions)
    inputs = read_inputs(
        panel,
        regimes,
        decisions=decisions,
        lookback_sessions=stage_6.LOOKBACK_RETURNS,
        cash_column=None,
    )
    return shuffle_signal(inputs, protocol.signal_shifts(protocol.SHIFTS_PER_MARKET))


def made_up_market(
    seed: int, signal_seed: int, sessions: Sequence[datetime]
) -> tuple[ReturnPanel, RegimeSource]:
    """The returns of one market, and regimes from the first stock of market ``signal_seed``."""

    _, values = draw_returns(seed, len(sessions))
    _, seen = draw_returns(signal_seed, len(sessions))
    known_since = sessions[0] - timedelta(days=1)
    model = StoredRegimeModel(
        model_key=_MODEL_KEY,
        trained_from=known_since,
        trained_through=known_since,
        data_hash=_MODEL_KEY,
        model=_true_model(),
        standardization_mean=np.zeros(1),
        standardization_std=np.ones(1),
    )
    rows = [
        {
            "bar_end_at": session,
            "state": state,
            "probability": float(probability),
            "model_key": model.model_key,
            "trained_through": model.trained_through,
        }
        for session, probabilities in zip(sessions, known_signal(seen[:, 0]), strict=True)
        for state, probability in enumerate(probabilities)
    ]
    ids = tuple(range(1, values.shape[1] + 1))
    family = ModelFamily(_MODEL_KEY, 1, _MODEL_KEY, ids[0])
    return (
        ReturnPanel(ids, tuple(sessions), values, sessions[-1]),
        RegimeSource(StoredRegimes(rows, [model]), family, "stock 1"),
    )


def draw_returns(seed: int, sessions: int) -> tuple[NDArray[np.int64], FloatArray]:
    """The regime of each session (1 is the volatile one), and the log returns, stocks first."""

    random = np.random.default_rng(seed)
    ends = random.random(sessions)
    states = np.zeros(sessions, dtype=np.int64)
    for session in range(1, sessions):
        before = states[session - 1]
        over = ends[session] < 1.0 / _REGIMES[before].average_sessions
        states[session] = 1 - before if over else before
    noise = random.standard_normal((sessions, protocol.STOCKS + protocol.BONDS))
    of_regime = [
        _daily_mean(regime) + noise @ np.linalg.cholesky(_daily_covariance(regime)).T
        for regime in _REGIMES
    ]
    return states, np.where(states[:, None] == 0, *of_regime)


def known_signal(returns: FloatArray) -> FloatArray:
    """Probabilities of both regimes after each close, from one stock's returns up to then."""

    return filtered_proba(_true_model(), returns[:, None])


def _true_model() -> GaussianHMM:
    """The numbers of the market, as a regime model of the first stock's returns."""

    calm, volatile = (1.0 / regime.average_sessions for regime in _REGIMES)
    return GaussianHMM(
        startprob=np.array([1.0, 0.0]),
        transmat=np.array([[1.0 - calm, calm], [volatile, 1.0 - volatile]]),
        means=np.array([[_daily_mean(regime)[0]] for regime in _REGIMES]),
        variances=np.array([[_daily_covariance(regime)[0, 0]] for regime in _REGIMES]),
        log_likelihood=0.0,
        n_iter=0,
        converged=True,
        n_observations=0,
    )


def _daily_mean(regime: protocol.MadeUpRegime) -> FloatArray:
    means = [regime.stock_return] * protocol.STOCKS + [regime.bond_return] * protocol.BONDS
    return np.array(means) / SESSIONS_PER_YEAR


def _daily_covariance(regime: protocol.MadeUpRegime) -> FloatArray:
    stock = np.arange(protocol.STOCKS + protocol.BONDS) < protocol.STOCKS
    volatility = np.where(stock, regime.stock_volatility, regime.bond_volatility)
    correlations = np.where(
        stock[:, None] != stock,
        regime.correlation_between,
        np.where(stock, regime.correlation_of_stocks, regime.correlation_of_bonds),
    )
    np.fill_diagonal(correlations, 1.0)
    return np.asarray(
        np.outer(volatility, volatility) * correlations / SESSIONS_PER_YEAR, dtype=np.float64
    )
