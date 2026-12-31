"""The risk engine's rules as the replays apply them, and the weights that ``ewma`` proposes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from execution_engine.evaluation import protocol
from execution_engine.evaluation.account import Propose
from execution_engine.evaluation.history import MarketHistory
from monte_carlo.calibration import calibrate_panel, estimate_ewma_parameters
from monte_carlo.contracts import FloatArray
from portfolio_optimization.contracts import PortfolioProblem, RegimeStatus
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import at_least_normal, build_problem, simple_covariance
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.strategies import OPTIMIZED
from risk_engine.account import Exposure
from risk_engine.contracts import DECIDING_METHOD, LimitCheck, Outcome, RiskMeasure, is_above
from risk_engine.exposure import dollar_exposure
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.limits import check_kill_switch, judge
from risk_engine.metrics import portfolio_returns, scaled_historical_measure
from risk_engine.recovery import TripNow, judge_recovery

_NO_REGIMES = RegimeStatus()
# Without regimes there is no model to refit, so no rule reads this.
_REFIT_INTERVAL = 63


@dataclass(frozen=True, eq=False)
class EngineRules:
    """Every limit of Stage 7, and the recovery of Stage 8. The strategies use no regimes."""

    market: MarketHistory

    def judge(
        self, session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
    ) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        decision = judge(
            self._by_symbol(target),
            proposed=(self._measure(session, target),),
            held=() if held is None else (self._measure(session, held),),
            switch=switch,
            regimes=_NO_REGIMES,
            data_changed=False,
            settings=protocol.RISK,
            refit_interval_sessions=_REFIT_INTERVAL,
        )
        return decision.outcome, decision.checks

    def exposure(self, session: int, positions: Mapping[int, float]) -> Exposure | None:
        if not positions:
            return Exposure(0.0, 0.0, 0.0)
        known = self.market.known_returns(session, stage_6.LOOKBACK_RETURNS)
        return None if known is None else dollar_exposure(positions, known, protocol.RISK)

    def may_recover(
        self, session: int, held: FloatArray | None, trip: Trip, drawdown: float
    ) -> bool:
        weights, measure = np.zeros(len(self.market.symbols)), RiskMeasure(DECIDING_METHOD, 1, 0, 0)
        if held is not None:
            weights, measure = held, self._measure(session, held)
        findings = judge_recovery(
            self._by_symbol(weights),
            measures=(measure,),
            trips=(TripNow(trip, drawdown),),
            regimes=_NO_REGIMES,
            state="halted",
            # They are compared after every session, and a difference ends the run.
            books_match=True,
            settings=protocol.RISK,
            refit_interval_sessions=_REFIT_INTERVAL,
        )
        return all(finding.met for finding in findings)

    def _by_symbol(self, weights: FloatArray) -> dict[str, float]:
        return dict(zip(self.market.symbols, weights.tolist(), strict=True))

    def _measure(self, session: int, weights: FloatArray) -> RiskMeasure:
        known = self.market.known_returns(session, stage_6.LOOKBACK_RETURNS)
        if known is None:
            raise ValueError(f"the VaR needs {stage_6.LOOKBACK_RETURNS} returns")
        return scaled_historical_measure(
            portfolio_returns(weights, known.values),
            protocol.RISK.confidence,
            decay=protocol.RISK.volatility_decay,
            start_sessions=protocol.RISK.volatility_start_sessions,
        )


@dataclass(frozen=True, eq=False)
class DrawdownRules(EngineRules):
    """All that can be judged in 2008, as in Stage 7: five years of earlier returns do not exist.

    A recovery therefore needs the drawdown back within its limit, unless nothing is held: then the
    VaR is known to be zero.
    """

    def judge(
        self, session: int, target: FloatArray, held: FloatArray | None, switch: KillSwitch
    ) -> tuple[Outcome, tuple[LimitCheck, ...]]:
        check = check_kill_switch(switch, protocol.RISK)
        return "vetoed" if check.result == "breached" else "accepted", (check,)

    def may_recover(
        self, session: int, held: FloatArray | None, trip: Trip, drawdown: float
    ) -> bool:
        if held is None:
            return super().may_recover(session, held, trip, drawdown)
        return not is_above(drawdown, protocol.RISK.max_drawdown)


def propose_equal_weight(count: int) -> Propose:
    return lambda session, held: np.full(count, 1.0 / count)


def propose_ewma(market: MarketHistory, decisions: Sequence[int]) -> Propose:
    """Stage 6's ``ewma``, solved from what the account really holds.

    Without regimes its problem is that of ``strategies.strategy_inputs``.
    """

    problems = {session: _ewma_problem(market, session) for session in decisions}

    def propose(session: int, held: FloatArray | None) -> FloatArray:
        if held is not None and math.fsum(held) > 1.0:
            held = held / math.fsum(held)
        return optimize_mean_variance(replace(problems[session], previous_weights=held)).weights

    return propose


def _ewma_problem(market: MarketHistory, session: int) -> PortfolioProblem:
    known = market.known_returns(session, stage_6.LOOKBACK_RETURNS)
    if known is None:
        raise ValueError(f"a decision needs {stage_6.LOOKBACK_RETURNS} returns behind it")
    calibrated = calibrate_panel(known, drift="zero", regimes=None)
    problem = build_problem(calibrated, OPTIMIZED["ewma"], None)[0]
    recent = estimate_ewma_parameters(known, stage_6.EWMA_DECAY).parameters
    covariance = simple_covariance(recent, stage_6.HOLDING_SESSIONS)
    return replace(problem, covariance=at_least_normal(covariance, problem.covariance))
