"""The strategies of the comparison, each in an account of its own that is kept in memory.

The account is Stage 8's, with the same engine code for orders, costs, limits and the kill switch.
Two things differ from Stage 8's evaluation, and both are what the run on the database does:

- **After a trip** the rule of ``harness/recovery.py`` stands in for a person. It also sells down a
  position that is above its limit.
- **After a recovery** the portfolio of the same close is not traded, but that of the next date.

What a strategy knows on a decision date is read from the database of the finished run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from sqlalchemy import Engine

from backtesting.harness.recovery import PERSON, shares_to_sell
from backtesting.harness.strategies import strategy_inputs
from config.settings import Settings
from execution_engine.contracts import Order, OrderState, content_key, utc_text
from execution_engine.evaluation import account as stage_8
from execution_engine.evaluation.account import AccountRun, Propose, trade_session
from execution_engine.evaluation.history import MarketHistory
from execution_engine.evaluation.rules import EngineRules, without_regimes
from execution_engine.scheduling.schedules import choose_algorithm
from portfolio_optimization.contracts import FloatArray, RegimeStatus
from portfolio_optimization.cvxpy_models import optimize_mean_variance
from portfolio_optimization.estimates import build_problem
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.strategies import OPTIMIZED, StrategyInputs
from portfolio_optimization.service import Strategy
from risk_engine.account import Exposure
from risk_engine.exposure import check_reduction

# The close of a decision date -> the forecast variance of a daily return of each instrument, or
# None without an approved forecast.
Forecast = Callable[[datetime], Mapping[int, float] | None]
# The strategies whose portfolios follow the regimes, so that the limits on regimes apply to them.
USE_REGIMES = tuple(name for name, item in OPTIMIZED.items() if item.regime_effect != "none")


@dataclass(frozen=True, eq=False)
class Known:
    """What the strategies know at the close of one decision date.

    ``regimes`` says, for each strategy of ``USE_REGIMES``, how regimes entered its portfolio.
    """

    inputs: StrategyInputs
    regimes: Mapping[str, RegimeStatus]


@dataclass(frozen=True, eq=False)
class StrategyRun:
    """``weights`` are the shares of each instrument in the whole account at every close, one row
    for each session of the history. The rest is cash. They are 0 outside of the run."""

    account: AccountRun
    weights: FloatArray


def read_known(engine: Engine, strategy: Strategy, forecast: Forecast, as_of: datetime) -> Known:
    """What the run stored by ``as_of``, turned into the problems of all strategies."""

    calibrated = strategy.calibrate(engine, as_of)
    return Known(
        strategy_inputs(calibrated, forecast(as_of)),
        {name: build_problem(calibrated, OPTIMIZED[name], None)[1] for name in USE_REGIMES},
    )


def follow(
    name: str,
    market: MarketHistory,
    known: Mapping[int, Known],
    *,
    end: int,
    settings: Settings,
    strategy: Strategy,
) -> StrategyRun:
    """Follow the strategy ``name`` from its first decision to the close of the session ``end``.

    ``known`` is by the session of the decision. Sessions are rows of the returns of ``market``.
    """

    def regimes(session: int) -> RegimeStatus:
        return known[session].regimes[name]

    first, risk = min(known), settings.risk_engine
    account = _Account(
        market,
        settings.execution_engine,
        EngineRules(
            market,
            risk,
            strategy.lookback_sessions,
            regimes if name in USE_REGIMES else without_regimes,
            strategy.regime_config.refit_interval_sessions,
        ),
        after_trip="hold",
        trade=trade_session,
        first=first,
        max_drawdown=risk.max_drawdown,
        recovery_after_sessions=settings.backtesting.recovery_after_sessions,
        sell_down_to=settings.backtesting.sell_down_to,
    )
    propose = _proposals(name, known)
    for session in range(first, end + 1):
        if session > first:
            account.settle(session)
        if session in known:
            account.decide(session, propose)
    measured = range(first + stage_6.EXECUTION_DELAY_SESSIONS + 1, end + 1)
    return StrategyRun(account.finish(measured), account.weights)


def _proposals(name: str, known: Mapping[int, Known]) -> Propose:
    def propose(session: int, held: FloatArray | None) -> FloatArray:
        inputs = known[session].inputs
        if name in inputs.targets:
            return inputs.targets[name]
        return optimize_mean_variance(replace(inputs.problems[name], previous_weights=held)).weights

    return propose


@dataclass
class _Account(stage_8.Account):
    """Stage 8's account, with the two differences that are described above."""

    rules: EngineRules
    sell_down_to: float = field(kw_only=True)
    weights: FloatArray = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.weights = np.zeros_like(self.market.panel.values)

    def settle(self, session: int) -> None:
        super().settle(session)
        held = self._held(session)
        if held is not None:
            self.weights[session] = held

    def decide(self, session: int, propose: Propose) -> None:
        """What the run does on a decision date, from the step ``account`` to ``orders``."""

        if any(item.order.purpose == "risk_reduction" for item in self._open()):
            raise RuntimeError(f"a sale is still open on {self.market.day(session)}")
        recovered = self._stand_in(session)
        held = self._held(session)
        target = propose(session, held)
        outcome, checks = self.rules.judge(session, target, held, self.switch)
        failed = tuple(check for check in checks if check.result != "passed")
        self.judgements.append(stage_8.Judgement(self.market.day(session), outcome, failed))
        # An open trip is a veto, so nothing is bought during a halt.
        if outcome != "vetoed" and not recovered:
            self._rebalance(session, target)

    def _stand_in(self, session: int) -> bool:
        """The rule after a trip, as in ``harness/recovery.py``. Whether trading goes on again."""

        if self.switch.trip is None:
            return False
        if session - self.tripped_at >= self.recovery_after_sessions:
            limit = self.rules.settings.max_weight
            sales = shares_to_sell(self._value(session), limit, self.sell_down_to)
            for item, quantity in sales.items():
                self._sell(session, item, quantity)
            if not sales:
                self._recover(session)
        return self.state.state == "active"

    def _sell(self, session: int, item: int, quantity: int) -> None:
        """Send one sale, unless it could raise the risk. Then the position stays."""

        stamp, account = self.market.panel.sessions[session], self._value(session)
        offered = {state.order.instrument_id: state.remaining for state in self._open()}
        findings = check_reduction(
            item,
            quantity,
            positions=account.books.positions,
            open_sales=offered,
            prices={held: float(price) for held, price in account.prices.items()},
            measure=lambda positions: self._exposure(session, positions),
        )
        if not all(finding.passed for finding in findings):
            return
        known = self.market.liquidity(session, self.settings.liquidity_sessions)[item]
        source = {"person": PERSON, "session": utc_text(stamp), "instrument_id": item}
        order = Order(
            instrument_id=item,
            side="sell",
            quantity=quantity,
            purpose="risk_reduction",
            algorithm=choose_algorithm(self.settings.algorithm, known),
            decided_at=stamp,
            decision_price=known.price,
            source_key=content_key(source),
        )
        self.broker.submit(order)
        self.open_orders[order.order_key] = OrderState(order)
        self.known[order.order_key] = known

    def _exposure(self, session: int, positions: Mapping[int, float]) -> Exposure:
        exposure = self.rules.exposure(session, positions)
        if exposure is None:
            raise ValueError("there are too few returns to measure the risk of a sale")
        return exposure

    def _open(self) -> Sequence[OrderState]:
        return [item for item in self.open_orders.values() if item.status == "open"]
