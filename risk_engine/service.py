"""Judge a stored Stage 6 portfolio, and follow what the strategy holds for the kill switch."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import Engine

from config.settings import RiskEngineSettings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.persistence import FeatureRepository
from monte_carlo.calibration import (
    RETURN_FEATURE,
    CalibratedMarket,
    ReturnPanel,
    build_return_panel,
    hash_inputs,
)
from monte_carlo.contracts import (
    FloatArray,
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.simulators import simulate_gbm, simulate_regime_switching
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.contracts import one_way_turnover, trading_cost
from portfolio_optimization.estimates import simple_covariance
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.service import Strategy, accepted_portfolios, current_holdings
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.contracts import RiskMeasure
from risk_engine.kill_switch import KillSwitch
from risk_engine.limits import judge
from risk_engine.metrics import (
    historical_measure,
    monte_carlo_measure,
    parametric_measure,
    portfolio_returns,
    scaled_historical_measure,
)
from risk_engine.persistence import RiskRepository

ENGINE_VERSION = 1
logger = logging.getLogger(__name__)


class NotAcceptedError(Exception):
    """The portfolio was vetoed or has not been judged, so it must not be executed."""


@dataclass(frozen=True)
class RiskCheck:
    """A portfolio and its stored decision. ``created`` is False if it had already been judged."""

    portfolio: PortfolioRecord
    record: DecisionRecord
    created: bool


def require_accepted(engine: Engine, portfolio_key: str) -> None:
    """Raise ``NotAcceptedError`` unless the risk engine accepted the portfolio.

    Stage 8 must call this before it trades a portfolio.
    """

    try:
        decision = RiskRepository(engine).load_decision(portfolio_key).decision
    except KeyError as error:
        raise NotAcceptedError(f"portfolio {portfolio_key} has not been judged") from error
    if not decision.accepted:
        reasons = "; ".join(check.reason for check in decision.breaches)
        raise NotAcceptedError(f"portfolio {portfolio_key} was vetoed: {reasons}")


def check_portfolio(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    settings: RiskEngineSettings,
    simulation: SimulationConfig,
) -> RiskCheck:
    """Judge the strategy's portfolio for the last session completed by ``as_of``.

    The decision is stored, and each breach and warning is logged. It is final: a portfolio that was
    already judged keeps the decision it has. ``simulation`` must cover the holding period.

    Raises ``ValueError`` if no portfolio is stored for that session, if an earlier one has not been
    judged, or if the data changed after the portfolio was stored. It then stays without a decision
    and must not be executed.
    """

    calibrated = strategy.calibrate(engine, as_of)
    cutoff, risk = calibrated.panel.sessions[-1], RiskRepository(engine)
    portfolio = PortfolioRepository(engine).latest_run(strategy.family_key(calibrated), cutoff)
    if portfolio is None or portfolio.as_of != cutoff:
        raise ValueError(
            f"no portfolio of this strategy is stored for {_day(cutoff)}; run "
            "`python -m portfolio_optimization` for that date first, with the same settings"
        )
    created = False
    if risk.is_accepted(portfolio.portfolio_key) is None:
        created = risk.save_decision(
            _judge(engine, strategy, calibrated, portfolio, settings, simulation)
        )
    record = risk.load_decision(portfolio.portfolio_key)
    _log(record)
    return RiskCheck(portfolio, record, created)


def _judge(
    engine: Engine,
    strategy: Strategy,
    calibrated: CalibratedMarket,
    portfolio: PortfolioRecord,
    settings: RiskEngineSettings,
    simulation: SimulationConfig,
) -> DecisionRecord:
    held, switch = follow_holdings(engine, strategy, calibrated, settings)
    parameters = _optimized_risk(calibrated, portfolio)
    scenarios = (
        simulate_gbm(parameters, simulation)
        if isinstance(parameters, MarketParameters)
        else simulate_regime_switching(parameters, simulation)
    )

    def measure(weights: FloatArray) -> tuple[RiskMeasure, ...]:
        return _measures(weights, calibrated.panel, parameters, scenarios, settings)

    proposed = portfolio.target.weights
    refit_interval = strategy.regime_config.refit_interval_sessions
    decision = judge(
        dict(zip(strategy.symbols, proposed.tolist(), strict=True)),
        proposed=measure(proposed),
        held=() if held is None else measure(held),
        switch=switch,
        regimes=portfolio.regimes,
        settings=settings,
        refit_interval_sessions=refit_interval,
    )
    configured = {
        "risk_engine": settings.model_dump(),
        "refit_interval_sessions": refit_interval,
        "simulation": asdict(simulation),
    }
    return DecisionRecord(portfolio.portfolio_key, ENGINE_VERSION, configured, decision)


def follow_holdings(
    engine: Engine, strategy: Strategy, calibrated: CalibratedMarket, settings: RiskEngineSettings
) -> tuple[FloatArray | None, KillSwitch]:
    """The current holdings, None before the first purchase, and the kill switch at the last close.

    Every session since the first purchase or the last reset is followed again, so a loss is found
    even if nothing ran on that day. A new trip is stored and logged at once.

    The returned switch counts as tripped while the trip of any strategy is open, see
    ``RiskRepository.open_trip``.
    """

    panel, family = calibrated.panel, strategy.family_key(calibrated)
    cutoff, risk = panel.sessions[-1], RiskRepository(engine)
    newest_first = accepted_portfolios(
        PortfolioRepository(engine), family, cutoff, risk.is_accepted
    )
    bought = tuple(newest_first)[::-1]
    held, switch = None, KillSwitch()
    if bought:
        first = bought[0].as_of
        panel = _reach_back(engine, first, panel, strategy.calendar)
        held = current_holdings(bought[-1], panel)
        event = risk.latest_event(family, cutoff)
        switch = follow_switch(bought, panel, event, settings.max_drawdown)
        if switch.trip is not None and not isinstance(event, TripRecord):
            used = slice(panel.sessions.index(first), panel.sessions.index(switch.trip.session) + 1)
            returns = replace(panel, sessions=panel.sessions[used], values=panel.values[used])
            trip = TripRecord(
                family, ENGINE_VERSION, switch.trip, settings.max_drawdown, returns.data_hash
            )
            risk.save_trip(trip)
            logger.error(
                "risk.kill_switch_tripped session=%s drawdown=%s limit=%s",
                _day(trip.session),
                trip.trip.drawdown,
                trip.max_drawdown,
            )
    open_trip = risk.open_trip(cutoff)
    return held, replace(switch, trip=None if open_trip is None else open_trip.trip)


def follow_switch(
    bought: Sequence[PortfolioRecord],
    panel: ReturnPanel,
    event: TripRecord | ResetRecord | None,
    max_drawdown: float,
) -> KillSwitch:
    """The strategy's own switch at the last close of ``panel``.

    ``bought`` are the portfolios that it bought by then, oldest first. ``event`` is what last
    happened to the switch: drawdown is counted from a reset on, and an open trip stays open.
    """

    switch, start = KillSwitch(), panel.sessions.index(bought[0].as_of) + 1
    if event is not None:
        start = panel.sessions.index(event.session)
    if isinstance(event, TripRecord):
        switch = KillSwitch(1.0 - event.trip.drawdown, 1.0, event.trip)
    returns = held_returns(bought, panel).tolist()
    for session, daily in zip(panel.sessions[start + 1 :], returns[start + 1 :], strict=True):
        switch = switch.after_close(session, daily, max_drawdown)
    return switch


def held_returns(bought: Sequence[PortfolioRecord], panel: ReturnPanel) -> FloatArray:
    """The simple return of the holdings on each session of ``panel``, after trading costs.

    A portfolio is bought in full at the close after its cutoff. As in Stage 6's evaluation, the
    first purchase is free. Until then, returns are zero.
    """

    trades = {panel.sessions.index(item.as_of) + 1: item for item in bought}
    returns = np.zeros(len(panel.sessions))
    weights: FloatArray | None = None
    for session, growth in enumerate(np.exp(panel.values)):
        if weights is not None:
            value = weights * growth
            returns[session] = value.sum() - 1.0
            weights = value / value.sum()
        if session in trades:
            target = trades[session].target.weights
            if weights is not None:
                cost = trading_cost(
                    one_way_turnover(target, weights), trades[session].problem.cost_per_side
                )
                returns[session] = (1.0 + returns[session]) * (1.0 - cost) - 1.0
            weights = target / target.sum()
    return returns


def _reach_back(
    engine: Engine, first: datetime, panel: ReturnPanel, calendar: SessionCalendar | None
) -> ReturnPanel:
    """``panel``, or a longer one if ``first`` is before its first session."""

    if first >= panel.sessions[0]:
        return panel
    rows = [
        row
        for row in FeatureRepository(engine).read_as_of(panel.as_of)
        if row["feature_name"] == RETURN_FEATURE
        and row["instrument_id"] in panel.instrument_ids
        and row["bar_end_at"] >= first
    ]
    return build_return_panel(
        rows,
        panel.instrument_ids,
        as_of=panel.as_of,
        lookback_sessions=len({row["bar_end_at"] for row in rows}),
        calendar=calendar,
    )


def _optimized_risk(
    calibrated: CalibratedMarket, portfolio: PortfolioRecord
) -> MarketParameters | RegimeParameters:
    """The parameters behind the covariance that ``portfolio`` was optimized with.

    Raises if the data changed since. If the portfolio had to do without regimes, those that were
    computed later are no change.
    """

    status, expected = portfolio.regimes, calibrated.input_hash
    if status.fallback_reason is not None:
        expected = hash_inputs(calibrated.panel.data_hash, status.fallback_reason)
    if portfolio.input_hash != expected:
        raise ValueError(
            f"the data behind the portfolio for {_day(portfolio.as_of)} changed after it was "
            "stored, so it cannot be judged and must not be executed"
        )
    if status.risk_estimate == "regime":
        return calibrated.parameters
    return calibrated.market.parameters


def _measures(
    weights: FloatArray,
    panel: ReturnPanel,
    parameters: MarketParameters | RegimeParameters,
    scenarios: ScenarioSet,
    settings: RiskEngineSettings,
) -> tuple[RiskMeasure, ...]:
    """The risk of ``weights`` by every method, over one session and over all of ``scenarios``."""

    returns, confidence = portfolio_returns(weights, panel.values), settings.confidence
    measures = [
        scaled_historical_measure(
            returns,
            confidence,
            decay=settings.volatility_decay,
            start_sessions=settings.volatility_start_sessions,
        ),
        historical_measure(returns, confidence),
    ]
    for horizon in sorted({1, scenarios.config.n_steps}):
        covariance = simple_covariance(parameters, horizon)
        measures += [
            parametric_measure(weights, covariance, confidence, horizon_sessions=horizon),
            monte_carlo_measure(weights, scenarios, confidence, horizon_sessions=horizon),
        ]
    return tuple(measures)


def _log(record: DecisionRecord) -> None:
    """The outcome, then one line for each breach and warning."""

    decision = record.decision
    level = logging.INFO if decision.outcome == "accepted" else logging.WARNING
    logger.log(level, "risk.%s portfolio=%s", decision.outcome, record.portfolio_key)
    for check in decision.checks:
        if check.result != "passed":
            logger.warning(
                "risk.%s rule=%s subject=%s measured=%s limit=%s reason=%s",
                check.result,
                check.rule,
                check.subject,
                check.measured,
                check.limit,
                check.reason,
            )


def _day(stamp: datetime) -> str:
    return stamp.astimezone(UTC).date().isoformat()
