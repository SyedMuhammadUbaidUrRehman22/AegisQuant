"""Judge a stored Stage 6 portfolio, follow what is held, and let trading go on after a halt."""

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
from portfolio_optimization.contracts import RiskEstimate, one_way_turnover, trading_cost
from portfolio_optimization.estimates import build_problem, simple_covariance
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.service import Strategy, accepted_portfolios, current_holdings
from risk_engine.account import ACCOUNT_KEY, AccountHistory, ReadAccount
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.contracts import DECIDING_METHOD, LimitCheck, RiskMeasure
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.limits import check_kill_switch, judge
from risk_engine.metrics import (
    historical_measure,
    monte_carlo_measure,
    parametric_measure,
    portfolio_returns,
    scaled_historical_measure,
)
from risk_engine.persistence import RiskRepository, TradingStateRepository
from risk_engine.recovery import RecoveryFinding, RecoveryRefused, TripNow, judge_recovery
from risk_engine.trading_state import (
    Authorization,
    StateEvent,
    TradingStateUnreadable,
    require_confirmation,
)

# 2: every decision also checks that the data did not change.
# 3: the commands judge against the real account. Before, an accepted portfolio counted as bought.
ENGINE_VERSION = 3
logger = logging.getLogger(__name__)


class NotAcceptedError(Exception):
    """The portfolio was vetoed or has not been judged, so it must not be executed."""


@dataclass(frozen=True)
class RiskCheck:
    """A portfolio and its stored decision. ``created`` is False if it had already been judged."""

    portfolio: PortfolioRecord
    record: DecisionRecord
    created: bool


@dataclass(frozen=True)
class Recovery:
    """How trading went on from the close ``session``: what was checked and what was stored.

    ``state`` is None if the account was never opened, so that only old trips were reset.
    """

    session: datetime
    findings: tuple[RecoveryFinding, ...]
    resets: tuple[ResetRecord, ...]
    state: StateEvent | None


@dataclass(frozen=True, eq=False)
class Holdings:
    """What is held at the close ``as_of``, and how far it has fallen.

    That is the real account, or else what the strategy ``family_key`` would hold. ``weights`` is
    None if nothing is held, and with cash they sum to less than one. ``open_trips`` are all trips
    that were not reset, oldest first. While there is one, ``switch`` counts as tripped, but its
    drawdown is always that of these holdings.
    """

    family_key: str
    as_of: datetime
    weights: FloatArray | None
    switch: KillSwitch
    open_trips: tuple[TripRecord, ...]


def require_accepted(engine: Engine, portfolio_key: str) -> None:
    """Raise ``NotAcceptedError`` unless the risk engine accepted the portfolio.

    The gate of the execution engine sends no order of any other portfolio.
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
    read_account: ReadAccount | None = None,
) -> RiskCheck:
    """Judge the strategy's portfolio for the last session completed by ``as_of``.

    The decision is stored, and each breach and warning is logged. It is final: a portfolio that was
    already judged keeps the decision it has. ``simulation`` must cover the holding period.
    ``read_account`` is explained in ``follow_holdings``.

    Raises ``ValueError`` if no portfolio is stored for that session, or if the current holdings are
    unknown.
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
            _judge(engine, strategy, calibrated, portfolio, settings, simulation, read_account)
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
    read_account: ReadAccount | None,
) -> DecisionRecord:
    holdings = follow_holdings(engine, strategy, calibrated, settings, read_account)
    parameters, scenarios = optimized_risk(calibrated, portfolio.regimes.risk_estimate, simulation)

    def measure(weights: FloatArray) -> tuple[RiskMeasure, ...]:
        return measure_by_every_method(weights, calibrated.panel, parameters, scenarios, settings)

    proposed = portfolio.target.weights
    refit_interval = strategy.regime_config.refit_interval_sessions
    decision = judge(
        dict(zip(strategy.symbols, proposed.tolist(), strict=True)),
        proposed=measure(proposed),
        held=() if holdings.weights is None else measure(holdings.weights),
        switch=holdings.switch,
        regimes=portfolio.regimes,
        data_changed=_data_changed(calibrated, portfolio),
        settings=settings,
        refit_interval_sessions=refit_interval,
    )
    configured = {
        "risk_engine": settings.model_dump(),
        "refit_interval_sessions": refit_interval,
        "simulation": asdict(simulation),
    }
    return DecisionRecord(portfolio.portfolio_key, ENGINE_VERSION, configured, decision)


def monitor_holdings(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    settings: RiskEngineSettings,
    read_account: ReadAccount | None = None,
) -> Holdings:
    """Follow the holdings up to the last session completed by ``as_of``.

    A new trip is stored. A deep drawdown is logged, and so is a kill switch that blocks. Raises
    ``ValueError`` if the current holdings are unknown.
    """

    calibrated = strategy.calibrate(engine, as_of)
    holdings = follow_holdings(engine, strategy, calibrated, settings, read_account)
    _log_check(check_kill_switch(holdings.switch, settings))
    return holdings


def recover_trading(
    engine: Engine,
    strategy: Strategy,
    *,
    as_of: datetime,
    authorization: Authorization,
    confirmation: str,
    books_match: bool,
    settings: RiskEngineSettings,
    read_account: ReadAccount,
) -> Recovery:
    """Let trading go on after a halt, because a person decided it and every condition is met.

    One recovery resets all open trips, whichever strategy they are of, and makes the trading state
    ``active`` again, all or nothing. From this close on, the drawdown of each is counted anew.
    ``strategy`` serves to measure what is held.

    Raises ``RecoveryRefused`` if a condition of ``recovery.py`` is not met, and ``ValueError`` if
    there is nothing to recover from or if this is not the account's last close.
    """

    require_confirmation("recovery", confirmation)
    calibrated = strategy.calibrate(engine, as_of)
    session = calibrated.panel.sessions[-1]
    # Read beyond ``as_of``, because an earlier and calmer day must not excuse what is held today.
    latest = max(as_of, datetime.now(UTC))
    history = read_account(latest)
    if history is not None:
        _require_last_close(history, session)
        watch_account(engine, history, settings)
    states = TradingStateRepository(engine)
    state, open_trips = states.current(), RiskRepository(engine).open_trips(latest)
    if (state is None) != (history is None):
        raise TradingStateUnreadable("the account and the log of the trading state disagree")
    if not open_trips and (state is None or state.state == "active"):
        raise ValueError(f"nothing blocks trading on {_day(session)}, so there is no recovery")
    newest = max([trip.session for trip in open_trips] + ([] if state is None else [state.session]))
    if newest > session:
        raise ValueError(
            f"trading was halted on {_day(newest)}, so it cannot recover as of {_day(session)}; "
            "use a date that is not before the halt"
        )

    findings = _judge_recovery(
        strategy, calibrated, history, open_trips, state, books_match, settings
    )
    if not all(item.met for item in findings):
        raise RecoveryRefused(findings)
    resets = tuple(
        ResetRecord(trip, session, authorization.person, authorization.reason)
        for trip in open_trips
    )
    with states.locked() as locked:
        now = read_account(latest)
        settled = None if now is None else now.sessions[-1]
        if (
            locked.state != state
            or set(locked.open_trips()) != set(open_trips)
            or settled != (None if history is None else session)
        ):
            raise ValueError(
                "the trading state, the open trips or the account's last close are not those that "
                "were checked; look at `python -m risk_engine monitor` and try again"
            )
        for record in resets:
            locked.save_reset(record)
        # An account that was opened while an old trip still blocked is active already.
        if state is not None and state.state != "active":
            state = locked.append(
                "recovery", session, authorization.reason, person=authorization.person
            )
    for record in resets:
        logger.warning(
            "risk.kill_switch_reset trip=%s session=%s person=%s reason=%s",
            record.trip.trip_key,
            _day(session),
            record.person,
            record.reason,
        )
    logger.warning(
        "risk.trading_recovered session=%s person=%s reason=%s",
        _day(session),
        authorization.person,
        authorization.reason,
    )
    return Recovery(session, findings, resets, state)


def _judge_recovery(
    strategy: Strategy,
    calibrated: CalibratedMarket,
    history: AccountHistory | None,
    open_trips: Sequence[TripRecord],
    state: StateEvent | None,
    books_match: bool,
    settings: RiskEngineSettings,
) -> tuple[RecoveryFinding, ...]:
    panel = calibrated.panel
    held = None if history is None else history.weights(panel.instrument_ids)
    if held is None:
        held, measure = np.zeros(len(panel.instrument_ids)), RiskMeasure(DECIDING_METHOD, 1, 0, 0)
    else:
        measure = _deciding_measure(portfolio_returns(held, panel.values), settings)
    return judge_recovery(
        dict(zip(strategy.symbols, held.tolist(), strict=True)),
        measures=[measure],
        trips=[TripNow(trip.trip, drawdown_since(trip, history)) for trip in open_trips],
        regimes=build_problem(calibrated, strategy.settings, None)[1],
        state=None if state is None else state.state,
        books_match=books_match,
        settings=settings,
        refit_interval_sessions=strategy.regime_config.refit_interval_sessions,
    )


def drawdown_since(trip: TripRecord, history: AccountHistory | None) -> float | None:
    """How far the account is now below its peak: the one before ``trip``, or a higher one since.

    None if the trip is not one of this account, because its peak is then unknown.
    """

    if history is None or trip.family_key != ACCOUNT_KEY or trip.session not in history.sessions:
        return None
    return trip.trip.drawdown_since(history.values[history.sessions.index(trip.session) :])


def follow_holdings(
    engine: Engine,
    strategy: Strategy,
    calibrated: CalibratedMarket,
    settings: RiskEngineSettings,
    read_account: ReadAccount | None = None,
) -> Holdings:
    """What is held at the last close of ``calibrated``. A new trip is stored and logged at once.

    ``read_account`` gives the real account, which alone decides. An account that was never opened
    holds nothing. Raises ``ValueError`` if it has not been settled up to this close.

    Without ``read_account``, every accepted portfolio counts as bought in full at the next close,
    as in the evaluation of Stage 7. Raises ``ValueError`` if an earlier one has not been judged.
    """

    family, cutoff = strategy.family_key(calibrated), calibrated.panel.sessions[-1]
    if read_account is None:
        weights, switch = _follow_strategy(engine, strategy, calibrated, settings)
    else:
        weights, switch = None, KillSwitch()
        history = read_account(cutoff)
        if history is not None:
            _require_last_close(history, cutoff)
            weights = history.weights(calibrated.panel.instrument_ids)
            switch = watch_account(engine, history, settings)
    open_trips = RiskRepository(engine).open_trips(cutoff)
    if open_trips:
        switch = replace(switch, trip=open_trips[-1].trip)
    return Holdings(family, cutoff, weights, switch, open_trips)


def _require_last_close(history: AccountHistory, session: datetime) -> None:
    last = history.sessions[-1]
    if last < session:
        raise ValueError(
            f"the account is only settled up to {_day(last)}, so what it holds on {_day(session)} "
            "is unknown; run `python -m execution_engine settle` first"
        )
    if last > session:
        raise ValueError(
            f"the account is already settled up to {_day(last)}, so {_day(session)} is not its "
            "last close; use the later date"
        )


def watch_account(
    engine: Engine, history: AccountHistory, settings: RiskEngineSettings
) -> KillSwitch:
    """The kill switch of the real account at its last close.

    Every close since the account was opened or last reset is followed again, so no loss is skipped.
    A new trip is stored and logged at once, and storing it also halts trading.
    """

    event = RiskRepository(engine).latest_event(ACCOUNT_KEY, history.sessions[-1])
    switch = follow_account(history, event, settings.max_drawdown)
    if switch.trip is not None and not isinstance(event, TripRecord):
        # Only up to the trip, so the same trip has the same hash however late it is found.
        until = history.sessions.index(switch.trip.session) + 1
        # The hash covers closes and values only, so what was held then can be left out.
        values = history.values[:until]
        known = AccountHistory(history.sessions[:until], values, {}, cash=float(values[-1]))
        _save_trip(engine, ACCOUNT_KEY, switch.trip, known.data_hash, settings)
    return switch


def follow_account(
    history: AccountHistory, event: TripRecord | ResetRecord | None, max_drawdown: float
) -> KillSwitch:
    """As ``follow_switch``, for the account, whose drawdown counts from its opening."""

    returns = [0.0, *(history.values[1:] / history.values[:-1] - 1.0).tolist()]
    return _follow(history.sessions, returns, 0, event, max_drawdown)


def _follow_strategy(
    engine: Engine, strategy: Strategy, calibrated: CalibratedMarket, settings: RiskEngineSettings
) -> tuple[FloatArray | None, KillSwitch]:
    """What the strategy would hold if it traded without the execution engine, and its switch.

    Every session since the first purchase or the last reset is followed again, so a loss is found
    even if nothing ran on that day.
    """

    panel, family = calibrated.panel, strategy.family_key(calibrated)
    cutoff, risk = panel.sessions[-1], RiskRepository(engine)
    newest_first = accepted_portfolios(
        PortfolioRepository(engine), family, cutoff, risk.is_accepted
    )
    bought = tuple(newest_first)[::-1]
    if not bought:
        return None, KillSwitch()
    first = bought[0].as_of
    panel = _reach_back(engine, first, panel, strategy.calendar)
    event = risk.latest_event(family, cutoff)
    switch = follow_switch(bought, panel, event, settings.max_drawdown)
    if switch.trip is not None and not isinstance(event, TripRecord):
        used = slice(panel.sessions.index(first), panel.sessions.index(switch.trip.session) + 1)
        returns = replace(panel, sessions=panel.sessions[used], values=panel.values[used])
        _save_trip(engine, family, switch.trip, returns.data_hash, settings)
    return current_holdings(bought[-1], panel), switch


def _save_trip(
    engine: Engine, family_key: str, trip: Trip, data_hash: str, settings: RiskEngineSettings
) -> None:
    record = TripRecord(family_key, ENGINE_VERSION, trip, settings.max_drawdown, data_hash)
    RiskRepository(engine).save_trip(record)
    logger.error(
        "risk.kill_switch_tripped session=%s drawdown=%s limit=%s",
        _day(trip.session),
        trip.drawdown,
        settings.max_drawdown,
    )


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

    purchase = panel.sessions.index(bought[0].as_of) + 1
    returns = held_returns(bought, panel).tolist()
    return _follow(panel.sessions, returns, purchase, event, max_drawdown)


def _follow(
    sessions: Sequence[datetime],
    returns: Sequence[float],
    start: int,
    event: TripRecord | ResetRecord | None,
    max_drawdown: float,
) -> KillSwitch:
    """The switch after all ``sessions``, counted from the one at ``start`` or from ``event``."""

    switch = KillSwitch()
    if event is not None:
        start = sessions.index(event.session)
    if isinstance(event, TripRecord):
        switch = KillSwitch(1.0 - event.trip.drawdown, 1.0, event.trip)
    for session, daily in zip(sessions[start + 1 :], returns[start + 1 :], strict=True):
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


def _data_changed(calibrated: CalibratedMarket, portfolio: PortfolioRecord) -> bool:
    """Whether ``calibrated`` rests on other data than ``portfolio``.

    If the portfolio had to do without regimes, those that were computed later are no change.
    """

    reason, expected = portfolio.regimes.fallback_reason, calibrated.input_hash
    if reason is not None:
        expected = hash_inputs(calibrated.panel.data_hash, reason)
    return portfolio.input_hash != expected


def optimized_risk(
    calibrated: CalibratedMarket, risk_estimate: RiskEstimate, simulation: SimulationConfig
) -> tuple[MarketParameters | RegimeParameters, ScenarioSet]:
    """The risk estimate that Stage 6 optimized with, and scenarios drawn from it.

    ``risk_estimate`` is what the portfolio's ``RegimeStatus`` names. If the data changed since,
    ``calibrated`` is the estimate from the new data.
    """

    if risk_estimate == "regime" and isinstance(calibrated.parameters, RegimeParameters):
        return calibrated.parameters, simulate_regime_switching(calibrated.parameters, simulation)
    return calibrated.market.parameters, simulate_gbm(calibrated.market.parameters, simulation)


def measure_by_every_method(
    weights: FloatArray,
    panel: ReturnPanel,
    parameters: MarketParameters | RegimeParameters,
    scenarios: ScenarioSet,
    settings: RiskEngineSettings,
) -> tuple[RiskMeasure, ...]:
    """The risk of ``weights`` by every method, over one session and over all of ``scenarios``."""

    returns, confidence = portfolio_returns(weights, panel.values), settings.confidence
    measures = [_deciding_measure(returns, settings), historical_measure(returns, confidence)]
    for horizon in sorted({1, scenarios.config.n_steps}):
        covariance = simple_covariance(parameters, horizon)
        measures += [
            parametric_measure(weights, covariance, confidence, horizon_sessions=horizon),
            monte_carlo_measure(weights, scenarios, confidence, horizon_sessions=horizon),
        ]
    return tuple(measures)


def _deciding_measure(returns: FloatArray, settings: RiskEngineSettings) -> RiskMeasure:
    return scaled_historical_measure(
        returns,
        settings.confidence,
        decay=settings.volatility_decay,
        start_sessions=settings.volatility_start_sessions,
    )


def _log(record: DecisionRecord) -> None:
    """The outcome, then one line for each breach and warning."""

    decision = record.decision
    level = logging.INFO if decision.outcome == "accepted" else logging.WARNING
    logger.log(level, "risk.%s portfolio=%s", decision.outcome, record.portfolio_key)
    for check in decision.checks:
        _log_check(check)


def _log_check(check: LimitCheck) -> None:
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
