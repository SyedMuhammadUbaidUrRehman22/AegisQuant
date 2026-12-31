"""What is held and the switch after it, by hand, recovery, and the commands without a database."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from config import load_settings
from config.settings import Settings
from execution_engine import persistence as execution_persistence
from execution_engine.reconciliation import Difference
from monte_carlo.calibration import CalibratedMarket, ReturnPanel, calibrate_panel
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.contracts import FloatArray, TargetPortfolio
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.simulation import simulate
from portfolio_optimization.service import Strategy
from regime_detection.service import WalkForwardConfig
from risk_engine import cli, service
from risk_engine.account import ACCOUNT_KEY, AccountHistory
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.evaluation import protocol
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.recovery import RecoveryFinding, RecoveryRefused
from risk_engine.service import (
    Holdings,
    Recovery,
    RiskCheck,
    drawdown_since,
    follow_switch,
    held_returns,
    monitor_holdings,
    recover_trading,
    watch_account,
)
from risk_engine.trading_state import (
    Authorization,
    Cause,
    StateEvent,
    TradingStateUnreadable,
    next_event,
)
from tests.unit.test_portfolio_artifacts import AS_OF, _problem, _record
from tests.unit.test_risk_limits import EQUAL, EQUITY, _judge

HALF = (0.5, 0.5)


def _bought(day: int, weights: Sequence[float] = HALF) -> PortfolioRecord:
    """A portfolio decided on ``day``, with expected returns that make ``weights`` the best ones."""

    target, covariance = np.array(weights), _problem().covariance
    return _record(
        problem=_problem(expected_returns=5.0 * covariance @ target),
        target=TargetPortfolio((7, 3), target, cash_weight=0.0, turnover=None),
        as_of=AS_OF + timedelta(days=day),
    )


def _panel(values: FloatArray) -> ReturnPanel:
    sessions = tuple(AS_OF + timedelta(days=day) for day in range(len(values)))
    return ReturnPanel((7, 3), sessions, values, sessions[-1])


def test_holdings_earn_from_the_session_after_the_purchase_and_trades_cost() -> None:
    """Decided on day 0 and bought on day 1, so the first gain that counts is the one of day 2.

    On day 2 the first ETF doubles: +50%, and it makes up two thirds. On day 4 the portfolio is
    brought back to one half each, which replaces a sixth of it. On day 5 the first ETF gains 10%.
    """

    gross = np.array([[9.0, 1.0], [9.0, 1.0], [2.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.1, 1.0]])
    returns = held_returns([_bought(0), _bought(3)], _panel(np.log(gross)))
    cost = 2 * 0.0005 / 6
    np.testing.assert_allclose(returns, [0.0, 0.0, 0.5, 0.0, -cost, 0.05], atol=1e-15)


def test_holdings_earn_what_stage_6_evaluated() -> None:
    values = np.random.default_rng(0).normal(0, 0.02, (40, 2))
    targets = {3: (0.7, 0.3), 10: (0.2, 0.8), 11: (0.6, 0.4)}
    evaluated = simulate(values, list(targets), lambda day, _: np.array(targets[day]))
    returns = held_returns([_bought(day, item) for day, item in targets.items()], _panel(values))
    first, stop = 5, 12 + 1 + stage_6.HOLDING_SESSIONS
    assert evaluated.first_session == first and not returns[:first].any()
    np.testing.assert_allclose(returns[first:stop], evaluated.returns, rtol=1e-9, atol=1e-15)


# Both ETFs fall by 10% on days 2, 3 and 5, so from day 1 on the value is 1, 0.9, 0.81, 0.81, 0.729.
FALLS = np.log([[1.0] * 2, [0.5] * 2, [0.9] * 2, [0.9] * 2, [1.0] * 2, [0.9] * 2])


def _trip(day: int, drawdown: float) -> TripRecord:
    return TripRecord("b" * 64, 1, Trip(AS_OF + timedelta(days=day), drawdown), 0.15, "c" * 64)


def _follow(event: TripRecord | ResetRecord | None) -> KillSwitch:
    return follow_switch([_bought(0)], _panel(FALLS), event, 0.15)


def test_a_trip_between_two_runs_is_found_on_its_own_day() -> None:
    switch = _follow(None)
    assert switch.trip is not None and switch.trip.session == AS_OF + timedelta(days=3)
    assert switch.trip.drawdown == pytest.approx(0.19)
    assert switch.drawdown == pytest.approx(0.271)


def test_after_a_reset_only_later_sessions_count() -> None:
    switch = _follow(
        ResetRecord(_trip(3, 0.19), AS_OF + timedelta(days=3), "A. Person", "Reviewed")
    )
    assert switch.trip is None
    assert switch.drawdown == pytest.approx(0.10)


def test_an_open_trip_stays_and_its_drawdown_goes_on() -> None:
    trip = _trip(3, 0.19)
    switch = _follow(trip)
    assert switch.trip == trip.trip
    assert switch.drawdown == pytest.approx(0.271)


# From here on: the real account, with a store in memory instead of the database.
SYMBOLS, IDS = ("SPY", "TLT", "GLD"), (1, 2, 3)
START = datetime(2020, 1, 1, 21, tzinfo=UTC)
WHO = Authorization("A. Person", "Losses reviewed")


def _close(day: int) -> datetime:
    return START + timedelta(days=day)


class _Store:
    """The trips, resets and log of trading states. It stands in for the engine."""

    def __init__(self) -> None:
        self.trips: list[TripRecord] = []
        self.resets: list[ResetRecord] = []
        self.log: list[StateEvent] = []

    def add(self, cause: Cause, day: int, person: str | None = None) -> None:
        last = self.log[-1] if self.log else None
        self.log.append(next_event(last, cause, _close(day), "Reason", person=person))


class _Risk:
    def __init__(self, store: _Store) -> None:
        self._store = store

    def open_trips(self, as_of: datetime) -> tuple[TripRecord, ...]:
        done = {record.trip for record in self._store.resets if record.session <= as_of}
        known = [trip for trip in self._store.trips if trip.session <= as_of and trip not in done]
        return tuple(sorted(known, key=lambda trip: trip.session))

    def latest_event(self, family_key: str, as_of: datetime) -> TripRecord | ResetRecord | None:
        for trip in self.open_trips(as_of):
            if trip.family_key == family_key:
                return trip
        resets = [item for item in self._store.resets if item.trip.family_key == family_key]
        return resets[-1] if resets else None

    def save_trip(self, record: TripRecord) -> None:
        self._store.trips.append(record)
        if self._store.log:
            last, key = self._store.log[-1], record.trip_key
            self._store.log.append(
                next_event(last, "kill_switch", record.session, "Trip", trip_key=key)
            )


class _Locked:
    def __init__(self, store: _Store) -> None:
        self._store = store

    @property
    def state(self) -> StateEvent | None:
        return self._store.log[-1] if self._store.log else None

    def open_trips(self) -> tuple[TripRecord, ...]:
        return _Risk(self._store).open_trips(datetime.max.replace(tzinfo=UTC))

    def save_reset(self, record: ResetRecord) -> None:
        self._store.resets.append(record)

    def append(self, cause: Cause, session: datetime, reason: str, *, person: str) -> StateEvent:
        event = next_event(self.state, cause, session, reason, person=person)
        self._store.log.append(event)
        return event


class _States:
    def __init__(self, store: _Store) -> None:
        self._store = store

    def current(self) -> StateEvent | None:
        return _Locked(self._store).state

    @contextmanager
    def locked(self) -> Iterator[_Locked]:
        yield _Locked(self._store)


@pytest.fixture()
def store(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(service, "RiskRepository", _Risk)
    monkeypatch.setattr(service, "TradingStateRepository", _States)
    return _Store()


class _Strategy(Strategy):
    """Three calm ETFs without regimes: 200 sessions, of which it sees those up to ``as_of``."""

    def calibrate(self, engine: Any, as_of: datetime) -> CalibratedMarket:
        values = np.random.default_rng(0).normal(0, 0.002, (200, 3))
        sessions = tuple(_close(day) for day in range(200) if _close(day) <= as_of)
        panel = ReturnPanel(IDS, sessions, values[: len(sessions)], sessions[-1])
        return calibrate_panel(panel, drift="zero", regimes=None)


def _strategy() -> Strategy:
    settings = load_settings("dev", environ={})
    regime = settings.regime_detection.model_dump(exclude={"instruments"})
    without_regimes = settings.portfolio_optimization.model_copy(
        update={"regime_effect": "none", "max_weight": 1.0}
    )
    return _Strategy(SYMBOLS, 200, without_regimes, WalkForwardConfig(**regime), "SPY", None)


def _account(first: int, *values: float, held: float = 0.2) -> AccountHistory:
    """An account that was opened on day ``first``, with the share ``held`` in each ETF."""

    sessions = tuple(_close(first + day) for day in range(len(values)))
    positions = {item: held * values[-1] for item in IDS} if held else {}
    cash = values[-1] - sum(positions.values())
    return AccountHistory(sessions, np.array(values), positions, cash)


def _monitor_account(store: Any, history: AccountHistory | None) -> Holdings:
    return monitor_holdings(
        store,
        _strategy(),
        as_of=_close(199),
        settings=protocol.LIMITS,
        read_account=lambda _: history,
    )


def _recover(
    store: Any, history: AccountHistory | None, day: int = 199, **changes: Any
) -> Recovery:
    given: dict[str, Any] = {
        "as_of": _close(day),
        "authorization": WHO,
        "confirmation": "RESUME TRADING",
        "books_match": True,
        "settings": protocol.LIMITS,
        "read_account": lambda _: history,
    }
    return recover_trading(store, _strategy(), **(given | changes))


def test_the_account_alone_says_what_is_held_and_how_far_it_fell(store: Any) -> None:
    """From a peak of 125 to 110 is a fall of 12%. 40% are in cash."""

    now = _monitor_account(store, _account(196, 100.0, 125.0, 115.0, 110.0))
    assert now.weights is not None
    np.testing.assert_allclose(now.weights, [0.2, 0.2, 0.2])
    assert now.switch.drawdown == pytest.approx(0.12)
    assert not now.open_trips and not store.trips


@pytest.mark.parametrize("history", [None, _account(199, 1e6, held=0.0)])
def test_an_account_without_positions_holds_nothing(
    store: Any, history: AccountHistory | None
) -> None:
    now = _monitor_account(store, history)
    assert now.weights is None and now.switch == KillSwitch()


def test_an_account_that_was_not_settled_stops_the_risk_engine(store: Any) -> None:
    with pytest.raises(
        ValueError, match=r"up to 2020-07-16, .* `python -m execution_engine settle`"
    ):
        _monitor_account(store, _account(196, 100.0, 80.0))
    assert not store.trips


def test_a_trip_of_the_account_is_the_same_however_late_it_is_found(
    store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """From 100 to 84 is the first fall above 15%. By the last close it is back at 5%."""

    values = (100.0, 90.0, 84.0, 95.0)
    store.add("opened", 196)
    assert watch_account(store, _account(196, *values[:2]), protocol.LIMITS).trip is None
    daily = _account(196, *values[:3])
    watch_account(store, daily, protocol.LIMITS)
    (trip,) = store.trips
    assert (trip.family_key, trip.data_hash) == (ACCOUNT_KEY, daily.data_hash)
    assert (trip.session, trip.trip.drawdown) == (_close(198), pytest.approx(0.16))
    assert (store.log[-1].state, store.log[-1].trip_key) == ("halted", trip.trip_key)

    late: Any = _Store()
    for _ in range(2):
        now = _monitor_account(late, _account(196, *values))
        assert (now.open_trips, now.switch.drawdown) == ((trip,), pytest.approx(0.05))
    assert late.trips == [trip]
    assert caplog.text.count("risk.kill_switch_tripped session=2020-07-17") == 2


def test_the_fall_since_a_trip_counts_from_its_own_peak() -> None:
    """The peak was 125 and the trip came at 100, a fall of 20%. Now the value is 110, or 130."""

    trip = TripRecord(ACCOUNT_KEY, 3, Trip(_close(2), 0.20), 0.15, "c" * 64)
    assert drawdown_since(trip, _account(0, 120.0, 125.0, 100.0, 110.0)) == pytest.approx(0.12)
    assert drawdown_since(trip, _account(0, 120.0, 125.0, 100.0, 130.0)) == 0
    # Older than the account, of a strategy, or without any account: nobody knows.
    assert drawdown_since(trip, _account(3, 100.0)) is None
    of_a_strategy = TripRecord("b" * 64, 2, Trip(_close(2), 0.20), 0.15, "c" * 64)
    assert drawdown_since(of_a_strategy, _account(0, 120.0, 125.0, 100.0)) is None
    assert drawdown_since(trip, None) is None


OLD = TripRecord("b" * 64, 2, Trip(_close(150), 0.17), 0.15, "c" * 64)


def _fallen(held: float = 0.0) -> AccountHistory:
    """20% below its peak, which is a trip on day 198."""

    return _account(196, 100.0, 100.0, 80.0, 80.0, held=held)


def test_one_recovery_ends_every_trip_and_counts_the_drawdown_anew(
    store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """After a full sale, while an older trip of a strategy is still open too."""

    store.trips.append(OLD)
    store.add("opened", 196)
    blocked = _monitor_account(store, _fallen())
    assert blocked.weights is None and len(blocked.open_trips) == 2
    recovery = _recover(store, _fallen())
    assert recovery.resets == tuple(
        ResetRecord(trip, _close(199), WHO.person, WHO.reason) for trip in blocked.open_trips
    )
    assert store.resets == list(recovery.resets)
    assert all(item.met for item in recovery.findings)
    state = store.log[-1]
    assert recovery.state == state
    assert (state.state, state.cause, state.session) == ("active", "recovery", _close(199))
    assert (state.person, state.reason) == (WHO.person, WHO.reason)
    assert "risk.trading_recovered session=2020-07-18 person=A. Person" in caplog.text
    after = _monitor_account(store, _fallen())
    assert after.switch == KillSwitch() and not after.open_trips
    with pytest.raises(ValueError, match="nothing blocks trading on 2020-07-18"):
        _recover(store, _fallen())


def test_a_refused_recovery_stores_nothing(store: Any) -> None:
    store.add("opened", 196)
    _monitor_account(store, _fallen())
    before = list(store.log)
    with pytest.raises(RecoveryRefused, match="our books do not match the broker's") as refused:
        _recover(store, _fallen(), books_match=False)
    assert [item.met for item in refused.value.findings].count(False) == 1
    assert store.log == before and not store.resets


def test_risky_holdings_keep_an_unrecovered_trip_open(store: Any) -> None:
    """25% each in calm ETFs carry little risk. Under a much stricter limit they do not."""

    store.add("opened", 196)
    strict = protocol.LIMITS.model_copy(update={"recovery_max_var": 0.001})
    with pytest.raises(RecoveryRefused, match=r"its drawdown is 20\.00% now"):
        _recover(store, _fallen(held=0.25), settings=strict)
    assert store.log[-1].state == "halted"
    _recover(store, _fallen(held=0.25))
    assert store.log[-1].state == "active"


def test_a_halt_by_hand_can_be_recovered_without_a_trip(store: Any) -> None:
    """The drawdown goes on, because no trip was reset."""

    history = _account(198, 100.0, 90.0)
    store.add("opened", 198)
    store.add("manual_halt", 199, "A. Person")
    assert not _recover(store, history).resets and store.log[-1].state == "active"
    assert _monitor_account(store, history).switch.drawdown == pytest.approx(0.10)


def test_a_running_liquidation_must_end_first(store: Any) -> None:
    store.add("opened", 199)
    store.add("manual_halt", 199, "A. Person")
    store.add("liquidation_started", 199, "A. Person")
    with pytest.raises(RecoveryRefused, match="liquidation is still running"):
        _recover(store, _account(199, 100.0))


def test_a_halt_between_the_check_and_the_lock_is_noticed(
    store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.add("opened", 196)
    _monitor_account(store, _fallen())
    judge = service.judge_recovery

    def interrupted(*args: Any, **options: Any) -> Any:
        store.add("reconciliation", 199)
        return judge(*args, **options)

    monkeypatch.setattr(service, "judge_recovery", interrupted)
    with pytest.raises(ValueError, match="not those that were checked"):
        _recover(store, _fallen())
    assert store.log[-1].cause == "reconciliation" and not store.resets


def test_before_the_account_is_opened_only_old_trips_are_reset(store: Any) -> None:
    store.trips.append(OLD)
    with pytest.raises(ValueError, match=r"halted on 2020-05-30, .* as of 2020-05-29"):
        _recover(store, None, day=149)
    assert _recover(store, None).state is None
    assert len(store.resets) == 1 and not store.log


def test_a_recovery_needs_the_typed_words_and_the_last_close(store: Any) -> None:
    """A calmer day in the past must not excuse what is held today."""

    store.add("opened", 196)
    _monitor_account(store, _fallen())
    for typed in ("", "resume trading", "yes"):
        with pytest.raises(ValueError, match='type exactly "RESUME TRADING"'):
            _recover(store, _fallen(), confirmation=typed)
    with pytest.raises(ValueError, match="already settled up to 2020-07-18"):
        _recover(store, _fallen(), day=197)
    assert not store.resets and store.log[-1].state == "halted"


def test_a_missing_log_or_account_is_never_taken_for_a_new_one(store: Any) -> None:
    with pytest.raises(TradingStateUnreadable):
        _recover(store, _account(199, 100.0))
    store.add("opened", 199)
    with pytest.raises(TradingStateUnreadable):
        _recover(store, None)


def _install(
    monkeypatch: pytest.MonkeyPatch,
    outcome: RiskCheck | Holdings | Recovery | Exception,
    service: str = "check_portfolio",
) -> tuple[Mock, Mock, Settings]:
    """Give the command a holding period of 10 sessions and a fake ``service`` with ``outcome``."""

    shipped = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    shorter = shipped.portfolio_optimization.model_copy(update={"holding_sessions": 10})
    settings = shipped.model_copy(update={"portfolio_optimization": shorter})
    engine, called = Mock(), Mock(side_effect=[outcome])
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(cli, service, called)
    never_opened = Mock(return_value=Mock(current=lambda: None))
    monkeypatch.setattr(cli, "TradingStateRepository", never_opened)
    return engine, called, settings


def _check(**changes: Any) -> RiskCheck:
    portfolio = _record()
    decision = _judge(**changes)
    return RiskCheck(portfolio, DecisionRecord(portfolio.portfolio_key, 1, {}, decision), True)


def _assert_reads_the_real_account(called: Mock, engine: Mock) -> None:
    given = called.call_args.kwargs["read_account"]
    assert isinstance(given, partial)
    assert (given.func, given.args) == (execution_persistence.read_account, (engine,))


def test_command_judges_the_configured_strategy_with_the_configured_limits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outcome = _check(var=0.012, switch=KillSwitch(0.88))
    engine, check, settings = _install(monkeypatch, outcome)
    assert cli.main(["check", "--as-of", "2026-12-04T16:00:00-05:00"]) == 0
    strategy = check.call_args.args[1]
    check.assert_called_once_with(
        engine,
        strategy,
        as_of=AS_OF,
        settings=settings.risk_engine,
        simulation=SimulationConfig(n_paths=10_000, n_steps=10, seed=0, antithetic=True),
        read_account=check.call_args.kwargs["read_account"],
    )
    _assert_reads_the_real_account(check, engine)
    assert strategy.symbols == settings.monte_carlo.instruments
    assert strategy.settings == settings.portfolio_optimization
    engine.dispose.assert_called_once_with()
    assert json.loads(capsys.readouterr().out) == {
        "portfolio_key": outcome.portfolio.portfolio_key,
        "as_of": "2026-12-04T21:00:00+00:00",
        "outcome": "accepted",
        "created": True,
        "var": 0.012,
        "cvar": 0.0156,
        "breaches": [],
        "warnings": ["drawdown is 12.00%, limit 15.00%, warning at 10.00%"],
    }


def test_command_fails_on_a_veto_and_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    weights = EQUAL | dict.fromkeys(EQUITY[:5], 0.0) | {"TLT": 0.30}
    _install(monkeypatch, _check(weights=weights))
    assert cli.main(["check", "--as-of", "2026-12-04T21:00:00Z"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["outcome"] == "vetoed"
    assert (printed["breaches"], printed["warnings"]) == (["TLT holds 30.00%, limit 25.00%"], [])


def test_command_succeeds_when_a_portfolio_reduces_risk(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _check(var=0.03, held=0.04))
    assert cli.main(["check", "--as-of", "2026-12-04T21:00:00Z"]) == 0


def test_command_prints_nothing_when_there_is_no_decision(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    engine, _, _ = _install(monkeypatch, ValueError("the data changed"))
    with pytest.raises(ValueError, match="the data changed"):
        cli.main(["check", "--as-of", "2026-12-04T21:00:00Z"])
    engine.dispose.assert_called_once_with()
    assert capsys.readouterr().out == ""


def _printed_trip(trip: TripRecord, session: str) -> dict[str, Any]:
    return {
        "trip_key": trip.trip_key,
        "family_key": "b" * 64,
        "session": session,
        "drawdown": trip.trip.drawdown,
    }


def test_monitor_shows_what_is_held_and_how_far_it_fell(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    holdings = Holdings("a" * 64, AS_OF, np.full(20, 0.05), KillSwitch(0.88), ())
    engine, monitor, settings = _install(monkeypatch, holdings, "monitor_holdings")
    assert cli.main(["monitor", "--as-of", "2026-12-04T16:00:00-05:00"]) == 0
    strategy = monitor.call_args.args[1]
    monitor.assert_called_once_with(
        engine,
        strategy,
        as_of=AS_OF,
        settings=settings.risk_engine,
        read_account=monitor.call_args.kwargs["read_account"],
    )
    _assert_reads_the_real_account(monitor, engine)
    assert strategy.settings == settings.portfolio_optimization
    engine.dispose.assert_called_once_with()
    assert json.loads(capsys.readouterr().out) == {
        "family_key": "a" * 64,
        "as_of": "2026-12-04T21:00:00+00:00",
        "weights": dict.fromkeys(settings.monte_carlo.instruments, 0.05),
        "blocked": False,
        "trading_state": None,
        "cancelled_orders": 0,
        "drawdown": 0.12,
        "reason": "drawdown is 12.00%, limit 15.00%, warning at 10.00%",
        "open_trips": [],
    }


def test_monitor_fails_while_a_trip_of_any_strategy_blocks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    trip = _trip(-3, 0.19)
    holdings = Holdings("a" * 64, AS_OF, None, KillSwitch(trip=trip.trip), (trip,))
    _install(monkeypatch, holdings, "monitor_holdings")
    assert cli.main(["monitor", "--as-of", "2026-12-04T21:00:00Z"]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["blocked"] is True
    assert (printed["weights"], printed["drawdown"]) == (None, 0.0)
    assert printed["reason"] == "tripped on 2026-12-01 at a drawdown of 19.00% and not reset since"
    assert printed["open_trips"] == [_printed_trip(trip, "2026-12-01T21:00:00+00:00")]


def _halted(monkeypatch: pytest.MonkeyPatch, open_orders: int) -> Mock:
    """Trading was halted by hand while ``open_orders`` orders were open; returns ``enforce``."""

    halt = StateEvent(1, "halted", "manual_halt", AS_OF, "Odd prices", "A. Person")
    monkeypatch.setattr(
        cli, "TradingStateRepository", Mock(return_value=Mock(current=lambda: halt))
    )
    enforce = Mock(return_value=(Mock(),) * open_orders)
    monkeypatch.setattr(cli, "Gate", lambda *_: Mock(enforce=enforce))
    return enforce


def test_monitor_shows_a_halt_without_a_trip_and_cancels_what_is_open(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, Holdings("a" * 64, AS_OF, None, KillSwitch(), ()), "monitor_holdings")
    enforce = _halted(monkeypatch, open_orders=2)
    assert cli.main(["monitor", "--as-of", "2026-12-04T21:00:00Z"]) == 1
    enforce.assert_called_once_with(AS_OF)
    printed = json.loads(capsys.readouterr().out)
    assert printed["blocked"] is True and printed["open_trips"] == []
    assert printed["cancelled_orders"] == 2
    assert printed["trading_state"] == {
        "state": "halted",
        "cause": "manual_halt",
        "since": "2026-12-04T21:00:00+00:00",
        "reason": "Odd prices",
        "person": "A. Person",
    }


def test_check_cancels_open_orders_if_it_is_the_first_to_find_a_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _check()
    _install(monkeypatch, result)
    enforce = _halted(monkeypatch, open_orders=1)
    cli.main(["check", "--as-of", "2026-12-04T21:00:00Z"])
    enforce.assert_called_once_with(result.portfolio.as_of)


NOW = ["--as-of", "2026-12-04T21:00:00Z"]
PERSON = ["--person", "A. Person", "--reason", "Losses reviewed"]
CONFIRM = ["--confirm", "RESUME TRADING"]


def _compare_books(monkeypatch: pytest.MonkeyPatch, differences: tuple[Difference, ...]) -> None:
    monkeypatch.setattr(cli, "Gate", lambda *_: Mock(compare_books=lambda: differences))


@pytest.mark.parametrize("match", [True, False])
def test_reset_hands_over_what_a_person_typed_and_shows_what_was_checked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], match: bool
) -> None:
    trip, findings = _trip(-3, 0.19), (RecoveryFinding(True, "SPY holds 0.00%, limit 25.00%"),)
    state = StateEvent(2, "active", "recovery", AS_OF, WHO.reason, WHO.person)
    resets = (ResetRecord(trip, AS_OF, WHO.person, WHO.reason),)
    recovery = Recovery(AS_OF, findings, resets, state)
    engine, reset, settings = _install(monkeypatch, recovery, "recover_trading")
    _compare_books(monkeypatch, () if match else (Difference("cash", Decimal(0), Decimal(5)),))
    assert cli.main(["reset", *NOW, *PERSON, *CONFIRM]) == 0
    reset.assert_called_once_with(
        engine,
        reset.call_args.args[1],
        as_of=AS_OF,
        authorization=WHO,
        confirmation="RESUME TRADING",
        books_match=match,
        settings=settings.risk_engine,
        read_account=reset.call_args.kwargs["read_account"],
    )
    _assert_reads_the_real_account(reset, engine)
    assert json.loads(capsys.readouterr().out) == {
        "recovered": True,
        "as_of": "2026-12-04T21:00:00+00:00",
        "person": "A. Person",
        "reason": "Losses reviewed",
        "findings": [{"met": True, "reason": "SPY holds 0.00%, limit 25.00%"}],
        "reset": [_printed_trip(trip, "2026-12-01T21:00:00+00:00")],
        "trading_state": {
            "state": "active",
            "cause": "recovery",
            "since": "2026-12-04T21:00:00+00:00",
            "reason": "Losses reviewed",
            "person": "A. Person",
        },
    }


def test_a_refused_reset_fails_and_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    findings = (RecoveryFinding(True, "fine"), RecoveryFinding(False, "our books do not match"))
    _install(monkeypatch, RecoveryRefused(findings), "recover_trading")
    _compare_books(monkeypatch, (Difference("cash", Decimal(0), Decimal(5)),))
    assert cli.main(["reset", *NOW, *PERSON, *CONFIRM]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "recovered": False,
        "findings": [
            {"met": True, "reason": "fine"},
            {"met": False, "reason": "our books do not match"},
        ],
    }


@pytest.mark.parametrize(
    "argv",
    [
        [],
        NOW,
        ["check"],
        ["check", "--as-of", "yesterday"],
        ["check", "--as-of", "2026-12-04T21:00:00"],
        ["monitor"],
        ["reset", *PERSON, *CONFIRM],
        ["reset", *NOW, *PERSON],
        ["reset", *NOW, *PERSON[2:], *CONFIRM],
        ["reset", *NOW, *PERSON[:2], *CONFIRM],
    ],
)
def test_command_rejects_missing_malformed_or_naive_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        cli.main(argv)
    assert failure.value.code == 2
