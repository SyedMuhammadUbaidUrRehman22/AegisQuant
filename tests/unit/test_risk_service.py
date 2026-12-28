"""What the holdings earned and the switch after it, by hand, and the command without a database."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import timedelta
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from config import load_settings
from config.settings import Settings
from monte_carlo.calibration import ReturnPanel
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.artifacts import PortfolioRecord
from portfolio_optimization.contracts import FloatArray, TargetPortfolio
from portfolio_optimization.evaluation import protocol as stage_6
from portfolio_optimization.evaluation.simulation import simulate
from risk_engine import cli
from risk_engine.artifacts import DecisionRecord, ResetRecord, TripRecord
from risk_engine.kill_switch import KillSwitch, Trip
from risk_engine.service import Holdings, RiskCheck, follow_switch, held_returns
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


def _install(
    monkeypatch: pytest.MonkeyPatch,
    outcome: RiskCheck | Holdings | ResetRecord | Exception,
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
    return engine, called, settings


def _check(**changes: Any) -> RiskCheck:
    portfolio = _record()
    decision = _judge(**changes)
    return RiskCheck(portfolio, DecisionRecord(portfolio.portfolio_key, 1, {}, decision), True)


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
    )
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
    monitor.assert_called_once_with(engine, strategy, as_of=AS_OF, settings=settings.risk_engine)
    assert strategy.settings == settings.portfolio_optimization
    engine.dispose.assert_called_once_with()
    assert json.loads(capsys.readouterr().out) == {
        "family_key": "a" * 64,
        "as_of": "2026-12-04T21:00:00+00:00",
        "weights": dict.fromkeys(settings.monte_carlo.instruments, 0.05),
        "blocked": False,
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


@pytest.mark.parametrize("still_open", [(), (_trip(-1, 0.2),)])
def test_reset_shows_what_was_reset_and_whether_another_trip_blocks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    still_open: tuple[TripRecord, ...],
) -> None:
    trip = _trip(-3, 0.19)
    record = ResetRecord(trip, AS_OF, "A. Person", "Losses reviewed")
    engine, reset, _ = _install(monkeypatch, record, "reset_kill_switch")
    repository = Mock()
    repository.return_value.open_trips.return_value = still_open
    monkeypatch.setattr(cli, "RiskRepository", repository)
    given = ["--person", "A. Person", "--reason", "Losses reviewed", "--trip", "0" * 64]
    assert cli.main(["reset", "--as-of", "2026-12-04T21:00:00Z", *given]) == 0
    reset.assert_called_once_with(
        engine,
        reset.call_args.args[1],
        as_of=AS_OF,
        person="A. Person",
        reason="Losses reviewed",
        trip_key="0" * 64,
    )
    repository.return_value.open_trips.assert_called_once_with(AS_OF)
    assert json.loads(capsys.readouterr().out) == {
        "as_of": "2026-12-04T21:00:00+00:00",
        "reset": _printed_trip(trip, "2026-12-01T21:00:00+00:00"),
        "person": "A. Person",
        "reason": "Losses reviewed",
        "blocked": bool(still_open),
        "open_trips": [_printed_trip(item, "2026-12-03T21:00:00+00:00") for item in still_open],
    }


NOW = ["--as-of", "2026-12-04T21:00:00Z"]


@pytest.mark.parametrize(
    "argv",
    [
        [],
        NOW,
        ["check"],
        ["check", "--as-of", "yesterday"],
        ["check", "--as-of", "2026-12-04T21:00:00"],
        ["monitor"],
        ["reset", "--person", "A. Person", "--reason", "Losses reviewed"],
        ["reset", *NOW, "--reason", "Losses reviewed"],
        ["reset", *NOW, "--person", "A. Person"],
    ],
)
def test_command_rejects_missing_malformed_or_naive_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        cli.main(argv)
    assert failure.value.code == 2
