"""The daily monitor and the recovery after a trip of the kill switch, on PostgreSQL."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from sqlalchemy import Engine

from portfolio_optimization import cli as portfolio_cli
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.persistence import PortfolioRepository
from portfolio_optimization.service import Strategy
from risk_engine import cli as risk_cli
from risk_engine.account import ACCOUNT_KEY, AccountHistory
from risk_engine.artifacts import ResetRecord
from risk_engine.persistence import RiskRepository, TradingStateRepository
from risk_engine.service import Holdings, Recovery, monitor_holdings, recover_trading
from risk_engine.tables import kill_switch_resets, kill_switch_trips
from risk_engine.trading_state import Authorization
from tests.integration.test_stage5_calibration import _bar_end
from tests.integration.test_stage5_scenarios import _count
from tests.integration.test_stage7_decisions import _edit
from tests.integration.test_stage7_service import (
    SETTINGS,
    _broken,
    _check,
    _closes,
    _configure_commands,
    _decide,
    _fall,
    _noise,
    _optimize,
    _store_all,
    _strategy,
)

pytestmark = pytest.mark.database


def _monitor(engine: Engine, strategy: Strategy, session: int) -> Holdings:
    return monitor_holdings(
        engine, strategy, as_of=_bar_end(session), settings=SETTINGS.risk_engine
    )


def _reset(
    engine: Engine, strategy: Strategy, session: int, reason: str = "Losses reviewed"
) -> Recovery:
    """Before the account is opened nothing is really held, so every old trip is resolved."""

    return recover_trading(
        engine,
        strategy,
        as_of=_bar_end(session),
        authorization=Authorization("A. Person", reason),
        confirmation="RESUME TRADING",
        books_match=True,
        settings=SETTINGS.risk_engine,
        read_account=lambda _: None,
    )


def _moving(*periods: tuple[int, int, float]) -> FloatArray:
    """All ETFs gain about ``daily`` from session ``first`` to ``last``, otherwise only noise."""

    returns = _noise(seed=1)
    for first, last, daily in periods:
        returns[first - 1 : last] = _noise(2, last - first + 1, 0.002) + daily
    return returns


def test_a_loss_between_two_runs_is_found_after_it_was_recovered(
    clean_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """All ETFs lose about 18% in sessions 171 to 210 and gain it back until 250."""

    returns = _moving((171, 210, -0.005), (211, 250, 0.005))
    _store_all(clean_engine, returns)
    strategy = _strategy()
    first = _optimize(clean_engine, strategy, 160).record
    assert _check(clean_engine, strategy, 160).record.decision.outcome == "accepted"
    falls = dict(zip(range(162, 256), _fall(returns, first.target.weights, 162, 255), strict=True))
    tripped = next(day for day, fall in falls.items() if fall > 0.15)

    assert not _monitor(clean_engine, strategy, 165).open_trips
    late = _monitor(clean_engine, strategy, 255)
    assert late.switch.drawdown == pytest.approx(falls[255], rel=1e-9) and falls[255] < 0.02
    (trip,) = late.open_trips
    assert trip.session == _bar_end(tripped)
    assert trip.trip.drawdown == pytest.approx(falls[tripped], rel=1e-9)
    assert _broken(_decide(clean_engine, strategy, 255)) == ["kill_switch"]

    # A run on every day finds the same trip, warns before it, and stores it once.
    _edit(clean_engine, kill_switch_trips.delete())
    caplog.clear()
    warned = [day for day, fall in falls.items() if 0.10 < fall <= 0.15 and day < tripped]
    assert warned
    for day in range(warned[0] - 1, tripped + 3):
        caplog.clear()
        daily = _monitor(clean_engine, strategy, day)
        assert daily.switch.drawdown == pytest.approx(falls[day], rel=1e-9)
        assert daily.open_trips == (() if day < tripped else (trip,))
        assert ("risk.warning rule=kill_switch" in caplog.text) is (day in warned)
        assert ("risk.kill_switch_tripped" in caplog.text) is (day == tripped)
        assert ("risk.breached rule=kill_switch" in caplog.text) is (day >= tripped)
    assert _count(clean_engine, kill_switch_trips) == 1


def test_monitor_shows_what_the_strategy_holds(clean_engine: Engine) -> None:
    returns = _noise(seed=1, sessions=200)
    _store_all(clean_engine, returns)
    strategy = _strategy()
    empty = _monitor(clean_engine, strategy, 165)
    assert empty.weights is None and empty.switch.drawdown == 0

    # A portfolio is bought one session after its cutoff, and only if it was accepted.
    bought = _optimize(clean_engine, strategy, 170).record
    before = _monitor(clean_engine, strategy, 170)
    assert before.weights is None and before.as_of == _bar_end(170)
    with pytest.raises(ValueError, match="for 2024-06-19 has not been judged"):
        _monitor(clean_engine, strategy, 171)
    assert _check(clean_engine, strategy, 170).record.decision.outcome == "accepted"
    held = _monitor(clean_engine, strategy, 180)
    assert held.weights is not None and held.family_key == bought.family_key
    target = bought.target.weights
    value = target * np.exp(returns[171:180].sum(axis=0))
    np.testing.assert_allclose(held.weights, value / value.sum(), rtol=1e-12)
    assert held.switch.drawdown == pytest.approx(_fall(returns, target, 172, 180)[-1], rel=1e-9)


def test_only_a_recovery_by_a_person_ends_the_block(
    clean_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """Two falls of about 18%, in sessions 171 to 210 and 251 to 290."""

    _store_all(clean_engine, _moving((171, 210, -0.005), (251, 290, -0.005)))
    strategy, risk = _strategy(), RiskRepository(clean_engine)
    assert _decide(clean_engine, strategy, 160).outcome == "accepted"
    with pytest.raises(ValueError, match="nothing blocks trading on 2024-07-09"):
        _reset(clean_engine, strategy, 190)
    (trip,) = _monitor(clean_engine, strategy, 215).open_trips
    assert _broken(_decide(clean_engine, strategy, 215)) == ["kill_switch"]
    with pytest.raises(ValueError, match="cannot recover as of 2024-06-19"):
        _reset(clean_engine, strategy, 170)
    assert _count(clean_engine, kill_switch_resets) == 0

    # The strategy may have been changed since. Its new version can still end the old block.
    recovery = _reset(clean_engine, _strategy(risk_aversion=3.0), 220)
    assert recovery.resets == (ResetRecord(trip, _bar_end(220), "A. Person", "Losses reviewed"),)
    assert recovery.state is None
    assert (
        f"risk.kill_switch_reset trip={trip.trip_key} session=2024-08-08 person=A. Person "
        "reason=Losses reviewed"
    ) in caplog.text
    with pytest.raises(ValueError, match="nothing blocks trading on 2024-08-08"):
        _reset(clean_engine, strategy, 220)
    now = _monitor(clean_engine, strategy, 220)
    assert now.switch.drawdown == 0 and not now.open_trips

    # Drawdown is counted from the reset, so only the second fall trips the switch again.
    assert _decide(clean_engine, strategy, 235).outcome == "accepted"
    assert not _monitor(clean_engine, strategy, 250).open_trips
    (second,) = _monitor(clean_engine, strategy, 295).open_trips
    assert _bar_end(251) < second.session <= _bar_end(290)
    assert _broken(_decide(clean_engine, strategy, 295)) == ["kill_switch"]
    _reset(clean_engine, strategy, 296, reason="Second fall reviewed")
    assert _decide(clean_engine, strategy, 310).outcome == "accepted"
    assert risk.latest_event(second.family_key, _bar_end(310)) == ResetRecord(
        second, _bar_end(296), "A. Person", "Second fall reviewed"
    )
    # Neither reset changed an old veto.
    for session in (215, 295):
        assert _check(clean_engine, strategy, session).record.decision.outcome == "vetoed"


def test_one_recovery_ends_several_trips(clean_engine: Engine) -> None:
    _store_all(clean_engine, _moving((171, 230, -0.005)))
    one, other = _strategy(), _strategy(risk_aversion=4.0)
    assert _decide(clean_engine, one, 160).outcome == "accepted"
    assert _decide(clean_engine, other, 178).outcome == "accepted"
    (early,) = _monitor(clean_engine, one, 235).open_trips
    known, late = _monitor(clean_engine, other, 235).open_trips
    assert known == early and early.session < late.session
    assert _monitor(clean_engine, one, 235).switch.trip == late.trip

    recovery = _reset(clean_engine, one, 240, reason="Both reviewed")
    assert [record.trip for record in recovery.resets] == [early, late]
    assert _count(clean_engine, kill_switch_resets) == 2
    for strategy in (one, other):
        now = _monitor(clean_engine, strategy, 240)
        assert not now.open_trips and now.switch.drawdown == 0


def test_commands_follow_the_account_and_recover_trading(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The account holds equal parts of all ETFs. After ten bad days everything is sold."""

    closes = _closes()
    returns = _noise(seed=1, sessions=len(closes), volatility=0.002)
    returns[-20:-10] -= 0.02
    _configure_commands(clean_engine, database_url, monkeypatch, returns)
    bought, now = "2026-10-30T20:00:00Z", "2026-12-04T21:00:00Z"
    first = closes.index(datetime.fromisoformat(bought))
    growth = np.exp(returns[first + 1 :].mean(axis=1).cumsum())
    values = 1e6 * np.concatenate([[1.0], growth])
    held = {"share": 1.0}

    def read_account(_: Engine, as_of: datetime) -> AccountHistory | None:
        """The account from ``bought`` on. Storing and trading it have their own tests."""

        known = tuple(close for close in closes[first:] if close <= as_of)
        if not known or not TradingStateRepository(clean_engine).current():
            return None
        value = float(values[len(known) - 1])
        invested = held["share"] * value
        positions = {item: invested / len(ids) for item in ids} if invested else {}
        return AccountHistory(known, values[: len(known)], positions, value - invested)

    monkeypatch.setattr(risk_cli, "read_account", read_account)
    monkeypatch.setattr(
        risk_cli, "Gate", lambda *_: Mock(compare_books=tuple, enforce=lambda _: ())
    )

    def run(command: str, as_of: str, *arguments: str, code: int = 0) -> dict[str, Any]:
        assert risk_cli.main([command, "--as-of", as_of, *arguments]) == code
        printed: dict[str, Any] = json.loads(capsys.readouterr().out)
        return printed

    assert portfolio_cli.main(["--as-of", bought]) == 0
    optimized = json.loads(capsys.readouterr().out)
    stored = PortfolioRepository(clean_engine).load(optimized["portfolio_key"])
    ids = stored.problem.instrument_ids
    run("check", bought)
    # Accepted but never sent: without an account nothing is held.
    monitored = run("monitor", now)
    assert (monitored["weights"], monitored["trading_state"]) == (None, None)
    with TradingStateRepository(clean_engine).locked() as locked:
        locked.append("opened", closes[first], "The account was opened")
    assert run("monitor", bought)["trading_state"]["state"] == "active"

    blocked = run("monitor", now, code=1)
    (trip,) = blocked["open_trips"]
    assert blocked["blocked"] and trip["family_key"] == ACCOUNT_KEY
    assert blocked["trading_state"]["cause"] == "kill_switch"
    assert sum(blocked["weights"].values()) == pytest.approx(1, abs=1e-5)
    assert blocked["drawdown"] > 0.15 and trip["drawdown"] > 0.15

    person = ("--person", "A. Person", "--reason", "Losses reviewed")
    confirmed = (*person, "--confirm", "RESUME TRADING")
    # The close of December 7 is missing, so nobody knows how large the loss is by then.
    for command in (["monitor"], ["reset", *confirmed]):
        with pytest.raises(ValueError, match="1 sessions disagree with the XNYS calendar"):
            risk_cli.main([*command, "--as-of", "2026-12-07T21:00:00Z"])
    with pytest.raises(ValueError, match="to confirm, type exactly"):
        risk_cli.main(["reset", "--as-of", now, *person, "--confirm", "yes"])
    refused = run("reset", now, *confirmed, code=1)
    assert not refused["recovered"] and not refused["findings"][0]["met"]
    assert _count(clean_engine, kill_switch_resets) == 0
    assert run("monitor", now, code=1)["trading_state"]["state"] == "halted"

    held["share"] = 0.0
    recovered = run("reset", now, *confirmed)
    assert recovered["recovered"] and recovered["reset"] == [trip]
    assert recovered["trading_state"]["cause"] == "recovery"
    after = run("monitor", now)
    assert (after["blocked"], after["drawdown"], after["open_trips"]) == (False, 0.0, [])
    assert after["trading_state"]["state"] == "active"
