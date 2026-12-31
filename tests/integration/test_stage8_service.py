"""Stored returns and bars -> portfolio -> decision -> orders -> fills, a crash and a recovery."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from functools import partial
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine, insert

from data_pipeline.schema.tables import ingestion_runs, ohlcv_bars
from execution_engine import cli
from execution_engine.contracts import Approval, Fill, OrderState, measure_slippage, to_money
from execution_engine.gate import OrderRefused
from execution_engine.persistence import ExecutionRepository, read_account
from execution_engine.service import (
    Settlement,
    Submission,
    liquidate,
    read_status,
    reduce_risk,
    settle_account,
    strategy_measure,
    submit_portfolio,
)
from monte_carlo.service import resolve_instruments
from portfolio_optimization import cli as portfolio_cli
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.service import Strategy, run_portfolio
from risk_engine import cli as risk_cli
from risk_engine.account import ACCOUNT_KEY
from risk_engine.contracts import RiskDecision
from risk_engine.persistence import RiskRepository
from risk_engine.service import check_portfolio, recover_trading
from risk_engine.trading_state import Authorization
from tests.integration.test_stage3_materialization import _bar_end
from tests.integration.test_stage5_scenarios import _instruments
from tests.integration.test_stage6_service import _store_returns
from tests.integration.test_stage7_service import (
    SETTINGS,
    SIMULATION,
    SYMBOLS,
    _closes,
    _configure_commands,
    _noise,
    _strategy,
)

pytestmark = pytest.mark.database
EXECUTION, RISK = SETTINGS.execution_engine, SETTINGS.risk_engine
PERSON = Authorization("A. Person", "Losses reviewed")
# The first three ETFs fill at once. Of the others, the account can buy at most 120 shares a session
# and wants more than 1,200, so these orders stay open for more than ten sessions.
VOLUMES = (1_000_000, 1_000_000, 1_000_000, 1_200, 1_200, 1_200)


def _store_bars(
    engine: Engine,
    ids: Sequence[int],
    sessions: Sequence[datetime],
    returns: FloatArray,
    volumes: Sequence[int] = VOLUMES,
) -> FloatArray:
    """Bars that start at $100 and open at the close before. Returns the closes."""

    closes = np.round(100 * np.exp(np.cumsum(returns, axis=0)), 2)
    opens = np.vstack([np.full(len(ids), 100.0), closes[:-1]])
    run_id = uuid4()
    rows: list[dict[str, Any]] = []
    for day, session in enumerate(sessions):
        for column, instrument_id in enumerate(ids):
            first, last = (Decimal(str(prices[day, column])) for prices in (opens, closes))
            rows.append(
                {
                    "instrument_id": instrument_id,
                    "interval_code": "1d",
                    "bar_start_at": session - timedelta(hours=6, minutes=30),
                    "bar_end_at": session,
                    "session_date": session.date(),
                    "open": first,
                    "high": max(first, last),
                    "low": min(first, last),
                    "close": last,
                    "adjusted_close": last,
                    "volume": volumes[column],
                    "source_name": "fixture",
                    "ingestion_run_id": run_id,
                    "contract_version": 1,
                }
            )
    with engine.begin() as connection:
        connection.execute(
            insert(ingestion_runs).values(
                run_id=run_id,
                batch_id=uuid4(),
                instrument_id=ids[0],
                source_name="fixture",
                source_symbol="fixture",
                interval_code="1d",
                requested_start=sessions[0].date(),
                requested_end=sessions[-1].date() + timedelta(days=1),
                status="succeeded",
                started_at=sessions[0],
                completed_at=sessions[0],
                adapter_version="test",
                provider_library_version="test",
                calendar_library_version="test",
                contract_version=1,
                python_version="3.12",
                code_version="test",
                git_dirty=False,
                request_parameters={},
            )
        )
        connection.execute(insert(ohlcv_bars), rows)
    return closes


def _decide(engine: Engine, strategy: Strategy, session: int) -> RiskDecision:
    """Optimize from what the account really holds, and judge it, as the two commands do."""

    read = partial(read_account, engine)

    def held(cutoff: datetime, ids: tuple[int, ...]) -> FloatArray | None:
        account = read(cutoff)
        return None if account is None else account.weights(ids)

    as_of = _bar_end(session)
    is_accepted = RiskRepository(engine).is_accepted
    run_portfolio(engine, strategy, as_of=as_of, is_accepted=is_accepted, held_weights=held)
    checked = check_portfolio(
        engine, strategy, as_of=as_of, settings=RISK, simulation=SIMULATION, read_account=read
    )
    return checked.record.decision


def _submit(engine: Engine, strategy: Strategy, session: int) -> Submission:
    return submit_portfolio(
        engine, strategy, as_of=_bar_end(session), settings=EXECUTION, risk_settings=RISK
    )


def _settle(engine: Engine, strategy: Strategy, session: int) -> Settlement:
    return settle_account(
        engine,
        as_of=_bar_end(session),
        calendar=None,
        settings=EXECUTION,
        risk_settings=RISK,
        measure_at=strategy_measure(engine, strategy, RISK),
    )


def _reduce_spy(engine: Engine, strategy: Strategy, session: int, quantity: int) -> Approval:
    return reduce_risk(
        engine,
        strategy,
        as_of=_bar_end(session),
        symbol="SPY",
        quantity=quantity,
        authorization=PERSON,
        confirmation="REDUCE RISK",
        settings=EXECUTION,
        risk_settings=RISK,
    )


def _orders(engine: Engine) -> list[tuple[OrderState, tuple[Fill, ...]]]:
    """Every stored order with its fills."""

    with engine.connect() as connection:
        repository = ExecutionRepository(connection)
        return [(item, repository.fills(item.order.order_key)) for item in repository.orders()]


def test_from_weights_to_fills_through_a_crash_and_back(
    clean_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """The exit test. All ETFs fall by about 4% a day from session 162 to 169.

    About half of the account is invested, so it is more than 15% below its peak at the close of
    session 168. Three orders of the first purchase are still open then.
    """

    caplog.set_level(logging.INFO)
    returns = _noise(seed=1, sessions=180)
    returns[161:169] = -0.04
    ids = _instruments(clean_engine, *SYMBOLS)
    sessions = [_bar_end(session) for session in range(1, len(returns) + 1)]
    _store_returns(clean_engine, ids, sessions, returns)
    closes = _store_bars(clean_engine, ids, sessions, returns)
    strategy, risk = _strategy(), RiskRepository(clean_engine)

    # Accepted weights become orders, and no portfolio is sent twice.
    assert _decide(clean_engine, strategy, 160).outcome == "accepted"
    sent = _submit(clean_engine, strategy, 160)
    assert sent.account.value == EXECUTION.starting_cash and len(sent.orders) == len(SYMBOLS)
    with pytest.raises(OrderRefused):
        _submit(clean_engine, strategy, 160)

    # Orders become fills with a cost, and cash and positions add up to the cent.
    done = _settle(clean_engine, strategy, 161)
    orders = _orders(clean_engine)
    filled = {item.order.instrument_id for item, _ in orders if item.status == "filled"}
    assert filled == set(ids[:3]) and all(fills for _, fills in orders)
    books = done.account.books
    paid = sum(fill.quantity * fill.price for _, fills in orders for fill in fills)
    assert books.cash == EXECUTION.starting_cash - paid
    assert books.positions == {item.order.instrument_id: item.filled for item, _ in orders}
    worth = sum(
        count * to_money(closes[160, ids.index(item)]) for item, count in books.positions.items()
    )
    assert done.account.value == books.cash + worth
    for item, fills in orders:
        slippage = measure_slippage(item.order, fills)
        assert 0 < slippage.cost < 0.01
        assert (
            f"order={item.order.order_key} side=buy filled={item.filled}/{item.order.quantity} "
            f"status={item.status} cost_bps={slippage.cost * 10_000:.2f}"
        ) in caplog.text

    # Nobody ran the command during the crash. The orders still stop at the close of session 168.
    assert done.state.state == "active"
    crash = _settle(clean_engine, strategy, 171)
    assert [bool(item.fills) for item in crash.sessions] == [True] * 7 + [False] * 3
    assert (crash.state.state, crash.state.cause) == ("halted", "kill_switch")
    (trip,) = risk.open_trips(_bar_end(171))
    assert (trip.family_key, trip.session) == (ACCOUNT_KEY, _bar_end(168))
    assert {item.order.instrument_id for item in crash.cancelled} == set(ids[3:])
    assert not read_status(clean_engine).open_orders
    # What was held at the trip is kept.
    held = dict(crash.sessions[6].value.books.positions)
    assert crash.account.books.positions == held and held.keys() == set(ids)

    # The next portfolio is vetoed, and the gate refuses it too.
    broken = {check.rule for check in _decide(clean_engine, strategy, 171).breaches}
    assert "kill_switch" in broken
    with pytest.raises(OrderRefused):
        _submit(clean_engine, strategy, 171)

    # A person may sell a part of what is held once, but never more than is held.
    with pytest.raises(OrderRefused):
        _reduce_spy(clean_engine, strategy, 171, held[ids[0]] + 1)
    assert _reduce_spy(clean_engine, strategy, 171, 100).authorization == PERSON
    with pytest.raises(OrderRefused):
        _reduce_spy(clean_engine, strategy, 171, 100)
    reduced = _settle(clean_engine, strategy, 172)
    assert reduced.account.books.positions == held | {ids[0]: held[ids[0]] - 100}
    assert reduced.state.state == "halted"

    # The emergency sells everything that is left, over several sessions.
    started = liquidate(
        clean_engine,
        as_of=_bar_end(172),
        authorization=PERSON,
        confirmation="LIQUIDATE EVERYTHING",
        settings=EXECUTION,
        calendar=None,
        measure_at=strategy_measure(clean_engine, strategy, RISK),
    )
    assert started.before is not None and 0 < started.before.var < started.gross
    assert read_status(clean_engine).liquidation == started
    first_day = _settle(clean_engine, strategy, 173)
    assert first_day.ended is None and first_day.state.state == "liquidating"
    assert first_day.account.books.positions.keys() == set(ids[3:])
    sold = _settle(clean_engine, strategy, 177)
    assert sold.ended is not None and sold.ended.outcome == "completed"
    assert (sold.state.state, sold.state.cause) == ("halted", "liquidation_completed")
    assert sold.account.books.positions == {} and sold.account.value == sold.account.books.cash
    assert read_status(clean_engine).liquidation is None

    # Nothing is at risk any more, so a person can let trading go on. The old loss does not trip
    # the switch again.
    recovery = recover_trading(
        clean_engine,
        strategy,
        as_of=_bar_end(177),
        authorization=PERSON,
        confirmation="RESUME TRADING",
        books_match=True,
        settings=RISK,
        read_account=partial(read_account, clean_engine),
    )
    assert recovery.state is not None and recovery.state.state == "active"
    assert not risk.open_trips(_bar_end(177))
    assert _settle(clean_engine, strategy, 178).state.state == "active"


def test_commands_lead_from_a_portfolio_to_positions_and_a_halt(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The portfolio is of Wednesday, December 2. On Sunday two sessions are settled at once."""

    closes = _closes()
    returns = _noise(1, len(closes))
    settings = _configure_commands(clean_engine, database_url, monkeypatch, returns)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_engine", lambda *_, **__: create_engine(database_url))
    ids = tuple(resolve_instruments(clean_engine, SYMBOLS).values())
    _store_bars(clean_engine, ids, closes, returns, (1_000_000,) * len(ids))

    def run(main: Any, *argv: str) -> tuple[int, dict[str, Any]]:
        code = main(argv)
        return code, json.loads(capsys.readouterr().out)

    wednesday = ("--as-of", "2026-12-02T21:00:00Z")
    sunday = ("--as-of", "2026-12-06T12:00:00Z")
    code, printed = run(cli.main, "status")
    assert (code, printed["state"]) == (1, None)
    assert run(portfolio_cli.main, *wednesday)[0] == 0
    code, printed = run(cli.main, "submit", *wednesday)
    assert code == 1 and printed.keys() == {"refused"}
    assert run(risk_cli.main, "check", *wednesday)[0] == 0
    code, printed = run(cli.main, "submit", *wednesday)
    assert code == 0 and {item["symbol"] for item in printed["orders"]} == set(SYMBOLS)

    code, printed = run(cli.main, "settle", *sunday)
    assert code == 0 and printed["sessions"] == [item.isoformat() for item in closes[-2:]]
    assert (printed["as_of"], printed["state"]) == (closes[-1].isoformat(), "active")
    assert printed["positions"].keys() == set(SYMBOLS) and printed["fills"] > 0
    assert run(cli.main, "settle", *sunday)[1]["sessions"] == []

    halted = run(cli.main, "halt", "--person", "A. Person", "--reason", "Holiday")
    assert halted[0] == 0
    code, printed = run(cli.main, "status")
    assert (code, printed["state"], printed["cause"]) == (1, "halted", "manual_halt")
    assert printed["open_orders"] == [] and printed["positions"].keys() == set(SYMBOLS)
