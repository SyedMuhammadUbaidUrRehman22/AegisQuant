"""What the execution commands take, print and return, without a database."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest

from config import load_settings
from execution_engine import cli
from execution_engine.contracts import (
    AccountValue,
    Approval,
    Books,
    Fill,
    Order,
    OrderState,
)
from execution_engine.gate import OrderRefused, SessionResult
from execution_engine.liquidation import Liquidation, LiquidationResult
from execution_engine.market import PricesChanged
from execution_engine.reconciliation import Difference
from execution_engine.service import Settlement, Status, Submission
from risk_engine.trading_state import Authorization, StateEvent

AS_OF = datetime(2026, 12, 4, 21, tzinfo=UTC)
NOW = ["--as-of", "2026-12-04T21:00:00Z"]
WHO = ["--person", "A. Person", "--reason", "Losses reviewed"]
PERSON = Authorization("A. Person", "Losses reviewed")
SETTINGS = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
ORDER = Order(7, "buy", 100, "rebalance", "vwap", AS_OF, 100.0, "a" * 64)
ACCOUNT = AccountValue(AS_OF, Books(Decimal("99.5051"), {7: 30}), {7: Decimal("10.25")})
ACTIVE = StateEvent(0, "active", "opened", AS_OF, "first portfolio")
HALTED = StateEvent(1, "halted", "manual_halt", AS_OF, "Losses reviewed", "A. Person")
PRINTED_ACCOUNT = {
    "as_of": "2026-12-04T21:00:00+00:00",
    "value": 407.01,
    "cash": 99.51,
    "positions": {"SPY": 30},
}


@pytest.fixture(autouse=True)
def engine(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    made = MagicMock()
    monkeypatch.setattr(cli, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(cli, "create_engine", lambda *_, **__: made)
    monkeypatch.setattr(cli, "read_symbols", lambda _, ids: dict.fromkeys(ids, "SPY"))
    monkeypatch.setattr(Liquidation, "liquidation_key", property(lambda _: "c" * 64))
    return made


def _install(monkeypatch: pytest.MonkeyPatch, name: str, result: object) -> MagicMock:
    called = MagicMock(return_value=result)
    if isinstance(result, Exception):
        called.side_effect = result
    monkeypatch.setattr(cli, name, called)
    return called


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any]]:
    code = cli.main(argv)
    (line,) = capsys.readouterr().out.splitlines()
    printed: dict[str, Any] = json.loads(line)
    return code, printed


def test_submit_prints_what_was_sent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], engine: MagicMock
) -> None:
    approval = Approval("rebalance", "a" * 64, AS_OF, 0, ("accepted",))
    sent = Submission("a" * 64, ACCOUNT, (ORDER,), approval)
    called = _install(monkeypatch, "submit_portfolio", sent)
    code, printed = _run(capsys, "submit", *NOW)
    assert code == 0 and called.call_args.kwargs["as_of"] == AS_OF
    assert printed == {
        "as_of": "2026-12-04T21:00:00+00:00",
        "portfolio_key": "a" * 64,
        "approval_key": approval.approval_key,
        "orders": [
            {
                "order_key": ORDER.order_key,
                "symbol": "SPY",
                "side": "buy",
                "purpose": "rebalance",
                "quantity": 100,
                "filled": 0,
            }
        ],
    }
    engine.dispose.assert_called_once_with()


SALE = ["--symbol", "SPY", "--quantity", "5"]


@pytest.mark.parametrize(
    ("name", "argv"),
    [
        ("submit_portfolio", ["submit", *NOW]),
        ("settle_account", ["settle", *NOW]),
        ("reduce_risk", ["reduce", *NOW, *WHO, *SALE, "--confirm", "REDUCE RISK"]),
        ("liquidate", ["liquidate", *NOW, *WHO, "--confirm", "LIQUIDATE EVERYTHING"]),
    ],
)
def test_a_refusal_says_why_and_returns_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    engine: MagicMock,
    name: str,
    argv: list[str],
) -> None:
    for refusal in (OrderRefused("trading is halted"), PricesChanged("SPY from 100 to 50")):
        _install(monkeypatch, name, refusal)
        assert _run(capsys, *argv) == (1, {"refused": str(refusal)})
    assert engine.dispose.call_count == 2


def test_settle_sums_up_every_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fill = Fill(ORDER.order_key, 7, "buy", AS_OF, 0, 30, Decimal("10.25"), 10.0)
    taken_back = OrderState(ORDER, 30, "cancelled")
    first = SessionResult(ACTIVE, (fill, fill), (), ACCOUNT, ())
    second = SessionResult(HALTED, (fill,), (), ACCOUNT, (Difference("position 7", 30, 29),))
    ended = LiquidationResult("c" * 64, AS_OF, "failed", "5 sessions passed", 307.504, None)
    done = Settlement(ACCOUNT, HALTED, (first, second), (taken_back,), ended)
    called = _install(monkeypatch, "settle_account", done)
    code, printed = _run(capsys, "settle", *NOW)
    assert code == 1 and called.call_args.kwargs["calendar"].code == "XNYS"
    assert printed == PRINTED_ACCOUNT | {
        "state": "halted",
        "cause": "manual_halt",
        "reason": "Losses reviewed",
        "since": "2026-12-04T21:00:00+00:00",
        "sessions": ["2026-12-04T21:00:00+00:00"] * 2,
        "fills": 3,
        "cancelled": [ORDER.order_key],
        "differences": ["position 7: 30 in our books, 29 at the broker"],
        "liquidation": {
            "liquidation_key": "c" * 64,
            "outcome": "failed",
            "reason": "5 sessions passed",
            "gross": 307.5,
        },
    }
    _install(monkeypatch, "settle_account", Settlement(ACCOUNT, ACTIVE, (first,), (), None))
    assert _run(capsys, "settle", *NOW)[0] == 0


def test_status_shows_a_running_liquidation_and_returns_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = SETTINGS.execution_engine.liquidation
    running = Liquidation(AS_OF, PERSON, policy, {7: 30}, 307.5, None)
    state = StateEvent(2, "liquidating", "liquidation_started", AS_OF, "Crash", "A. Person")
    _install(monkeypatch, "read_status", Status(state, ACCOUNT, (OrderState(ORDER, 30),), running))
    code, printed = _run(capsys, "status")
    assert code == 1
    assert (printed["state"], printed["cause"]) == ("liquidating", "liquidation_started")
    assert {key: printed[key] for key in PRINTED_ACCOUNT} == PRINTED_ACCOUNT
    assert [(item["symbol"], item["filled"]) for item in printed["open_orders"]] == [("SPY", 30)]
    assert printed["liquidation"] == {
        "liquidation_key": "c" * 64,
        "since": "2026-12-04T21:00:00+00:00",
        "gross": 307.5,
        "person": "A. Person",
        "reason": "Losses reviewed",
    }


def test_status_is_0_only_while_trading_is_active(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install(monkeypatch, "read_status", Status(None, None, (), None))
    code, printed = _run(capsys, "status")
    assert (code, printed["state"], printed["value"], printed["positions"]) == (1, None, None, {})
    _install(monkeypatch, "read_status", Status(ACTIVE, ACCOUNT, (), None))
    assert _run(capsys, "status")[0] == 0


def test_emergency_commands_hand_over_who_why_and_the_confirmation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    halt = _install(monkeypatch, "halt_trading", (OrderState(ORDER, 0, "cancelled"),))
    code, printed = _run(capsys, "halt", *WHO)
    assert code == 0 and halt.call_args.kwargs["authorization"] == PERSON
    assert (printed["state"], printed["cancelled"]) == ("halted", [ORDER.order_key])

    approval = Approval("risk_reduction", "d" * 64, AS_OF, 1, ("VaR falls",), PERSON)
    reduce = _install(monkeypatch, "reduce_risk", approval)
    code, printed = _run(capsys, "reduce", *NOW, *WHO, *SALE, "--confirm", "REDUCE RISK")
    given = reduce.call_args.kwargs
    assert (given["symbol"], given["quantity"]) == ("SPY", 5)
    assert (given["confirmation"], given["authorization"]) == ("REDUCE RISK", PERSON)
    assert code == 0 and printed["findings"] == ["VaR falls"]

    policy = SETTINGS.execution_engine.liquidation
    started = Liquidation(AS_OF, PERSON, policy, {7: 30}, 307.5, None)
    liquidate = _install(monkeypatch, "liquidate", started)
    code, printed = _run(capsys, "liquidate", *NOW, *WHO, "--confirm", "LIQUIDATE EVERYTHING")
    given = liquidate.call_args.kwargs
    assert (given["confirmation"], given["authorization"]) == ("LIQUIDATE EVERYTHING", PERSON)
    assert (code, printed["state"], printed["var"]) == (0, "liquidating", None)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["submit"],
        ["submit", "--as-of", "2026-12-04T21:00:00"],
        ["settle", "--as-of", "yesterday"],
        ["halt", "--person", "A. Person"],
        ["halt", "--reason", "Losses reviewed"],
        ["reduce", *NOW, *WHO, *SALE],
        ["reduce", *NOW, *WHO, "--symbol", "SPY", "--quantity", "1.5", "--confirm", "x"],
        ["liquidate", *NOW, *WHO],
        ["liquidate", *NOW, "--reason", "Crash", "--confirm", "x"],
    ],
)
def test_missing_or_malformed_arguments_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        cli.main(argv)
    assert failure.value.code == 2
