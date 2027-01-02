"""The rule that stands in for a person: when it acts, and how much it wants to sell."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from backtesting.harness import recovery
from backtesting.harness.recovery import shares_to_sell, stand_in
from config import load_settings
from execution_engine.contracts import AccountValue, Books

SETTINGS = load_settings("dev", environ={})
TRIP = datetime(2024, 1, 2, 21, tzinfo=UTC)
SESSIONS = [TRIP + timedelta(days=day) for day in range(-1, 80)]
ACCOUNT = AccountValue(TRIP, Books(Decimal(100), {}), {})


def _account(cash: int, **held: tuple[int, str]) -> AccountValue:
    """``held`` are shares and prices, under names that end in the instrument id."""

    ids = {int(name[1:]): value for name, value in held.items()}
    return AccountValue(
        TRIP,
        Books(Decimal(cash), {item: count for item, (count, _) in ids.items()}),
        {item: Decimal(price) for item, (_, price) in ids.items()},
    )


def test_only_what_is_above_the_limit_is_sold_down_to_the_target() -> None:
    # Worth 1000: 30%, exactly 25%, and 26% at an uneven price.
    account = _account(190, i7=(30, "10"), i8=(25, "10"), i9=(20, "13"))
    # 22.5% are 225 dollars: 22 shares of 10 dollars, and 17 of 13 dollars.
    assert shares_to_sell(account, 0.25, 0.9) == {7: 8, 9: 3}
    assert shares_to_sell(account, 0.30, 0.9) == {}
    assert shares_to_sell(ACCOUNT, 0.25, 0.9) == {}


def _stored(
    monkeypatch: pytest.MonkeyPatch, state: str | None, *, trips: tuple[datetime, ...] = ()
) -> list[str]:
    """Pretend that this is stored. Returns what the rule asked the engine for."""

    status = SimpleNamespace(
        state=None if state is None else SimpleNamespace(state=state, reason="as stored"),
        account=ACCOUNT,
        open_orders=(),
    )
    asked: list[str] = []
    replaced: dict[str, Any] = {
        "read_status": lambda *_: status,
        "read_account": lambda *_: SimpleNamespace(sessions=SESSIONS),
        "RiskRepository": lambda _: SimpleNamespace(
            open_trips=lambda _: tuple(SimpleNamespace(session=session) for session in trips)
        ),
        "Gate": lambda *_: SimpleNamespace(compare_books=lambda: ()),
        "recover_trading": lambda *_, **options: asked.append(options["authorization"].reason),
    }
    for name, fake in replaced.items():
        monkeypatch.setattr(recovery, name, fake)
    return asked


def _ask(sessions_after_the_trip: int) -> str | None:
    as_of = TRIP + timedelta(days=sessions_after_the_trip)
    nothing: Any = None
    return stand_in(nothing, nothing, SETTINGS, as_of)


def test_the_rule_waits_for_63_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _stored(monkeypatch, "halted", trips=(TRIP,))
    assert _ask(62) == "trading was halted 62 sessions ago: as stored"
    assert not asked
    assert _ask(63) is None
    assert asked == ["63 sessions have passed since the trip"]


def test_the_newest_trip_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _stored(monkeypatch, "halted", trips=(TRIP, TRIP + timedelta(days=5)))
    assert _ask(67) == "trading was halted 62 sessions ago: as stored"
    assert _ask(68) is None
    assert len(asked) == 1


def test_an_active_account_needs_no_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _stored(monkeypatch, "active")
    assert _ask(63) is None
    assert not asked


@pytest.mark.parametrize("state", ["halted", "liquidating"])
def test_the_rule_does_not_end_another_halt(monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    asked = _stored(monkeypatch, state)
    with pytest.raises(RuntimeError, match=f"trading is {state}: as stored"):
        _ask(63)
    assert not asked


def test_nothing_can_be_recovered_before_the_account_is_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stored(monkeypatch, None)
    with pytest.raises(ValueError, match="never opened"):
        _ask(63)
