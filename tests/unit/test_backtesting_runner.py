"""What a run is made of, and how it describes what the stages returned."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

from backtesting.harness import runner
from backtesting.harness.runner import Backtest, protocol_dates
from config import load_settings

DAY = datetime(2024, 1, 2, 21, tzinfo=UTC)
DATES = tuple(DAY + timedelta(days=30 * number) for number in range(3))
END = DATES[-1] + timedelta(days=30)


def _backtest(dates: tuple[datetime, ...] = DATES, end: datetime = END) -> Backtest:
    engine: Any = None
    return Backtest(engine, load_settings("dev", environ={}), dates=dates, end=end)


def test_the_run_covers_the_dates_of_the_protocol() -> None:
    dates, end = protocol_dates()
    assert len(dates) == 166
    assert [close.date() for close in (dates[0], dates[-1], end)] == [
        date(2013, 1, 3),
        date(2026, 10, 14),
        date(2026, 11, 13),
    ]
    _backtest(dates, end)


@pytest.mark.parametrize(
    ("dates", "end"),
    [((), END), (DATES[::-1], END), (DATES[:1] * 2, END), (DATES, DATES[-1])],
    ids=["none", "backwards", "twice", "nothing after the last"],
)
def test_impossible_dates_are_refused(dates: tuple[datetime, ...], end: datetime) -> None:
    with pytest.raises(ValueError, match="decision dates in order, and an end after the last"):
        _backtest(dates, end)


def _regimes(monkeypatch: pytest.MonkeyPatch, *instruments: Any) -> runner.Result:
    done = SimpleNamespace(instruments=instruments)
    monkeypatch.setattr(runner, "materialize_regimes", lambda *_, **__: done)
    return _backtest()._regimes(DATES[1])


def _instrument(symbol: str, *refits: tuple[datetime, str], error: str | None = None) -> Any:
    return SimpleNamespace(
        symbol=symbol,
        error=error,
        refits=[SimpleNamespace(cutoff=day, status=status) for day, status in refits],
    )


def test_only_a_refit_that_failed_since_the_last_date_is_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before, since = DATES[0], DATES[0] + timedelta(days=1)
    good = _instrument("SPY", (before, "fallback"), (since, "fitted"), (DATES[1], "existing"))
    assert _regimes(monkeypatch, good) == ("done", None)
    # After an interruption, the refit that failed is reported as frozen, without its reason.
    for status in ("fallback", "frozen"):
        assert _regimes(monkeypatch, good, _instrument("TLT", (since, status))) == (
            "fallback",
            "no usable model of TLT from the refit of 2024-01-03",
        )


def test_an_instrument_without_regimes_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="no regimes for SPY: too few bars"):
        _regimes(monkeypatch, _instrument("SPY", error="too few bars"))
