"""Stored bars and cash payments as the execution engine reads them, on PostgreSQL."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import Engine, insert, update

from data_pipeline.schema.tables import corporate_actions, ingestion_runs, ohlcv_bars
from execution_engine.contracts import AccountValue, Books, Liquidity, MarketBar, Split
from execution_engine.market import (
    MarketDataMissing,
    PricesChanged,
    read_bars,
    read_liquidity,
    read_splits,
    require_same_prices,
)
from tests.integration.test_stage5_scenarios import _instruments

pytestmark = pytest.mark.database
START = datetime(2026, 11, 2, 14, 30, tzinfo=UTC)


def _close(session: int) -> datetime:
    return START + timedelta(days=session, hours=6, minutes=30)


def _day(session: int) -> date:
    return _close(session).date()


def _store(
    engine: Engine,
    instrument_id: int,
    closes: Sequence[str],
    volumes: Sequence[int],
    actions: Sequence[tuple[int, str, str, bool]] = (),
) -> None:
    """One bar per close from session 0 on; each opens 1 below its close.

    ``actions`` are the session, type, value and whether the source still reports it.
    """

    run_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            insert(ingestion_runs).values(
                run_id=run_id,
                batch_id=uuid4(),
                instrument_id=instrument_id,
                source_name="fixture",
                source_symbol="fixture",
                interval_code="1d",
                requested_start=_day(0),
                requested_end=_day(len(closes)),
                status="succeeded",
                started_at=START,
                completed_at=START,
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
        connection.execute(
            insert(ohlcv_bars),
            [
                {
                    "instrument_id": instrument_id,
                    "interval_code": "1d",
                    "bar_start_at": START + timedelta(days=session),
                    "bar_end_at": _close(session),
                    "session_date": _day(session),
                    "open": Decimal(close) - 1,
                    "high": Decimal(close),
                    "low": Decimal(close) - 1,
                    "close": Decimal(close),
                    # Never used here: it falls with every dividend.
                    "adjusted_close": Decimal(close) / 2,
                    "volume": volume,
                    "source_name": "fixture",
                    "ingestion_run_id": run_id,
                    "contract_version": 1,
                }
                for session, (close, volume) in enumerate(zip(closes, volumes, strict=True))
            ],
        )
        for session, kind, value, active in actions:
            connection.execute(
                insert(corporate_actions).values(
                    instrument_id=instrument_id,
                    effective_date=_day(session),
                    action_type=kind,
                    action_value=Decimal(value),
                    currency=None if kind == "stock_split" else "USD",
                    source_name="fixture",
                    active=active,
                    ingestion_run_id=run_id,
                )
            )


def test_bars_carry_what_was_paid_on_their_own_date(clean_engine: Engine) -> None:
    spy, tlt = _instruments(clean_engine, "SPY", "TLT")
    paid = [
        (1, "dividend", "0.5", True),
        (1, "capital_gain", "0.25", True),
        (1, "stock_split", "2", True),
        (2, "dividend", "9", True),
    ]
    _store(clean_engine, spy, ["100", "110", "120"], [10, 20, 30], paid)
    _store(clean_engine, tlt, ["50", "55", "60"], [1, 2, 3], [(1, "dividend", "0.4", False)])
    assert read_bars(clean_engine, (tlt, spy), _close(1)) == {
        spy: MarketBar(spy, _close(1), open=109.0, close=110.0, volume=20, dividend=0.75),
        # The source took this dividend back.
        tlt: MarketBar(tlt, _close(1), open=54.0, close=55.0, volume=2, dividend=0.0),
    }


def test_a_missing_bar_stops_the_read_and_is_named(clean_engine: Engine) -> None:
    spy, tlt = _instruments(clean_engine, "SPY", "TLT")
    _store(clean_engine, spy, ["100", "110"], [10, 20])
    _store(clean_engine, tlt, ["50"], [1])
    with pytest.raises(MarketDataMissing, match="for TLT at 2026-11-03"):
        read_bars(clean_engine, (spy, tlt), _close(1))
    with pytest.raises(MarketDataMissing, match="for instrument 999 at 2026-11-03"):
        read_bars(clean_engine, (spy, 999), _close(1))
    # An older bar is no substitute for the one of the last session.
    with pytest.raises(MarketDataMissing, match="for TLT at 2026-11-03"):
        read_liquidity(clean_engine, (spy, tlt), _close(1), 2)


def test_liquidity_uses_only_the_last_sessions_up_to_the_cutoff(clean_engine: Engine) -> None:
    """The two returns are +10% and -10% in logs, so their standard deviation is 0.1 * sqrt(2)."""

    (spy,) = _instruments(clean_engine, "SPY")
    peak = f"{100 * math.exp(0.1):.8f}"
    _store(clean_engine, spy, ["7", "100", peak, "100", "900"], [10**6, 10**6, 20, 40, 10**6])
    found = read_liquidity(clean_engine, (spy,), _close(3), 2)[spy]
    assert (found.price, found.volume) == (100.0, 30.0)
    assert found.volatility == pytest.approx(0.1 * math.sqrt(2), rel=1e-8)


def test_a_short_history_leaves_the_volume_unknown(clean_engine: Engine) -> None:
    spy, tlt = _instruments(clean_engine, "SPY", "TLT")
    _store(clean_engine, spy, ["100", "110", "100"], [10, 20, 30])
    _store(clean_engine, tlt, ["50", "50", "50"], [0, 0, 0])
    found = read_liquidity(clean_engine, (spy,), _close(2), 3)[spy]
    assert (found.price, found.volume) == (100.0, 0.0)
    assert found.volatility == pytest.approx(math.log(1.1) * math.sqrt(2))
    # One return has no standard deviation.
    assert read_liquidity(clean_engine, (spy,), _close(1), 3) == {spy: Liquidity(spy, 110, 0, 0)}
    # Enough sessions, but nothing ever traded.
    assert read_liquidity(clean_engine, (tlt,), _close(2), 2) == {tlt: Liquidity(tlt, 50, 0, 0)}


def _account(prices: Mapping[int, str]) -> AccountValue:
    return AccountValue(
        _close(1),
        Books(Decimal("5"), dict.fromkeys(prices, 10)),
        {item: Decimal(price) for item, price in prices.items()},
    )


def test_a_split_after_the_purchase_is_found(clean_engine: Engine) -> None:
    spy, tlt = _instruments(clean_engine, "SPY", "TLT")
    _store(clean_engine, spy, ["100", "110.00004999"], [10, 20])
    _store(clean_engine, tlt, ["50", "55"], [1, 2], [(2, "stock_split", "2", False)])
    account = _account({spy: "110.0000", tlt: "55.0000"})
    require_same_prices(clean_engine, account)
    require_same_prices(clean_engine, _account({}))
    # The source moves a price by less than a step across the point where it is rounded.
    with clean_engine.begin() as connection:
        connection.execute(
            update(ohlcv_bars)
            .where(ohlcv_bars.c.instrument_id == spy, ohlcv_bars.c.bar_end_at == _close(1))
            .values(close=Decimal("110.00005001"), high=111)
        )
    require_same_prices(clean_engine, account)
    assert read_splits(clean_engine, account, (), _close(2)) == ()
    # Two shares for one: every earlier price is halved.
    with clean_engine.begin() as connection:
        connection.execute(
            update(ohlcv_bars)
            .where(ohlcv_bars.c.instrument_id == tlt)
            .values(close=ohlcv_bars.c.close / 2, low=1, open=1)
        )
    with pytest.raises(PricesChanged, match=r"TLT .* was 55\.0000 .* is 27\.5000 now"):
        require_same_prices(clean_engine, account)

    # Now the split is recorded too.
    with clean_engine.begin() as connection:
        connection.execute(update(corporate_actions).values(active=True))
    with pytest.raises(PricesChanged, match=r"TLT was split"):
        require_same_prices(clean_engine, account)
    split = Split(tlt, Decimal(2), Decimal("27.5"))
    assert read_splits(clean_engine, account, (), _close(2)) == (split,)
