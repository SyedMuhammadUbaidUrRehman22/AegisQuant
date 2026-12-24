"""Deterministic Stage 1 test-data factories."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from data_pipeline.schema import AssetClass, CanonicalBar, Instrument, SourceBatch


def feature_bars(days: int = 65) -> pd.DataFrame:
    """Build weekday-only toy inputs; exchange-calendar behavior has separate coverage."""

    sessions = pd.bdate_range("2024-01-02", periods=days, tz="UTC") + pd.Timedelta(hours=21)
    return pd.DataFrame(
        [
            {
                "instrument_id": instrument_id,
                "canonical_symbol": symbol,
                "bar_end_at": timestamp,
                "adjusted_close": (100.0 + offset) * multiplier,
                "volume": 1_000_000,
            }
            for instrument_id, symbol, multiplier in ((1, "SPY", 1.0), (2, "QQQ", 1.5))
            for offset, timestamp in enumerate(sessions)
        ]
    )


def instrument(*, instrument_id: int = 1, symbol: str = "SPY") -> Instrument:
    return Instrument(
        instrument_id=instrument_id,
        canonical_symbol=symbol,
        name=f"{symbol} test instrument",
        asset_class=AssetClass.ETF,
        venue_mic="ARCX",
        currency="USD",
        timezone="America/New_York",
        calendar_code="XNYS",
        source_name="yahoo_finance",
        source_symbol=symbol,
        valid_from=None,
        valid_to=None,
        active=True,
    )


def source_row(
    session: date,
    *,
    open_price: str = "100",
    high: str = "102",
    low: str = "99",
    close: str = "101",
    adjusted_close: str = "100.5",
    volume: str = "1000000",
    dividend: str = "0",
    split: str = "0",
) -> dict[str, str | None]:
    timestamp = datetime.combine(session, time.min, tzinfo=ZoneInfo("America/New_York"))
    return {
        "timestamp": timestamp.isoformat(),
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close,
        "Adj Close": adjusted_close,
        "Volume": volume,
        "Dividends": dividend,
        "Stock Splits": split,
        "Capital Gains": "0",
    }


def source_batch(
    rows: tuple[dict[str, str | None], ...],
    *,
    symbol: str = "SPY",
    start: date = date(2024, 1, 2),
    end: date = date(2024, 1, 5),
) -> SourceBatch:
    columns = (
        tuple(rows[0])
        if rows
        else (
            "timestamp",
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume",
            "Dividends",
            "Stock Splits",
            "Capital Gains",
        )
    )
    return SourceBatch(
        source_name="yahoo_finance",
        source_symbol=symbol,
        interval_code="1d",
        requested_start=start,
        requested_end=end,
        fetched_at=datetime(2024, 1, 6, tzinfo=UTC),
        columns=columns,
        rows=rows,
        metadata={"fixture": "true"},
    )


def canonical_bar(
    *,
    session: date = date(2024, 1, 2),
    close: str = "101",
    quality_flags: tuple[str, ...] = (),
    contract_version: int = 1,
) -> CanonicalBar:
    """Build one valid deterministic canonical observation."""

    start = datetime.combine(session, time(14, 30), tzinfo=UTC)
    return CanonicalBar(
        instrument_id=1,
        interval_code="1d",
        session_date=session,
        bar_start_at=start,
        bar_end_at=start + timedelta(hours=6, minutes=30),
        open=Decimal("100"),
        high=Decimal("102"),
        low=Decimal("99"),
        close=Decimal(close),
        adjusted_close=Decimal("100.5"),
        volume=1_000_000,
        source_name="yahoo_finance",
        contract_version=contract_version,
        quality_flags=quality_flags,
    )


REGIME_FEATURES = ("rolling_annualized_volatility_20d", "adjusted_log_return_1d")


def regime_feature_rows(
    sessions: int,
    *,
    instrument_id: int = 1,
    seed: int = 0,
    block: int = 40,
    warmup: int = 3,
    start: datetime = datetime(2024, 1, 2, 21, tzinfo=UTC),
) -> list[dict[str, object]]:
    """Stage 2-shaped rows for two volatility regimes that alternate every ``block`` sessions.

    Feature 0 is volatility-like (calm ~0.10, stressed ~0.30) and is missing for the first
    ``warmup`` sessions, as a rolling window would be; feature 1 is a daily return.
    """

    rng = np.random.default_rng(seed)
    stressed = (np.arange(sessions) // block) % 2 == 1
    volatility = np.where(stressed, 0.30, 0.10) + np.where(stressed, 0.03, 0.01) * (
        rng.standard_normal(sessions)
    )
    returns = np.where(stressed, 0.02, 0.005) * rng.standard_normal(sessions)
    rows: list[dict[str, object]] = []
    for offset in range(sessions):
        stamp = start + timedelta(days=offset)
        for name, value in zip(
            REGIME_FEATURES,
            (None if offset < warmup else float(volatility[offset]), float(returns[offset])),
            strict=True,
        ):
            rows.append(
                {
                    "instrument_id": instrument_id,
                    "feature_name": name,
                    "bar_end_at": stamp,
                    "feature_as_of": stamp,
                    "value": value,
                }
            )
    return rows
