"""Command-line orchestration for Stage 6 portfolio runs."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from portfolio_optimization.service import run_portfolio
from regime_detection.service import WalkForwardConfig

logger = logging.getLogger(__name__)


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Store and print one portfolio; a regime fallback still succeeds and is logged."""

    parser = argparse.ArgumentParser(description="AegisQuant Stage 6 portfolio optimization")
    parser.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset, for example 2026-09-04T21:00:00Z",
    )
    arguments = parser.parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    symbols, regime = settings.monte_carlo.instruments, settings.regime_detection
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        run = run_portfolio(
            engine,
            as_of=arguments.as_of,
            symbols=symbols,
            lookback_sessions=settings.monte_carlo.lookback_sessions,
            settings=settings.portfolio_optimization,
            regime_config=WalkForwardConfig(**regime.model_dump(exclude={"instruments"})),
            regime_symbol=regime.instruments[0],
            calendar=SessionCalendar("XNYS"),
        )
    finally:
        engine.dispose()
    record, regimes, target = run.record, run.record.regimes, run.record.target
    previous = run.previous_as_of
    if regimes.fallback_reason is not None:
        logger.warning("portfolio.regime_fallback reason=%s", regimes.fallback_reason)
    print(
        json.dumps(
            {
                "portfolio_key": record.portfolio_key,
                "as_of": record.as_of.astimezone(UTC).isoformat(),
                "previous_as_of": (
                    None if previous is None else previous.astimezone(UTC).isoformat()
                ),
                "created": run.created,
                "risk_estimate": regimes.risk_estimate,
                "fallback_reason": regimes.fallback_reason,
                "regime_signal_age_sessions": regimes.signal_age_sessions,
                "regime_model_age_sessions": regimes.model_age_sessions,
                # Rounded for reading. The stored turnover and weights are exact.
                "turnover": None if target.turnover is None else round(target.turnover, 6),
                "weights": {
                    symbol: round(float(weight), 6)
                    for symbol, weight in zip(symbols, target.weights, strict=True)
                },
            },
            sort_keys=True,
        )
    )
    return 0
