"""Command-line orchestration for Stage 6 portfolio runs."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from functools import partial

from sqlalchemy import Engine, create_engine

from config import load_settings
from execution_engine.persistence import read_account
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.service import configured_strategy, run_portfolio
from risk_engine.persistence import RiskRepository

logger = logging.getLogger(__name__)


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def _held_weights(
    engine: Engine, cutoff: datetime, instrument_ids: tuple[int, ...]
) -> FloatArray | None:
    """What the simulated account holds at ``cutoff``, None if nothing or if it was never opened."""

    account = read_account(engine, cutoff)
    if account is None:
        return None
    if account.sessions[-1] != cutoff:
        raise ValueError(
            f"the account was last settled for {_text(account.sessions[-1])}, so its holdings at "
            f"{_text(cutoff)} are unknown; run `python -m execution_engine settle` first"
        )
    return account.weights(instrument_ids)


def _text(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat()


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
    strategy = configured_strategy(settings)
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        run = run_portfolio(
            engine,
            strategy,
            as_of=arguments.as_of,
            is_accepted=RiskRepository(engine).is_accepted,
            held_weights=partial(_held_weights, engine),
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
                "as_of": _text(record.as_of),
                "previous_as_of": None if previous is None else _text(previous),
                "created": run.created,
                "risk_estimate": regimes.risk_estimate,
                "fallback_reason": regimes.fallback_reason,
                "regime_signal_age_sessions": regimes.signal_age_sessions,
                "regime_model_age_sessions": regimes.model_age_sessions,
                # Rounded for reading. The stored turnover and weights are exact.
                "turnover": None if target.turnover is None else round(target.turnover, 6),
                "weights": {
                    symbol: round(float(weight), 6)
                    for symbol, weight in zip(strategy.symbols, target.weights, strict=True)
                },
            },
            sort_keys=True,
        )
    )
    return 0
