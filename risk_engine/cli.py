"""Command-line orchestration for the Stage 7 risk engine."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import create_engine

from config import load_settings
from monte_carlo.contracts import SimulationConfig
from portfolio_optimization.service import configured_strategy
from risk_engine.contracts import deciding_measure
from risk_engine.service import check_portfolio


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. ``check`` returns 0 for an accepted portfolio and 1 for a vetoed one."""

    parser = argparse.ArgumentParser(description="AegisQuant Stage 7 risk engine")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="judge the portfolio that Stage 6 stored for a date")
    check.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset, as given to portfolio_optimization",
    )
    arguments = parser.parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    strategy, market = configured_strategy(settings), settings.monte_carlo
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        result = check_portfolio(
            engine,
            strategy,
            as_of=arguments.as_of,
            settings=settings.risk_engine,
            simulation=SimulationConfig(
                n_paths=market.n_paths,
                n_steps=strategy.settings.holding_sessions,
                seed=market.seed,
                antithetic=market.antithetic,
            ),
        )
    finally:
        engine.dispose()
    decision = result.record.decision
    measure = deciding_measure(decision.proposed)
    print(
        json.dumps(
            {
                "portfolio_key": result.portfolio.portfolio_key,
                "as_of": result.portfolio.as_of.astimezone(UTC).isoformat(),
                "outcome": decision.outcome,
                "created": result.created,
                # Rounded for reading. The stored values are exact.
                "var": round(measure.var, 6),
                "cvar": round(measure.cvar, 6),
                "breaches": [item.reason for item in decision.breaches],
                "warnings": [item.reason for item in decision.checks if item.result == "warning"],
            },
            sort_keys=True,
        )
    )
    return 0 if decision.accepted else 1
