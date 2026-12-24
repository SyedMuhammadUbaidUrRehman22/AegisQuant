"""Command-line orchestration for Stage 3 walk-forward regime materialization."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import create_engine

from config import load_settings
from regime_detection.service import WalkForwardConfig, materialize_regimes


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def _symbol(value: str) -> str:
    symbol = value.strip().upper()
    if not symbol:
        raise argparse.ArgumentTypeError("instrument symbols must be nonempty")
    return symbol


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AegisQuant Stage 3 walk-forward regime materialization"
    )
    parser.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset, for example 2026-09-04T21:00:00Z",
    )
    parser.add_argument(
        "--instruments",
        nargs="+",
        type=_symbol,
        metavar="SYMBOL",
        help="canonical symbols to materialize; defaults to regime_detection.instruments",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Materialize regimes; exit 0 when every instrument succeeds (fallbacks included), else 1."""

    arguments = _parser().parse_args(argv)
    settings = load_settings()
    logging.basicConfig(
        level=settings.app.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    regime = settings.regime_detection
    config = WalkForwardConfig(**regime.model_dump(exclude={"instruments"}))
    symbols = tuple(dict.fromkeys(arguments.instruments or regime.instruments))
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        report = materialize_regimes(engine, as_of=arguments.as_of, config=config, symbols=symbols)
    finally:
        engine.dispose()
    print(json.dumps(report.summary(), sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
