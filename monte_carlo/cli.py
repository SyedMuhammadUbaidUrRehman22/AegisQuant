"""Command-line orchestration for Stage 5 scenario runs."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime

from sqlalchemy import create_engine

from config import load_settings
from data_pipeline.ingestion.calendars import SessionCalendar
from monte_carlo.contracts import RegimeParameters
from monte_carlo.service import run_scenarios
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
    """Run and store one scenario set; a regime fallback still succeeds and is logged."""

    parser = argparse.ArgumentParser(description="AegisQuant Stage 5 Monte Carlo scenarios")
    parser.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset, for example 2026-09-04T21:00:00Z",
    )
    parser.add_argument(
        "--no-regimes", action="store_true", help="use regime-free parameters for this run"
    )
    arguments = parser.parse_args(argv)
    settings = load_settings()
    logging.basicConfig(level=settings.app.log_level)
    options = settings.monte_carlo
    if arguments.no_regimes:
        options = options.model_copy(update={"regime_conditioning": False})
    regime = settings.regime_detection
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        run = run_scenarios(
            engine,
            as_of=arguments.as_of,
            settings=options,
            regime_config=WalkForwardConfig(**regime.model_dump(exclude={"instruments"})),
            regime_symbol=regime.instruments[0],
            calendar=SessionCalendar("XNYS"),
        )
    finally:
        engine.dispose()
    if run.record.fallback_reason is not None:
        logger.warning("scenario.regime_fallback reason=%s", run.record.fallback_reason)
    print(
        json.dumps(
            {
                "scenario_key": run.record.scenario_key,
                "as_of": run.record.as_of.isoformat(),
                "regime_conditioned": isinstance(run.record.parameters, RegimeParameters),
                "fallback_reason": run.record.fallback_reason,
                "created": run.created,
                "summaries": len(run.summaries),
                "path_file": run.record.path_file,
                "check": asdict(run.check),
            },
            sort_keys=True,
        )
    )
    return 0
