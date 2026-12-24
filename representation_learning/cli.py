"""Command-line orchestration for the Stage 4 forecast evaluation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine

from config import load_settings


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the Stage 4 LSTM against its baselines and store its forecasts"
    )
    parser.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="inclusive point-in-time cutoff with UTC offset, for example 2026-09-04T21:00:00Z",
    )
    parser.add_argument("--seed", type=int, help="override representation_learning.seed")
    parser.add_argument(
        "--no-store", action="store_true", help="evaluate only; write nothing to the database"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/reports/stage_4"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Return 0 when the evaluation completes, whether or not the LSTM is promoted."""

    arguments = _parser().parse_args(argv)
    if importlib.util.find_spec("torch") is None:
        print("Stage 4 needs PyTorch: install the 'ml' extra (see README.md)", file=sys.stderr)
        return 2
    from representation_learning.service import run_stage4

    settings = load_settings()
    options = settings.representation_learning
    if arguments.seed is not None:
        options = type(options).model_validate({**options.model_dump(), "seed": arguments.seed})
    engine = create_engine(settings.database.sqlalchemy_url(), pool_pre_ping=True)
    try:
        run = run_stage4(
            engine, as_of=arguments.as_of, settings=options, persist=not arguments.no_store
        )
    finally:
        engine.dispose()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = arguments.as_of.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    target = arguments.output_dir / f"lstm_{stamp}_seed{options.seed}"
    target.with_suffix(".json").write_text(run.report.to_json(), encoding="utf-8")
    target.with_suffix(".md").write_text(run.report.to_markdown(), encoding="utf-8")
    print(
        json.dumps(
            {
                "as_of": arguments.as_of.isoformat(),
                "seed": options.seed,
                "folds": len(run.report.folds),
                "mse": {item.name: item.pooled.mse for item in run.report.results},
                "promoted": run.promoted,
                "models_created": run.models_created,
                "forecasts_written": run.forecasts_written,
                "report": str(target.with_suffix(".md")),
            },
            sort_keys=True,
        )
    )
    return 0
