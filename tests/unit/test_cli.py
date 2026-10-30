"""Focused command-line parsing and range-resolution tests."""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from data_pipeline import cli
from data_pipeline.cli import _default_end_date, _parser, _resolve_start_date, _selected_symbols
from data_pipeline.ingestion.repository import MarketDataRepository
from data_pipeline.ingestion.service import IngestionService
from data_pipeline.schema import BatchIngestionResult
from data_pipeline.universe import PILOT_SYMBOLS, STAGE_1_UNIVERSE
from tests.factories import instrument


def test_ingest_selection_modes_and_dates() -> None:
    parser = _parser()
    pilot = parser.parse_args(["ingest", "--pilot", "--start", "2024-01-02", "--end", "2024-02-01"])
    full = parser.parse_args(["ingest", "--full"])
    subset = parser.parse_args(["ingest", "--symbols", "spy", "QQQ"])

    assert _selected_symbols(pilot) == PILOT_SYMBOLS
    assert _selected_symbols(full) == tuple(seed.canonical_symbol for seed in STAGE_1_UNIVERSE)
    assert _selected_symbols(subset) == ("SPY", "QQQ")
    assert (pilot.start, pilot.end) == (date(2024, 1, 2), date(2024, 2, 1))


@pytest.mark.parametrize(
    "arguments",
    [
        ["ingest", "--pilot", "--start", "2024/01/02"],
        ["ingest"],
        ["ingest", "--pilot", "--full"],
    ],
)
def test_invalid_ingest_input_is_rejected(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args(arguments)


def test_unknown_symbol_is_rejected() -> None:
    arguments = argparse.Namespace(pilot=False, full=False, symbols=["SPY", "BAD"])
    with pytest.raises(ValueError, match="outside the approved"):
        _selected_symbols(arguments)


def test_incremental_range_replays_latest_session() -> None:
    repository = MagicMock(spec=MarketDataRepository)
    repository.latest_session.return_value = date(2024, 1, 10)

    assert _resolve_start_date(
        repository,
        1,
        configured_start=date(2000, 1, 1),
        requested_start=date(2024, 1, 1),
        incremental=True,
    ) == date(2024, 1, 10)
    repository.latest_session.assert_called_once_with(1)


def test_historical_range_does_not_query_latest_session() -> None:
    repository = MagicMock(spec=MarketDataRepository)
    assert _resolve_start_date(
        repository,
        1,
        configured_start=date(2000, 1, 1),
        requested_start=None,
        incremental=False,
    ) == date(2000, 1, 1)
    repository.latest_session.assert_not_called()


def test_default_end_excludes_session_still_open_for_operators_ahead_of_new_york() -> None:
    # 00:30 on October 30 in Karachi is 15:30 on October 29 in New York: the session is open.
    karachi_after_midnight = datetime(2026, 10, 29, 19, 30, tzinfo=UTC)

    assert _default_end_date("America/New_York", karachi_after_midnight) == date(2026, 10, 29)


def _run_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, latest: date | None, *arguments: str
) -> tuple[int, MagicMock, MagicMock]:
    repository = MagicMock(spec=MarketDataRepository)
    repository.get_instrument.return_value = instrument()
    repository.latest_session.return_value = latest
    service = MagicMock(spec=IngestionService)
    service.ingest_batch.return_value = BatchIngestionResult(batch_id=uuid4(), results=())
    monkeypatch.setattr(cli, "_build_service", lambda: (repository, service))
    code = cli.main(["ingest", "--symbols", "SPY", "--report-dir", str(tmp_path), *arguments])
    return code, repository, service


def test_ingest_recovers_interrupted_runs_before_starting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, repository, _ = _run_main(monkeypatch, tmp_path, None, "--end", "2024-02-01")

    repository.abandon_stale_runs.assert_called_once_with(older_than_seconds=3600)


def test_incremental_symbol_already_current_does_not_abort_the_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code, _, service = _run_main(
        monkeypatch, tmp_path, date(2024, 2, 1), "--incremental", "--end", "2024-02-01"
    )

    assert code == 0
    service.ingest_batch.assert_called_once_with([], rebase_on_revision=True)


def test_only_incremental_runs_replay_history_on_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, _, service = _run_main(monkeypatch, tmp_path, None, "--end", "2024-02-01")

    assert service.ingest_batch.call_args.kwargs == {"rebase_on_revision": False}
