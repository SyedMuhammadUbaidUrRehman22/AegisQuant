"""The backtest command stops before it touches a database if a raw file is missing."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from backtesting import cli
from backtesting.contracts import StepRecord, settings_hash
from config import load_settings


def test_missing_raw_files_stop_the_load_before_a_database_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("no database may be opened")

    settings = load_settings("dev", environ={"AEGISQUANT_RAW_DATA_DIR": str(tmp_path)})
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "open_database", refuse)
    with pytest.raises(FileNotFoundError, match="20 of 20 raw files are missing under"):
        cli.main(["load"])


def test_a_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli.main([])
    assert "load" in capsys.readouterr().err


def test_a_run_reports_outcomes_and_no_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first full run on real prices is evaluated once. Looking earlier would spoil that."""

    pytest.importorskip("torch")
    from backtesting.harness import runner

    settings = load_settings("dev", environ={})
    day = datetime(2013, 1, 3, 21, tzinfo=UTC)
    records = (
        StepRecord(day, "prices", "done", "0" * 64),
        StepRecord(day, "orders", "blocked", "0" * 64, "trading is halted"),
    )
    given: dict[str, Any] = {}

    class FakeBacktest:
        def __init__(self, *arguments: Any, **options: Any) -> None:
            given.update(options, arguments=arguments)

        def run(self) -> tuple[StepRecord, ...]:
            return records

    @contextmanager
    def database(_: object) -> Iterator[tuple[str, dict[str, str]]]:
        yield "engine", {"database": "aegisquant_backtest"}

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_database", database)
    monkeypatch.setattr(cli, "_QUIET", ())
    monkeypatch.setattr(runner, "Backtest", FakeBacktest)
    assert cli.main(["run"]) == 0
    assert given["arguments"] == ("engine", settings)
    assert (given["dates"], given["end"]) == runner.protocol_dates()
    printed = json.loads(capsys.readouterr().out)
    assert len(printed.pop("records_hash")) == 64
    assert printed == {
        "database": "aegisquant_backtest",
        "decision_dates": 166,
        "settled_through": "2026-11-13",
        "settings_hash": settings_hash(settings),
        "outcomes": {"prices": {"done": 1}, "orders": {"blocked": 1}},
    }
