"""The backtest command stops early if a raw file is missing, and never prints a result."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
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


def test_the_shuffle_test_runs_on_a_finished_run_with_the_locked_shifts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from backtesting.evaluation import protocol, report, shuffle_report
    from backtesting.harness import runner

    settings = load_settings("dev", environ={})
    called: list[str] = []
    given: dict[str, Any] = {}

    class FakeBacktest:
        def __init__(self, engine: str, _: object, **options: Any) -> None:
            assert (options["dates"], options["end"]) == runner.protocol_dates()

        def run(self) -> None:
            called.append("run")

    @contextmanager
    def database(_: object) -> Iterator[tuple[str, dict[str, str]]]:
        yield "engine", {"database": "aegisquant_backtest"}

    def shuffle_run(*arguments: Any, **options: Any) -> Any:
        called.append("shuffle")
        given.update(options, arguments=arguments)
        return SimpleNamespace(settings_hash="s", code="git:abc", p_value=0.04)

    def write_shuffle(done: Any, output_dir: Path) -> dict[str, str]:
        assert (done.p_value, output_dir) == (0.04, tmp_path)
        return {"shuffle.md": "where it is"}

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_database", database)
    monkeypatch.setattr(cli, "_QUIET", ())
    monkeypatch.setattr(cli, "check_returns", lambda engine, symbols: (engine, symbols))
    monkeypatch.setattr(runner, "Backtest", FakeBacktest)
    monkeypatch.setattr(shuffle_report, "shuffle_run", shuffle_run)
    monkeypatch.setattr(shuffle_report, "write_shuffle", write_shuffle)
    monkeypatch.setattr(report, "OUTPUT_DIR", tmp_path)
    assert cli.main(["shuffle"]) == 0
    assert called == ["run", "shuffle"]
    assert given["arguments"] == ("engine", settings)
    assert given["dates"] == runner.protocol_dates()[0]
    assert given["shifts"] == protocol.signal_shifts(1000)
    assert given["returns"] == ("engine", settings.monte_carlo.instruments)
    assert given["strategy"].settings == settings.portfolio_optimization
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert json.loads(capsys.readouterr().out) == {
        "database": "aegisquant_backtest",
        "settings_hash": "s",
        "code": "git:abc",
        "files": {"shuffle.md": "where it is"},
    }


@pytest.mark.parametrize("passed", [True, False])
def test_a_failed_check_of_the_shuffle_test_is_an_error(
    passed: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from backtesting.evaluation import made_up_markets

    done = SimpleNamespace(own_signal=range(20), found=13, found_by_chance=2, passed=passed)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setattr(cli, "load_settings", lambda: load_settings("dev", environ={}))
    monkeypatch.setattr(cli, "_QUIET", ())
    monkeypatch.setattr(made_up_markets, "check_shuffle_test", lambda *, workers: done)
    assert cli.main(["shuffle-check"]) == int(not passed)
    assert json.loads(capsys.readouterr().out) == {
        "markets": 20,
        "found_with_own_signal": 13,
        "found_with_other_signal": 2,
        "passed": passed,
    }


def test_a_report_is_made_from_a_finished_run_and_only_its_files_are_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from backtesting.evaluation import report
    from backtesting.harness import forecasts, runner

    settings = load_settings("dev", environ={})
    called: list[str] = []
    given: dict[str, Any] = {}

    class FakeBacktest:
        def __init__(self, engine: str, _: object, **options: Any) -> None:
            assert (options["dates"], options["end"]) == runner.protocol_dates()

        def run(self) -> None:
            called.append("run")

    @contextmanager
    def database(_: object) -> Iterator[tuple[str, dict[str, str]]]:
        yield "engine", {"database": "aegisquant_backtest"}

    def evaluate(*arguments: Any, **options: Any) -> tuple[Any, str]:
        called.append("evaluate")
        given.update(options, arguments=arguments)
        return SimpleNamespace(settings_hash="s", code="git:abc", sharpe_ratio=0.65), "daily"

    def write_report(done: Any, daily: str, output_dir: Path) -> dict[str, str]:
        assert (done.sharpe_ratio, daily, output_dir) == (0.65, "daily", tmp_path)
        return {"report.md": "where it is"}

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_database", database)
    monkeypatch.setattr(cli, "_QUIET", ())
    monkeypatch.setattr(cli, "check_returns", lambda engine, symbols: (engine, symbols))
    monkeypatch.setattr(runner, "Backtest", FakeBacktest)
    monkeypatch.setattr(
        forecasts,
        "ForecastHistory",
        lambda engine, learning: SimpleNamespace(
            forecast=lambda as_of: SimpleNamespace(daily_variances={7: 0.0004, "on": as_of})
        ),
    )
    monkeypatch.setattr(report, "read_market", lambda *arguments: arguments)
    monkeypatch.setattr(report, "evaluate", evaluate)
    monkeypatch.setattr(report, "write_report", write_report)
    monkeypatch.setattr(report, "OUTPUT_DIR", tmp_path)
    assert cli.main(["report"]) == 0
    assert called == ["run", "evaluate"]
    dates, end = runner.protocol_dates()
    assert given["arguments"] == ("engine", settings)
    assert (given["dates"], given["end"]) == (dates, end)
    assert given["forecast"](end) == {7: 0.0004, "on": end}
    symbols = settings.monte_carlo.instruments
    # The bars begin with the first session of the protocol, whose close has no return.
    first = datetime(2008, 1, 2, 21, tzinfo=UTC)
    assert given["market"][:3] == ("engine", symbols, ("engine", symbols))
    assert given["market"][3].date() <= dates[0].date()
    assert given["market"][3] == first
    printed = json.loads(capsys.readouterr().out)
    assert printed == {
        "database": "aegisquant_backtest",
        "settings_hash": "s",
        "code": "git:abc",
        "files": {"report.md": "where it is"},
    }
