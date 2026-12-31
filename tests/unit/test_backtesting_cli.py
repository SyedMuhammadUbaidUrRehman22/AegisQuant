"""The backtest command stops before it touches a database if a raw file is missing."""

from __future__ import annotations

from pathlib import Path

import pytest

from backtesting import cli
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
