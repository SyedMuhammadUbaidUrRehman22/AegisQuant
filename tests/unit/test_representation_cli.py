"""Stage 4 command-line tests."""

from __future__ import annotations

import importlib.util

import pytest

from representation_learning.cli import main


def test_as_of_must_be_timezone_aware(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as failure:
        main(["--as-of", "2026-09-04T21:00:00"])
    assert failure.value.code == 2
    assert "UTC offset" in capsys.readouterr().err


def test_missing_torch_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert main(["--as-of", "2026-09-04T21:00:00Z"]) == 2
    assert "ml" in capsys.readouterr().err
