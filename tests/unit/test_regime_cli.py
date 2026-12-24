"""Network-free Stage 3 CLI contract tests."""

import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest

from config import load_settings
from regime_detection import cli
from regime_detection.service import (
    InstrumentMaterialization,
    RegimeMaterialization,
    WalkForwardConfig,
)

AS_OF = datetime(2026, 9, 4, 21, tzinfo=UTC)


class _DatabaseStub:
    def sqlalchemy_url(self) -> str:
        return "postgresql+psycopg://test"


class _SettingsStub:
    def __init__(self) -> None:
        loaded = load_settings("dev", environ={})
        self.app = loaded.app
        self.regime_detection = loaded.regime_detection
        self.database = _DatabaseStub()


def _install(
    monkeypatch: pytest.MonkeyPatch, report: RegimeMaterialization | Exception
) -> tuple[Mock, Mock]:
    engine = Mock()
    materialize = (
        Mock(side_effect=report) if isinstance(report, Exception) else Mock(return_value=report)
    )
    monkeypatch.setattr(cli, "load_settings", lambda: _SettingsStub())
    monkeypatch.setattr(cli, "create_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(cli, "materialize_regimes", materialize)
    return engine, materialize


def _report(*errors: str | None) -> RegimeMaterialization:
    return RegimeMaterialization(
        AS_OF,
        tuple(
            InstrumentMaterialization(f"S{index}", index + 1, "c" * 64, error=error)
            for index, error in enumerate(errors)
        ),
    )


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--as-of", "2026-09-04T21:00:00"],
        ["--as-of", "yesterday"],
        ["--as-of", "2026-09-04T21:00:00Z", "--instruments"],
    ],
)
def test_cli_rejects_missing_naive_or_malformed_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main(argv)
    assert raised.value.code == 2


def test_cli_uses_configured_instruments_and_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    engine, materialize = _install(monkeypatch, _report(None))
    assert cli.main(["--as-of", "2026-09-04T21:00:00Z"]) == 0
    settings = load_settings("dev", environ={}).regime_detection
    materialize.assert_called_once_with(
        engine,
        as_of=AS_OF,
        config=WalkForwardConfig(**settings.model_dump(exclude={"instruments"})),
        symbols=("SPY",),
    )
    engine.dispose.assert_called_once_with()
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed"] is True
    assert summary["as_of"] == AS_OF.isoformat()
    assert summary["instruments"][0]["symbol"] == "S0"


def test_cli_instrument_override_is_canonicalized_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, materialize = _install(monkeypatch, _report(None))
    cli.main(["--as-of", "2026-09-04T16:00:00-05:00", "--instruments", "qqq", "spy", "QQQ"])
    assert materialize.call_args.kwargs["symbols"] == ("QQQ", "SPY")
    assert materialize.call_args.kwargs["as_of"] == AS_OF


def test_cli_exits_nonzero_when_an_instrument_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    _install(monkeypatch, _report(None, "unknown or inactive instrument"))
    assert cli.main(["--as-of", "2026-09-04T21:00:00Z"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["passed"] is False
    assert summary["instruments"][1]["error"] == "unknown or inactive instrument"


def test_cli_disposes_engine_on_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _install(monkeypatch, RuntimeError("database unavailable"))
    with pytest.raises(RuntimeError, match="database unavailable"):
        cli.main(["--as-of", "2026-09-04T21:00:00Z"])
    engine.dispose.assert_called_once_with()
