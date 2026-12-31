"""Regression tests for source-fallback provenance scope."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from data_pipeline.ingestion import service
from data_pipeline.ingestion.service import _code_state, _source_digest


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_source_digest_tracks_runtime_but_not_migrations(tmp_path: Path) -> None:
    _write(tmp_path / "pyproject.toml", "project")
    _write(tmp_path / "constraints.lock", "constraints")
    _write(tmp_path / "config" / "settings.py", "settings")
    _write(tmp_path / "data_pipeline" / "service.py", "runtime-v1")
    _write(tmp_path / "infra" / "migrations" / "versions" / "revision.py", "migration-v1")
    baseline = _source_digest(tmp_path)

    _write(tmp_path / "infra" / "migrations" / "versions" / "revision.py", "migration-v2")
    assert _source_digest(tmp_path) == baseline

    _write(tmp_path / "data_pipeline" / "service.py", "runtime-v2")
    assert _source_digest(tmp_path) != baseline


def test_code_state_is_found_once_per_process() -> None:
    assert _code_state() is _code_state()


def test_code_state_reads_this_repository_from_any_working_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directories: list[object] = []

    def fake_run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        directories.append(options.get("cwd"))
        return subprocess.CompletedProcess(command, 0, stdout="")

    monkeypatch.setattr(service.subprocess, "run", fake_run)

    _code_state.__wrapped__()  # Without what an earlier test left in the cache.

    assert directories == [Path(service.__file__).resolve().parents[2]] * 2
