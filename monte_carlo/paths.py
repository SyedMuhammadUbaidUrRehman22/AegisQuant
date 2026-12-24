"""Verified files for simulated paths, which are too large for PostgreSQL.

A file is an uncompressed NumPy ``.npz`` holding ``log_returns`` and, for a regime simulation,
``regimes``. Pickle is disabled for reading and writing. Values stay float64, so a loaded set is
bit-identical to the simulated one and one hash verifies both a file and a regenerated run.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from monte_carlo.artifacts import ScenarioRecord
from monte_carlo.contracts import RegimeParameters, ScenarioSet


class PathFileError(ValueError):
    """The path file is unreadable, malformed or fails verification."""


def content_hash(scenarios: ScenarioSet) -> str:
    """SHA-256 of the instruments, simulation settings and every simulated value."""

    if not np.all(np.isfinite(scenarios.log_returns)):
        raise ValueError("simulated log returns must be finite")
    config = scenarios.config
    header = {
        "instrument_ids": [int(item) for item in scenarios.instrument_ids],
        "n_paths": int(config.n_paths),
        "n_steps": int(config.n_steps),
        "seed": int(config.seed),
        "antithetic": bool(config.antithetic),
        "regimes": scenarios.regimes is not None,
    }
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    # The header fixes every shape, so the arrays need no further framing. Byte views avoid copies.
    returns = np.ascontiguousarray(scenarios.log_returns, dtype="<f8")
    digest.update(returns.reshape(-1).view(np.uint8))
    if scenarios.regimes is not None:
        regimes = np.ascontiguousarray(scenarios.regimes, dtype="<i8")
        digest.update(regimes.reshape(-1).view(np.uint8))
    return digest.hexdigest()


def _require_match(record: ScenarioRecord, scenarios: ScenarioSet) -> None:
    if scenarios.config != record.simulation or (
        tuple(scenarios.instrument_ids) != record.instrument_ids
    ):
        raise ValueError("scenarios do not belong to this record")
    if (scenarios.regimes is not None) != isinstance(record.parameters, RegimeParameters):
        raise ValueError("simulated regimes must be present exactly for regime parameters")


def attach_paths(
    record: ScenarioRecord, scenarios: ScenarioSet, directory: Path | None = None
) -> ScenarioRecord:
    """Return ``record`` with the paths' hash, first writing their file if a directory is given.

    The write is atomic and replaces an existing file of the same run.
    """

    _require_match(record, scenarios)
    digest = content_hash(scenarios)
    if directory is None:
        return replace(record, paths_hash=digest, path_file=None)
    attached = replace(record, paths_hash=digest, path_file=record.path_name)
    arrays = {"log_returns": np.asarray(scenarios.log_returns, dtype="<f8")}
    if scenarios.regimes is not None:
        arrays["regimes"] = np.asarray(scenarios.regimes, dtype="<i8")
    directory.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=directory, prefix=".paths-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez(stream, allow_pickle=False, **arrays)
        os.replace(temporary, directory / record.path_name)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return attached


def load_paths(record: ScenarioRecord, directory: Path) -> ScenarioSet:
    """Load and verify a run's paths. A missing file raises ``FileNotFoundError``: regenerate it."""

    if record.paths_hash is None:
        raise ValueError("a record without a paths_hash cannot verify a path file")
    path = directory / record.path_name
    with path.open("rb") as stream:
        try:
            with np.load(stream, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in archive.files}
        except (
            AttributeError,  # np.load returns a bare array for a plain .npy file
            EOFError,
            MemoryError,
            NotImplementedError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            zipfile.BadZipFile,
            zlib.error,
        ) as error:
            raise PathFileError(f"cannot read path file {path}") from error
    returns, regimes = arrays.pop("log_returns", None), arrays.pop("regimes", None)
    if (
        arrays
        or returns is None
        or returns.dtype != np.float64
        or (regimes is not None and regimes.dtype != np.int64)
    ):
        raise PathFileError("path file has unexpected contents")
    try:
        scenarios = ScenarioSet(record.instrument_ids, returns, record.simulation, regimes)
        digest = content_hash(scenarios)
    except ValueError as error:
        raise PathFileError(f"path file is invalid: {error}") from error
    if digest != record.paths_hash:
        raise PathFileError("path file does not match its recorded hash")
    return scenarios
