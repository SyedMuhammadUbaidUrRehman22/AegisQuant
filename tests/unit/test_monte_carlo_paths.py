"""Path files: exact round trips, verification, atomic writes and no pickle."""

import pickle
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from monte_carlo.artifacts import ScenarioRecord
from monte_carlo.contracts import (
    MarketParameters,
    RegimeParameters,
    ScenarioSet,
    SimulationConfig,
)
from monte_carlo.paths import PathFileError, attach_paths, content_hash, load_paths

CONFIG = SimulationConfig(n_paths=6, n_steps=4, seed=3)


def _case(regime: bool = False) -> tuple[ScenarioRecord, ScenarioSet]:
    market = MarketParameters((7, 3), np.zeros(2), np.eye(2) * 1e-4)
    parameters = (
        RegimeParameters(np.array([1.0, 0.0]), np.eye(2), (market, market)) if regime else market
    )
    rng = np.random.default_rng(3)
    record = ScenarioRecord(
        "gbm", 1, parameters, CONFIG, {}, "a" * 64, datetime(2026, 12, 23, tzinfo=UTC)
    )
    states = rng.integers(0, 2, (6, 4)) if regime else None
    return record, ScenarioSet((7, 3), rng.normal(0, 0.01, (6, 4, 2)), CONFIG, states)


@pytest.mark.parametrize("regime", [False, True])
def test_round_trip_is_bit_identical(tmp_path: Path, regime: bool) -> None:
    record, scenarios = _case(regime)
    directory = tmp_path / "data" / "scenarios"
    stored = attach_paths(record, scenarios, directory)
    assert stored.path_file == f"{record.scenario_key}.npz"
    assert [item.name for item in directory.iterdir()] == [stored.path_file]
    loaded = load_paths(stored, directory)
    assert loaded.log_returns.dtype == np.float64
    assert loaded.log_returns.tobytes() == scenarios.log_returns.tobytes()
    assert loaded.instrument_ids == (7, 3) and loaded.config == CONFIG
    if scenarios.regimes is None:
        assert loaded.regimes is None
    else:
        assert loaded.regimes is not None
        np.testing.assert_array_equal(loaded.regimes, scenarios.regimes)


def test_storing_is_optional_and_a_regenerated_run_can_be_verified(tmp_path: Path) -> None:
    record, scenarios = _case()
    unstored = attach_paths(record, scenarios)
    assert unstored.path_file is None
    assert unstored.paths_hash == content_hash(_case()[1])
    with pytest.raises(FileNotFoundError):
        load_paths(unstored, tmp_path)
    # A file written by a later run of the same record is found by its name.
    attach_paths(record, scenarios, tmp_path)
    assert load_paths(unstored, tmp_path).log_returns.shape == (6, 4, 2)


def test_hash_covers_every_value_label_and_setting() -> None:
    _, scenarios = _case(regime=True)
    assert scenarios.regimes is not None
    returns = scenarios.log_returns.copy()
    returns[5, 3, 1] = np.nextafter(returns[5, 3, 1], 1.0)
    regimes = scenarios.regimes.copy()
    regimes[5, 3] = 1 - regimes[5, 3]
    variants = [
        scenarios,
        replace(scenarios, log_returns=returns),
        replace(scenarios, regimes=regimes),
        replace(scenarios, regimes=None),
        replace(scenarios, instrument_ids=(3, 7)),
        replace(scenarios, config=replace(CONFIG, seed=4)),
    ]
    assert len({content_hash(item) for item in variants}) == len(variants)
    fortran = replace(scenarios, log_returns=np.asfortranarray(scenarios.log_returns))
    assert content_hash(fortran) == content_hash(scenarios)


def test_every_flipped_data_byte_and_truncation_is_detected(tmp_path: Path) -> None:
    record, scenarios = _case()
    stored = attach_paths(record, scenarios, tmp_path)
    path = tmp_path / record.path_name
    original = path.read_bytes()
    start = original.index(scenarios.log_returns.tobytes())
    for offset in range(start, start + scenarios.log_returns.nbytes, 17):
        damaged = bytearray(original)
        damaged[offset] ^= 1
        path.write_bytes(damaged)
        with pytest.raises(PathFileError):
            load_paths(stored, tmp_path)
    for size in range(0, len(original), 29):
        path.write_bytes(original[:size])
        with pytest.raises(PathFileError):
            load_paths(stored, tmp_path)


def test_a_consistent_file_with_other_values_is_rejected(tmp_path: Path) -> None:
    record, scenarios = _case()
    stored = attach_paths(record, scenarios, tmp_path)
    attach_paths(record, replace(scenarios, log_returns=scenarios.log_returns * 2), tmp_path)
    with pytest.raises(PathFileError, match="recorded hash"):
        load_paths(stored, tmp_path)


def test_unexpected_contents_are_rejected(tmp_path: Path) -> None:
    record, scenarios = _case()
    stored = attach_paths(record, scenarios, tmp_path)
    path = tmp_path / record.path_name
    values = scenarios.log_returns
    cases: list[dict[str, np.ndarray]] = [
        {},
        {"log_returns": values, "extra": values},
        {"log_returns": values.astype(np.float32)},
        {"log_returns": values[:3]},
        {"log_returns": np.full_like(values, np.nan)},
    ]
    for arrays in cases:
        with path.open("wb") as stream:
            np.savez(stream, **arrays)  # type: ignore[arg-type]
        with pytest.raises(PathFileError):
            load_paths(stored, tmp_path)
    with path.open("wb") as stream:
        np.save(stream, values)
    with pytest.raises(PathFileError):
        load_paths(stored, tmp_path)


class _Payload:
    def __init__(self, target: str) -> None:
        self.target = target

    def __reduce__(self) -> tuple[object, ...]:
        return (open, (self.target, "w"))


def test_pickle_is_never_executed(tmp_path: Path) -> None:
    record, scenarios = _case()
    stored = attach_paths(record, scenarios, tmp_path)
    path, marker = tmp_path / record.path_name, tmp_path / "executed"
    payload = _Payload(str(marker))
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(PathFileError):
        load_paths(stored, tmp_path)
    boxed = np.empty(1, dtype=object)
    boxed[0] = payload
    with path.open("wb") as stream:
        np.savez(stream, log_returns=boxed)
    with pytest.raises(PathFileError):
        load_paths(stored, tmp_path)
    assert not marker.exists()


def test_failed_write_keeps_the_previous_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, scenarios = _case()
    stored = attach_paths(record, scenarios, tmp_path)

    def fail(stream: object, **_: object) -> None:
        stream.write(b"partial")  # type: ignore[attr-defined]
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk full"):
        attach_paths(record, scenarios, tmp_path)
    assert [item.name for item in tmp_path.iterdir()] == [record.path_name]
    load_paths(stored, tmp_path)


def test_mismatched_or_nonfinite_scenarios_are_rejected(tmp_path: Path) -> None:
    record, scenarios = _case()
    _, conditioned = _case(regime=True)
    for other in (
        replace(scenarios, instrument_ids=(3, 7)),
        replace(scenarios, config=replace(CONFIG, seed=4)),
        conditioned,
        replace(scenarios, log_returns=np.full((6, 4, 2), np.inf)),
    ):
        with pytest.raises(ValueError):
            attach_paths(record, other, tmp_path)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError, match="without a paths_hash"):
        load_paths(record, tmp_path)
