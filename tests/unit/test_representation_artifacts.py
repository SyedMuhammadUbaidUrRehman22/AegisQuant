import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from feature_engineering.registry import FeatureRegistry
from representation_learning.artifacts import (
    FeatureIdentity,
    ForecastModelRecord,
    checkpoint_file_hash,
    config_hash,
    dataset_hash,
    feature_identities_from_registry,
    training_window,
    utc_datetimes,
)
from representation_learning.contracts import WindowedDataset
from representation_learning.persistence import _forecast_rows

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
HASH = "a" * 64


def _dataset(count: int = 4, first_day: int = 0) -> WindowedDataset:
    origins = np.datetime64("2024-01-02T21:00", "ns") + np.arange(
        first_day, first_day + count
    ) * np.timedelta64(1, "D")
    return WindowedDataset(
        windows=np.arange(count * 6, dtype=np.float64).reshape(count, 3, 2),
        targets=np.linspace(-2.0, -1.0, count),
        persistence=np.linspace(-2.5, -1.5, count),
        instrument_ids=np.ones(count, dtype=np.int64),
        origins=origins,
        label_ends=origins + np.timedelta64(5, "D"),
        feature_names=("vol", "ret"),
    )


def _record(**overrides: object) -> ForecastModelRecord:
    fields: dict[str, object] = {
        "model_name": "lstm",
        "model_version": 1,
        "target_name": "log_rms_volatility",
        "horizon_sessions": 5,
        "feature_identities": (FeatureIdentity("vol", 2, HASH), FeatureIdentity("ret", 2, HASH)),
        "config": {"hidden_size": 32, "learning_rate": 1e-3, "layers": (1, 2)},
        "dataset_hash": "b" * 64,
        "trained_from": START,
        "trained_through": START + timedelta(days=100),
        "fold_metrics": {1: {"mse": 0.2, "mae": 0.3}},
        "promoted": True,
        "promotion_reason": "beats persistence and linear on held-out MSE",
        "checkpoint_hash": "c" * 64,
        "checkpoint_path": "lstm/fold=01/weights.pt",
    }
    fields.update(overrides)
    return ForecastModelRecord(**fields)  # type: ignore[arg-type]


def test_model_key_is_deterministic_and_covers_every_identity_field() -> None:
    record = _record()
    # Pinned so an accidental change to the identity format cannot pass unnoticed.
    assert record.model_key == "be0e2830830019f8ec0600b567eab94fde46bbd713001e88300dceba0e08d695"
    assert _record(trained_from=START.astimezone(ZoneInfo("America/New_York"))).model_key == (
        record.model_key
    )
    changes: list[dict[str, object]] = [
        {"model_name": "linear"},
        {"model_version": 2},
        {"target_name": "other"},
        {"horizon_sessions": 10},
        {"feature_identities": record.feature_identities[::-1]},
        {"feature_identities": (FeatureIdentity("vol", 3, HASH), record.feature_identities[1])},
        {"config": {"hidden_size": 64}},
        {"dataset_hash": "d" * 64},
        {"trained_from": START + timedelta(days=1)},
        {"trained_through": START + timedelta(days=101)},
    ]
    keys = {_record(**change).model_key for change in changes}
    assert len(keys) == len(changes)
    assert record.model_key not in keys


def test_results_are_not_part_of_the_identity() -> None:
    record = _record()
    changed = replace(
        record,
        fold_metrics={},
        promoted=False,
        promotion_reason="does not beat linear",
        checkpoint_hash=None,
        checkpoint_path=None,
    )
    assert changed.model_key == record.model_key


def test_family_ignores_only_the_training_data_and_window() -> None:
    record = _record()
    refit = _record(dataset_hash="d" * 64, trained_through=START + timedelta(days=200))
    assert refit.family == record.family
    assert _record(config={"hidden_size": 64}).family != record.family
    assert _record(feature_identities=record.feature_identities[:1]).family != record.family


def test_config_hash_ignores_key_order_and_rejects_nonfinite_values() -> None:
    assert config_hash({"a": 1, "b": (1, 2)}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    with pytest.raises(ValueError):
        config_hash({"a": float("nan")})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_name": ""}, "nonempty"),
        ({"horizon_sessions": 0}, "positive"),
        ({"feature_identities": ()}, "at least one feature"),
        ({"feature_identities": (FeatureIdentity("vol", 1, HASH),) * 2}, "unique"),
        ({"trained_from": datetime(2024, 1, 1)}, "timezone-aware"),
        ({"trained_from": START + timedelta(days=100)}, "must precede"),
        ({"dataset_hash": "B" * 64}, "SHA-256"),
        ({"fold_metrics": {1: {"mse": float("nan")}}}, "finite"),
        ({"fold_metrics": {1: {}}}, "named metrics"),
        ({"fold_metrics": {-1: {"mse": 1.0}}}, "nonnegative"),
        ({"fold_metrics": {}}, "cannot be promoted"),
        ({"promotion_reason": "  "}, "needs a reason"),
        ({"checkpoint_path": None}, "given together"),
        ({"checkpoint_hash": "nope"}, "SHA-256"),
    ],
)
def test_record_rejects_invalid_fields(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _record(**overrides)


@pytest.mark.parametrize(
    "path",
    ["/etc/weights.pt", "../weights.pt", "a/../b.pt", "C:/weights.pt", "a\\b.pt", "a//b", ""],
)
def test_checkpoint_path_must_stay_inside_the_checkpoint_directory(path: str) -> None:
    with pytest.raises(ValueError, match="relative POSIX path"):
        _record(checkpoint_path=path)


def test_dataset_hash_tracks_every_array_and_the_split() -> None:
    train, validation = _dataset(), _dataset(2, first_day=10)
    base = dataset_hash(train, validation)
    assert base == dataset_hash(_dataset(), _dataset(2, first_day=10))
    windows = train.windows.copy()
    windows[0, 0, 0] = np.nextafter(windows[0, 0, 0], np.inf)
    variants = [
        replace(train, windows=windows),
        replace(train, targets=train.targets + 1),
        replace(train, persistence=train.persistence + 1),
        replace(train, instrument_ids=train.instrument_ids + 1),
        replace(train, origins=train.origins + np.timedelta64(1, "h")),
        replace(train, label_ends=train.label_ends + np.timedelta64(1, "h")),
        replace(train, feature_names=("ret", "vol")),
    ]
    hashes = {dataset_hash(variant, validation) for variant in variants}
    assert len(hashes | {base, dataset_hash(validation, train)}) == len(variants) + 2


def test_training_window_ends_at_the_latest_label_used_for_fitting_or_validation() -> None:
    train, validation = _dataset(), _dataset(2, first_day=10)
    assert training_window(train, validation) == (START, START + timedelta(days=16))
    empty = validation.take(np.array([], dtype=np.int64))
    assert training_window(train, empty) == (START, START + timedelta(days=8))
    with pytest.raises(ValueError, match="at least one"):
        training_window(empty, validation)


def test_utc_datetimes_rejects_values_it_cannot_represent() -> None:
    assert utc_datetimes(_dataset(1).origins) == (START,)
    with pytest.raises(ValueError, match="NaT"):
        utc_datetimes(np.array(["NaT"], dtype="datetime64[ns]"))
    with pytest.raises(ValueError, match="microsecond"):
        utc_datetimes(np.array([1], dtype="datetime64[ns]"))


def test_checkpoint_file_hash_matches_known_digest(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    path.write_bytes(b"abc")
    assert checkpoint_file_hash(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_feature_identities_resolve_from_registry_in_column_order() -> None:
    names = ("momentum_20d", "adjusted_log_return_1d")
    identities = feature_identities_from_registry(names)
    assert [item.name for item in identities] == list(names)
    assert identities[0].definition_hash == FeatureRegistry().get(names[0]).definition_hash


def test_forecast_rows_are_validated_and_ordered_by_origin_then_instrument() -> None:
    later = START + timedelta(days=1)
    rows = _forecast_rows(HASH, START, [2, 1, 1], [later, later, START], np.array([3.0, 2.0, 1.0]))
    assert [(row["bar_end_at"], row["instrument_id"], row["forecast"]) for row in rows] == [
        (START, 1, 1.0),
        (later, 1, 2.0),
        (later, 2, 3.0),
    ]
    cases = [
        ([1], [START, later], np.zeros(2), "aligned"),
        ([1, 1], [START, later], np.array([0.0, np.inf]), "finite"),
        ([1], [datetime(2024, 1, 3)], np.zeros(1), "timezone-aware"),
        ([1], [START - timedelta(days=1)], np.zeros(1), "precede"),
        ([1, 1], [START, START], np.zeros(2), "only one forecast"),
    ]
    for instruments, origins, values, message in cases:
        with pytest.raises(ValueError, match=message):
            _forecast_rows(HASH, START, instruments, origins, values)


def test_storage_modules_do_not_import_torch() -> None:
    code = "import sys, representation_learning.persistence; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
