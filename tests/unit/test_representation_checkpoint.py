from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from representation_learning.training.checkpoint import (  # noqa: E402
    CheckpointError,
    _content_hash,
    load_checkpoint,
    save_checkpoint,
)
from representation_learning.training.trainer import LSTMForecaster  # noqa: E402
from tests.unit.test_representation_trainer import TINY, fitted, make_dataset  # noqa: E402

DATASET_HASH = "ab" * 32


@pytest.fixture(scope="module")
def forecaster() -> LSTMForecaster:
    return fitted()


def test_round_trip_reproduces_forecasts_exactly(
    forecaster: LSTMForecaster, tmp_path: Path
) -> None:
    path, test = tmp_path / "model.pt", make_dataset(64, seed=2)
    content_hash = save_checkpoint(forecaster, path, dataset_hash=DATASET_HASH)
    random_state = torch.get_rng_state()
    loaded = load_checkpoint(path, expected_hash=content_hash)

    assert torch.equal(torch.get_rng_state(), random_state)
    np.testing.assert_array_equal(loaded.forecaster.predict(test), forecaster.predict(test))
    np.testing.assert_array_equal(loaded.forecaster.embed(test), forecaster.embed(test))
    assert loaded.config == TINY
    assert loaded.config_hash == TINY.config_hash
    assert loaded.dataset_hash == DATASET_HASH
    assert loaded.feature_names == ("a", "b")
    assert loaded.forecaster.fitted.history == forecaster.fitted.history
    assert loaded.forecaster.fitted.best_epoch == forecaster.fitted.best_epoch
    assert [entry.name for entry in tmp_path.iterdir()] == ["model.pt"]
    # The identity covers content, so an equal fit or a re-save has the same hash.
    assert save_checkpoint(loaded.forecaster, path, dataset_hash=DATASET_HASH) == content_hash
    assert save_checkpoint(fitted(), path, dataset_hash=DATASET_HASH) == content_hash


def _edit_metadata(payload: dict[str, Any], **changes: object) -> None:
    payload["metadata"] = json.dumps({**json.loads(payload["metadata"]), **changes})


def _change_weight(payload: dict[str, Any]) -> None:
    payload["weights"]["head.bias"] += 1e-3


def _change_dataset(payload: dict[str, Any]) -> None:
    _edit_metadata(payload, dataset_hash="cd" * 32)


@pytest.mark.parametrize("tamper", [_change_weight, _change_dataset])
def test_edited_content_is_detected(
    forecaster: LSTMForecaster, tmp_path: Path, tamper: Callable[[dict[str, Any]], None]
) -> None:
    path = tmp_path / "model.pt"
    original = save_checkpoint(forecaster, path, dataset_hash=DATASET_HASH)
    payload = torch.load(path, weights_only=True)
    tamper(payload)
    torch.save(payload, path)
    with pytest.raises(CheckpointError, match="does not match its hash"):
        load_checkpoint(path)

    # Rewriting the embedded hash too is caught only by the trusted expected hash.
    payload["content_hash"] = _content_hash(payload["metadata"], payload["weights"])
    torch.save(payload, path)
    load_checkpoint(path)
    with pytest.raises(CheckpointError, match="not the expected one"):
        load_checkpoint(path, expected_hash=original)


@pytest.mark.parametrize(
    "changes",
    [{"format": 2}, {"config_hash": "0" * 64}, {"feature_names": ["a"]}, {"scalers": {}}],
)
def test_inconsistent_metadata_is_rejected(
    forecaster: LSTMForecaster, tmp_path: Path, changes: dict[str, object]
) -> None:
    path = tmp_path / "model.pt"
    save_checkpoint(forecaster, path, dataset_hash=DATASET_HASH)
    payload = torch.load(path, weights_only=True)
    _edit_metadata(payload, **changes)
    payload["content_hash"] = _content_hash(payload["metadata"], payload["weights"])
    torch.save(payload, path)

    with pytest.raises(CheckpointError, match="invalid"):
        load_checkpoint(path)


class _Exploit:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Callable[..., object], tuple[object, ...]]:
        return (Path.touch, (self.marker,))


def test_pickled_code_is_refused_without_running(tmp_path: Path) -> None:
    path, marker = tmp_path / "model.pt", tmp_path / "executed"
    torch.save({"metadata": _Exploit(marker), "weights": {}, "content_hash": ""}, path)

    with pytest.raises(CheckpointError, match="cannot safely read"):
        load_checkpoint(path)
    assert not marker.exists()


def test_truncated_file_and_bad_dataset_hash_are_rejected(
    forecaster: LSTMForecaster, tmp_path: Path
) -> None:
    path = tmp_path / "model.pt"
    save_checkpoint(forecaster, path, dataset_hash=DATASET_HASH)
    path.write_bytes(path.read_bytes()[:-200])

    with pytest.raises(CheckpointError, match="cannot safely read"):
        load_checkpoint(path)
    with pytest.raises(ValueError, match="dataset_hash"):
        save_checkpoint(forecaster, path, dataset_hash="unknown")
    with pytest.raises(RuntimeError, match="not been fitted"):
        save_checkpoint(LSTMForecaster(TINY), path, dataset_hash=DATASET_HASH)
