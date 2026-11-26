import json
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from feature_engineering.registry import FeatureRegistry
from regime_detection.artifacts import (
    FeatureIdentity,
    RegimeModelRecord,
    config_hash,
    emission_data_hash,
    feature_identities_from_registry,
    model_from_parameters,
    model_to_parameters,
)
from regime_detection.features import EmissionMatrix
from regime_detection.hmm import GaussianHMM, fit_gaussian_hmm
from regime_detection.persistence import _probability_rows

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
HASH = "a" * 64


def _matrix(values: np.ndarray, start: datetime = START) -> EmissionMatrix:
    stamps = tuple(pd.Timestamp(start + timedelta(days=i)) for i in range(values.shape[0]))
    return EmissionMatrix(1, ("vol", "ret"), stamps, values, 0)


def _model() -> GaussianHMM:
    rng = np.random.default_rng(4)
    data = np.column_stack([rng.normal(0, 1, 120), rng.normal(0, 2, 120)])
    return fit_gaussian_hmm(data, 2, n_restarts=1, seed=0, max_iter=15)


def _record(**overrides: object) -> RegimeModelRecord:
    fields: dict[str, object] = {
        "model_name": "gaussian_hmm",
        "model_version": 1,
        "instrument_id": 1,
        "feature_identities": (FeatureIdentity("vol", 2, HASH), FeatureIdentity("ret", 2, HASH)),
        "config": {"n_states": 2, "seed": 0},
        "data_hash": "b" * 64,
        "trained_from": START,
        "trained_through": START + timedelta(days=119),
        "model": _model(),
        "standardization_mean": np.zeros(2),
        "standardization_std": np.ones(2),
    }
    fields.update(overrides)
    return RegimeModelRecord(**fields)  # type: ignore[arg-type]


def test_config_hash_ignores_key_order_but_not_values() -> None:
    assert config_hash({"a": 1, "b": 0.5}) == config_hash({"b": 0.5, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_data_hash_tracks_values_timestamps_and_is_timezone_invariant() -> None:
    values = np.arange(6, dtype=np.float64).reshape(3, 2)
    base = emission_data_hash(_matrix(values))
    changed = values.copy()
    changed[1, 1] = np.nextafter(changed[1, 1], np.inf)
    assert emission_data_hash(_matrix(changed)) != base
    assert emission_data_hash(_matrix(values, START + timedelta(days=1))) != base
    new_york = START.astimezone(ZoneInfo("America/New_York"))
    assert emission_data_hash(_matrix(values, new_york)) == base


def test_parameters_round_trip_exactly_through_json() -> None:
    model = _model()
    payload = json.loads(json.dumps(model_to_parameters(model, np.array([0.1, 2.0]), np.ones(2))))
    rebuilt, mean, std = model_from_parameters(
        payload,
        log_likelihood=model.log_likelihood,
        converged=model.converged,
        n_observations=model.n_observations,
    )
    for name in ("startprob", "transmat", "means", "variances"):
        assert np.array_equal(getattr(rebuilt, name), getattr(model, name))
    assert rebuilt.bic == model.bic
    assert np.array_equal(mean, [0.1, 2.0])
    assert np.array_equal(std, [1.0, 1.0])


def test_parameters_reject_unknown_format_and_bad_shapes() -> None:
    model = _model()
    payload = model_to_parameters(model, np.zeros(2), np.ones(2))
    scores = {"log_likelihood": 0.0, "converged": True, "n_observations": 10}
    with pytest.raises(ValueError, match="format"):
        model_from_parameters({**payload, "format": 99}, **scores)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shapes"):
        model_from_parameters({**payload, "startprob": [1.0]}, **scores)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive scale"):
        model_to_parameters(model, np.zeros(2), np.array([1.0, 0.0]))


def test_model_key_is_deterministic_and_timezone_invariant() -> None:
    record = _record()
    assert record.model_key == _record().model_key
    shifted = _record(trained_from=START.astimezone(ZoneInfo("America/New_York")))
    assert shifted.model_key == record.model_key
    assert _record(data_hash="c" * 64).model_key != record.model_key
    assert _record(config={"n_states": 2, "seed": 1}).model_key != record.model_key


def test_record_validation() -> None:
    with pytest.raises(ValueError, match="feature count"):
        _record(feature_identities=(FeatureIdentity("vol", 2, HASH),))
    with pytest.raises(ValueError, match="timezone-aware"):
        _record(trained_from=datetime(2024, 1, 1))
    with pytest.raises(ValueError, match="must not follow"):
        _record(trained_from=START + timedelta(days=500))
    with pytest.raises(ValueError, match="SHA-256"):
        _record(data_hash="not-a-hash")


def test_feature_identities_resolve_from_registry_in_column_order() -> None:
    registry = FeatureRegistry()
    names = ("rolling_annualized_volatility_20d", "adjusted_log_return_1d")
    identities = feature_identities_from_registry(names, registry)
    assert [item.name for item in identities] == list(names)
    assert identities[0].definition_hash == registry.get(names[0]).definition_hash
    assert identities[0].version == 2


def test_probability_rows_validate_shape_bounds_sums_and_order() -> None:
    stamps = [START + timedelta(days=i) for i in range(3)]
    good = np.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])
    rows = _probability_rows(HASH, "filtered", stamps, good, 2, START)
    assert len(rows) == 6
    assert rows[1] == {
        "model_key": HASH,
        "probability_kind": "filtered",
        "bar_end_at": stamps[0],
        "state": 1,
        "probability": 0.8,
    }
    cases = [
        ("viterbi", stamps, good, START, "kind"),
        ("filtered", stamps, good[:, :1], START, "shape"),
        ("filtered", stamps, np.array([[1.2, -0.2], [0.5, 0.5], [1.0, 0.0]]), START, "within"),
        ("filtered", stamps, np.array([[0.2, 0.7], [0.5, 0.5], [1.0, 0.0]]), START, "sum to 1"),
        ("filtered", stamps[::-1], good, START, "increasing"),
        ("filtered", stamps, good, START + timedelta(days=1), "precede"),
    ]
    for kind, times, values, trained_from, message in cases:
        with pytest.raises(ValueError, match=message):
            _probability_rows(HASH, kind, times, values, 2, trained_from)
