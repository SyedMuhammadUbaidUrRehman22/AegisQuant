"""Scenario run identities."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import numpy as np
import pytest

from monte_carlo.artifacts import ScenarioRecord, parameters_from_json, parameters_json
from monte_carlo.contracts import MarketParameters, RegimeParameters, SimulationConfig

AS_OF = datetime(2026, 12, 23, 21, tzinfo=UTC)


def _market(scale: float = 1.0) -> MarketParameters:
    return MarketParameters(
        (7, 3), np.array([0.1 + 0.2, -0.0]), scale * np.array([[1e-4, 2e-5], [2e-5, 1 / 3e4]])
    )


def _regime() -> RegimeParameters:
    return RegimeParameters(
        np.array([0.3, 0.7]), np.array([[0.9, 0.1], [0.2, 0.8]]), (_market(), _market(4.0))
    )


def _record(**overrides: object) -> ScenarioRecord:
    fields: dict[str, object] = {
        "simulator_name": "gbm",
        "simulator_version": 1,
        "parameters": _market(),
        "simulation": SimulationConfig(n_paths=4, n_steps=2, seed=1),
        "calibration_config": {"lookback_sessions": 756, "drift_policy": "zero"},
        "input_hash": "a" * 64,
        "as_of": AS_OF,
    }
    return ScenarioRecord(**(fields | overrides))  # type: ignore[arg-type]


def test_key_is_deterministic_and_pinned() -> None:
    key = _record().scenario_key
    assert key == _record().scenario_key
    # A changed encoding would orphan every stored run, so it is written out here in full.
    encoded = (
        '{"as_of":"2026-12-23T21:00:00+00:00",'
        '"calibration_config":{"drift_policy":"zero","lookback_sessions":756},'
        f'"input_hash":"{"a" * 64}",'
        '"instrument_ids":[7,3],'
        '"parameters":{"covariance":[[0.0001,2e-05],[2e-05,3.3333333333333335e-05]],'
        '"kind":"market","log_mean":[0.30000000000000004,-0.0]},'
        '"simulation":{"antithetic":true,"n_paths":4,"n_steps":2,"seed":1},'
        '"simulator_name":"gbm","simulator_version":1}'
    )
    assert key == hashlib.sha256(encoded.encode()).hexdigest()
    reordered = {"drift_policy": "zero", "lookback_sessions": 756}
    assert _record(calibration_config=reordered).scenario_key == key
    local = AS_OF.astimezone(timezone(timedelta(hours=-5)))
    assert _record(as_of=local).scenario_key == key


def _nudge_covariance() -> MarketParameters:
    base = _market()
    covariance = base.covariance.copy()
    covariance[0, 0] = np.nextafter(covariance[0, 0], 1.0)
    return replace(base, covariance=covariance)


def _nudge_mean() -> MarketParameters:
    base = _market()
    return replace(base, log_mean=np.nextafter(base.log_mean, 1.0))


@pytest.mark.parametrize(
    ("override", "same_family"),
    [
        ({"simulator_name": "other"}, False),
        ({"simulator_version": 2}, False),
        ({"simulation": SimulationConfig(6, 2, 1)}, False),
        ({"simulation": SimulationConfig(4, 3, 1)}, False),
        ({"simulation": SimulationConfig(4, 2, 2)}, False),
        ({"simulation": SimulationConfig(4, 2, 1, antithetic=False)}, False),
        ({"calibration_config": {"lookback_sessions": 755, "drift_policy": "zero"}}, False),
        ({"parameters": replace(_market(), instrument_ids=(3, 7))}, False),
        ({"parameters": _nudge_covariance()}, True),
        ({"parameters": _nudge_mean()}, True),
        ({"parameters": _regime()}, True),
        ({"input_hash": "b" * 64}, True),
        ({"as_of": AS_OF + timedelta(microseconds=1)}, True),
    ],
)
def test_every_input_changes_the_key(override: dict[str, object], same_family: bool) -> None:
    base, changed = _record(), _record(**override)
    assert changed.scenario_key != base.scenario_key
    assert (changed.family_key == base.family_key) is same_family


@pytest.mark.parametrize(
    "change",
    [
        lambda p: replace(p, initial=np.array([0.31, 0.69])),
        lambda p: replace(p, transition=np.array([[0.9, 0.1], [0.3, 0.7]])),
        lambda p: replace(p, regimes=p.regimes[::-1]),
    ],
)
def test_regime_parameters_are_part_of_the_key(
    change: Callable[[RegimeParameters], RegimeParameters],
) -> None:
    base = _regime()
    changed = _record(parameters=change(base))
    assert changed.scenario_key != _record(parameters=base).scenario_key


@pytest.mark.parametrize("parameters", [_market(), _regime()])
def test_parameters_survive_json_bit_for_bit(
    parameters: MarketParameters | RegimeParameters,
) -> None:
    text = json.dumps(parameters_json(parameters))
    rebuilt = parameters_from_json(json.loads(text), (7, 3))
    assert type(rebuilt) is type(parameters)
    assert json.dumps(parameters_json(rebuilt)) == text
    markets = [
        item.regimes[0] if isinstance(item, RegimeParameters) else item
        for item in (parameters, rebuilt)
    ]
    assert markets[0].log_mean.tobytes() == markets[1].log_mean.tobytes()
    assert markets[0].covariance.tobytes() == markets[1].covariance.tobytes()
    assert rebuilt.instrument_ids == (7, 3)


def test_unknown_parameter_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown parameter kind"):
        parameters_from_json({"kind": "jump"}, (7, 3))


def test_results_and_fallback_reason_are_recorded_but_not_identity() -> None:
    base = _record()
    described = _record(
        fallback_reason="regime state is 9 sessions old",
        paths_hash="c" * 64,
        path_file=base.path_name,
    )
    assert described.scenario_key == base.scenario_key
    assert described.fallback_reason == "regime state is 9 sessions old"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"simulator_name": ""}, "name"),
        ({"simulator_name": "x" * 65}, "name"),
        ({"simulator_version": 0}, "version"),
        ({"simulation": SimulationConfig(4, 2, 2**63)}, "64-bit"),
        ({"as_of": datetime(2026, 1, 1)}, "timezone-aware"),
        ({"input_hash": "A" * 64}, "input_hash"),
        ({"paths_hash": "short"}, "paths_hash"),
        ({"fallback_reason": " "}, "blank"),
        ({"fallback_reason": "stale", "parameters": _regime()}, "regime-free"),
        ({"path_file": "x.npz"}, "needs a paths_hash"),
        ({"path_file": "../x.npz", "paths_hash": "c" * 64}, "scenario_key"),
    ],
)
def test_invalid_records_are_rejected(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _record(**override)


def test_nonfinite_configuration_cannot_be_hashed() -> None:
    with pytest.raises(ValueError):
        _ = _record(calibration_config={"x": float("nan")}).scenario_key
