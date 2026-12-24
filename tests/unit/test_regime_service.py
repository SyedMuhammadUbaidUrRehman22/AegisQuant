"""Database-free tests for walk-forward regime materialization."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from regime_detection import service
from regime_detection.alignment import align_states
from regime_detection.artifacts import RegimeModelRecord, feature_identities_from_registry
from regime_detection.hmm import GaussianHMM, fit_gaussian_hmm
from regime_detection.persistence import ModelFamily, StoredRegimeModel
from regime_detection.service import (
    InstrumentMaterialization,
    RefitFailure,
    WalkForwardConfig,
    fit_regime_model,
    materialize_instrument,
    model_defect,
    model_family,
    refit_schedule,
    rows_known_at,
)
from tests.factories import REGIME_FEATURES, regime_feature_rows

START = datetime(2024, 1, 2, 21, tzinfo=UTC)
CONFIG = WalkForwardConfig(
    model_name="gaussian_hmm",
    model_version=1,
    emission_features=REGIME_FEATURES,
    min_states=2,
    max_states=2,
    n_restarts=2,
    seed=0,
    max_iter=60,
    tol=1e-4,
    min_state_sessions=2,
    refit_interval_sessions=40,
    min_training_sessions=120,
)
IDENTITIES = feature_identities_from_registry(REGIME_FEATURES)
WARMUP = 3


class MemoryStore:
    """In-memory ``RegimeStore`` with the repository's immutability and atomicity rules."""

    def __init__(self) -> None:
        self.records: dict[str, RegimeModelRecord] = {}
        self.rows: dict[tuple[str, datetime], tuple[float, ...]] = {}

    def _family_keys(self, family: ModelFamily) -> list[str]:
        return [
            key
            for key, record in self.records.items()
            if ModelFamily(
                record.model_name, record.model_version, record.config_hash, record.instrument_id
            )
            == family
        ]

    def family_models(self, family: ModelFamily) -> Sequence[StoredRegimeModel]:
        stored = [
            StoredRegimeModel(
                key,
                record.trained_from,
                record.trained_through,
                record.data_hash,
                record.model,
                record.standardization_mean,
                record.standardization_std,
            )
            for key in self._family_keys(family)
            for record in (self.records[key],)
        ]
        return sorted(stored, key=lambda item: item.trained_through)

    def latest_bar(self, family: ModelFamily, kind: str = "filtered") -> datetime | None:
        assert kind == "filtered"
        keys = set(self._family_keys(family))
        bars = [bar for key, bar in self.rows if key in keys]
        return max(bars) if bars else None

    def _rows(
        self, model_key: str, timestamps: Sequence[datetime], probabilities: np.ndarray
    ) -> dict[tuple[str, datetime], tuple[float, ...]]:
        record = self.records[model_key]
        assert probabilities.shape == (len(timestamps), record.model.n_states)
        rows = {(model_key, stamp): tuple(probabilities[i]) for i, stamp in enumerate(timestamps)}
        for key, value in rows.items():
            if key in self.rows and self.rows[key] != value:
                raise ValueError("already stored with a different probability")
        return rows

    def save_model_with_probabilities(
        self,
        record: RegimeModelRecord,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: np.ndarray,
    ) -> tuple[bool, int]:
        assert kind == "filtered"
        created = record.model_key not in self.records
        previous = self.records.get(record.model_key)
        self.records[record.model_key] = record
        try:
            rows = self._rows(record.model_key, timestamps, probabilities)
        except ValueError:
            if previous is None:
                del self.records[record.model_key]
            raise
        new = {key: value for key, value in rows.items() if key not in self.rows}
        self.rows.update(new)
        return created, len(new) * record.model.n_states

    def write_probabilities(
        self,
        model_key: str,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: np.ndarray,
    ) -> int:
        assert kind == "filtered"
        rows = self._rows(model_key, timestamps, probabilities)
        new = {key: value for key, value in rows.items() if key not in self.rows}
        self.rows.update(new)
        return len(new) * self.records[model_key].model.n_states

    def by_bar(self) -> dict[datetime, list[tuple[str, tuple[float, ...]]]]:
        served: dict[datetime, list[tuple[str, tuple[float, ...]]]] = {}
        for (key, bar), value in sorted(self.rows.items(), key=lambda item: item[0][1]):
            served.setdefault(bar, []).append((key, value))
        return served


def _stamp(session: int) -> datetime:
    return START + timedelta(days=session)


def _run(
    rows: Sequence[dict[str, Any]],
    store: MemoryStore,
    sessions: int,
    config: WalkForwardConfig = CONFIG,
) -> InstrumentMaterialization:
    return materialize_instrument(
        rows,
        symbol="SPY",
        instrument_id=1,
        as_of=_stamp(sessions - 1),
        config=config,
        identities=IDENTITIES,
        store=store,
    )


def _cutoff_session(index: int) -> int:
    """Session number of emission-timeline row ``index`` (the factory's warmup comes first)."""

    return WARMUP + index


@pytest.fixture
def service_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[pytest.LogCaptureFixture]:
    """Capture service warnings even after Alembic's ``fileConfig`` disabled existing loggers."""

    monkeypatch.setattr(service.logger, "disabled", False)
    with caplog.at_level(logging.WARNING, logger=service.logger.name):
        yield caplog


def test_refit_schedule_is_append_only() -> None:
    assert refit_schedule(10, min_training_sessions=4, refit_interval_sessions=3) == (3, 6, 9)
    assert refit_schedule(3, min_training_sessions=4, refit_interval_sessions=3) == ()
    short = refit_schedule(50, min_training_sessions=12, refit_interval_sessions=5)
    longer = refit_schedule(87, min_training_sessions=12, refit_interval_sessions=5)
    assert longer[: len(short)] == short
    with pytest.raises(ValueError, match="positive"):
        refit_schedule(10, min_training_sessions=0, refit_interval_sessions=3)


def test_rows_known_at_applies_the_read_as_of_rule() -> None:
    cutoff = _stamp(5)
    rows = [
        {"bar_end_at": _stamp(5), "feature_as_of": _stamp(5)},
        {"bar_end_at": _stamp(6), "feature_as_of": _stamp(4)},
        {"bar_end_at": _stamp(4), "feature_as_of": _stamp(6)},
    ]
    assert rows_known_at(rows, cutoff) == [rows[0]]
    with pytest.raises(ValueError, match="timezone-aware"):
        rows_known_at(rows, datetime(2024, 1, 7))


def test_each_block_is_served_by_the_model_trained_just_before_it() -> None:
    sessions = 300
    store = MemoryStore()
    report = _run(regime_feature_rows(sessions), store, sessions)

    cutoffs = [_stamp(_cutoff_session(i)) for i in (119, 159, 199, 239, 279)]
    assert [outcome.cutoff for outcome in report.refits] == cutoffs
    assert [outcome.status for outcome in report.refits] == ["fitted"] * 5
    assert report.error is None
    by_cutoff = {record.trained_through: key for key, record in store.records.items()}
    assert sorted(by_cutoff) == cutoffs
    assert len({record.config_hash for record in store.records.values()}) == 1
    served = store.by_bar()
    # Every bar after the first cutoff has exactly one model, the latest one trained before it.
    assert sorted(served) == [_stamp(day) for day in range(_cutoff_session(120), sessions)]
    for bar, entries in served.items():
        assert len(entries) == 1
        expected_cutoff = max(cutoff for cutoff in cutoffs if cutoff < bar)
        assert entries[0][0] == by_cutoff[expected_cutoff]
    for key, record in store.records.items():
        assert record.trained_from == _stamp(WARMUP)
        assert record.model.n_observations == (record.trained_through - _stamp(WARMUP)).days + 1
        assert all(
            bar > record.trained_through for model_key, bar in store.rows if model_key == key
        )
    assert report.rows_written == 2 * len(served)


def test_probabilities_match_a_causal_filter_from_the_training_start() -> None:
    sessions = 200
    store = MemoryStore()
    rows = regime_feature_rows(sessions)
    _run(rows, store, sessions)
    record = min(store.records.values(), key=lambda item: item.trained_through)
    values = np.array(
        [
            [row["value"] for row in rows if row["bar_end_at"] == _stamp(day)]
            for day in range(WARMUP, sessions)
        ],
        dtype=np.float64,
    )
    scaled = (values - record.standardization_mean) / record.standardization_std
    for bar_index in (120, 140, 159):
        # Probabilities at a bar must not depend on anything after that bar.
        expected = service.filtered_proba(record.model, scaled[: bar_index + 1])[-1]
        stored = store.rows[(record.model_key, _stamp(_cutoff_session(bar_index)))]
        assert np.array_equal(np.asarray(stored), expected)


def test_changing_data_after_a_cutoff_leaves_earlier_models_and_probabilities_unchanged() -> None:
    sessions = 300
    original = regime_feature_rows(sessions)
    boundary = _stamp(_cutoff_session(199))
    mutated = [
        {**row, "value": row["value"] * 3.0}
        if row["bar_end_at"] > boundary and row["value"] is not None
        else row
        for row in original
    ]
    # Rows after as_of must be ignored even if a caller passes them in.
    future = regime_feature_rows(sessions + 60, seed=99)[2 * sessions :]
    first, second = MemoryStore(), MemoryStore()
    _run(original, first, sessions)
    _run(mutated + future, second, sessions)

    early = {key for key, record in first.records.items() if record.trained_through <= boundary}
    assert len(early) == 3
    assert early <= set(second.records)
    assert {key: value for key, value in first.rows.items() if key[1] <= boundary} == {
        key: value for key, value in second.rows.items() if key[1] <= boundary
    }
    later_first = {key: value for key, value in first.rows.items() if key[1] > boundary}
    later_second = {key: value for key, value in second.rows.items() if key[1] > boundary}
    assert later_first != later_second


def test_replay_is_a_no_op_and_incremental_runs_match_a_single_run() -> None:
    rows = regime_feature_rows(300)
    incremental, single = MemoryStore(), MemoryStore()
    first = _run(rows, incremental, 185)  # stops inside the second block
    assert first.refits[-1].rows_written > 0
    second = _run(rows, incremental, 300)
    replay = _run(rows, incremental, 300)
    _run(rows, single, 300)

    assert [item.status for item in second.refits] == ["existing", "existing"] + ["fitted"] * 3
    assert second.refits[1].rows_written > 0  # the open block was extended
    assert {item.status for item in replay.refits} == {"existing"}
    assert replay.rows_written == 0
    assert incremental.records.keys() == single.records.keys()
    assert incremental.rows == single.rows


def _failing_at(observations: int) -> Any:
    real = service.fit_gaussian_hmm

    def fit(data: np.ndarray, n_states: int, **kwargs: Any) -> GaussianHMM:
        model = real(data, n_states, **kwargs)
        if data.shape[0] == observations:
            return replace(model, means=np.full_like(model.means, np.nan))
        return model

    return fit


def test_failed_refit_keeps_last_good_model_and_is_never_backfilled(
    monkeypatch: pytest.MonkeyPatch, service_warnings: pytest.LogCaptureFixture
) -> None:
    sessions = 300
    rows = regime_feature_rows(sessions)
    store = MemoryStore()
    monkeypatch.setattr(service, "fit_gaussian_hmm", _failing_at(160))
    report = _run(rows, store, sessions)

    statuses = [item.status for item in report.refits]
    assert statuses == ["fitted", "fallback", "fitted", "fitted", "fitted"]
    fallback = report.refits[1]
    assert fallback.served_by == report.refits[0].served_by
    assert fallback.reason is not None and "non_finite_parameters" in fallback.reason
    assert fallback.cutoff not in {record.trained_through for record in store.records.values()}
    block = [_stamp(day) for day in range(_cutoff_session(160), _cutoff_session(200))]
    assert all((report.refits[0].served_by, bar) in store.rows for bar in block)
    events = [record for record in service_warnings.records if getattr(record, "event", None)]
    assert [record.event for record in events] == ["regime.refit_fallback"]  # type: ignore[attr-defined]

    # The refit would succeed now, but its block is already served: history stays append-only.
    monkeypatch.setattr(service, "fit_gaussian_hmm", fit_gaussian_hmm)
    before = dict(store.rows)
    replay = _run(rows, store, sessions)
    assert [item.status for item in replay.refits][1] == "frozen"
    assert replay.rows_written == 0 and store.rows == before


def test_first_refit_failure_leaves_its_block_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = 240
    store = MemoryStore()
    monkeypatch.setattr(service, "fit_gaussian_hmm", _failing_at(120))
    report = _run(regime_feature_rows(sessions), store, sessions)
    assert report.refits[0].status == "fallback"
    assert report.refits[0].served_by is None and report.refits[0].rows_written == 0
    assert report.refits[1].status == "fitted"
    assert min(bar for _, bar in store.rows) == _stamp(_cutoff_session(160))


def test_data_errors_are_reported_without_raising() -> None:
    rows = regime_feature_rows(200)
    gap = _stamp(100)
    rows = [{**row, "value": None} if row["bar_end_at"] == gap else row for row in rows]
    report = _run(rows, MemoryStore(), 200)
    assert report.error is not None and "missing feature values" in report.error
    assert report.refits == ()
    assert report.summary()["error"] == report.error


def _model(means: list[float], variances: list[float]) -> GaussianHMM:
    k = len(means)
    return GaussianHMM(
        startprob=np.full(k, 1.0 / k),
        transmat=np.full((k, k), 1.0 / k),
        means=np.array(means, dtype=np.float64)[:, None],
        variances=np.array(variances, dtype=np.float64)[:, None],
        log_likelihood=-10.0,
        n_iter=1,
        converged=True,
        n_observations=100,
    )


def test_model_defect_flags_unusable_fits() -> None:
    scaled = np.r_[np.zeros(50) - 1.0, np.zeros(50) + 1.0][:, None]
    good = _model([-1.0, 1.0], [0.01, 0.01])
    assert model_defect(good, scaled, min_state_sessions=10) is None
    assert model_defect(_model([-1.0, np.nan], [0.01, 0.01]), scaled, min_state_sessions=10) == (
        "non_finite_parameters"
    )
    assert model_defect(_model([-1.0, 1.0], [1e-9, 0.01]), scaled, min_state_sessions=10) == (
        "collapsed_variance"
    )
    assert model_defect(_model([-1.0, 40.0], [0.01, 0.01]), scaled, min_state_sessions=10) == (
        "empty_state"
    )


def test_fit_selects_lowest_valid_bic_and_records_rejections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = regime_feature_rows(200)
    values = np.array(
        [
            [row["value"] for row in rows if row["bar_end_at"] == _stamp(day)]
            for day in range(WARMUP, 200)
        ],
        dtype=np.float64,
    )
    real = service.fit_gaussian_hmm

    def fit(data: np.ndarray, n_states: int, **kwargs: Any) -> GaussianHMM:
        model = real(data, n_states, **kwargs)
        return replace(model, variances=model.variances * 0) if n_states == 3 else model

    monkeypatch.setattr(service, "fit_gaussian_hmm", fit)
    fitted = fit_regime_model(values, replace(CONFIG, min_states=1, max_states=3))
    assert fitted.rejected == {3: "collapsed_variance"}
    assert set(fitted.bic) == {1, 2}
    assert fitted.model.n_states == min(fitted.bic, key=lambda key: fitted.bic[key]) == 2
    assert np.allclose(fitted.standardization_mean, values.mean(axis=0))
    with pytest.raises(RefitFailure, match="zero_variance_feature"):
        fit_regime_model(np.ones((50, 2)), CONFIG)


def test_align_states_detects_reordered_and_resized_state_sets() -> None:
    unit = (np.zeros(1), np.ones(1))
    previous = _model([0.0, 5.0], [1.0, 1.2])
    same = align_states(_model([0.1, 5.1], [1.05, 1.25]), *unit, previous, *unit)
    assert same.mapping == ((0, 0), (1, 1)) and not same.label_switch
    assert same.cost == pytest.approx(same.canonical_cost)

    # Canonical order (by variance) now lists the regime near 5 first: a label switch.
    swapped = align_states(_model([5.0, 0.0], [1.1, 1.15]), *unit, previous, *unit)
    assert swapped.mapping == ((0, 1), (1, 0)) and swapped.label_switch
    assert swapped.cost < swapped.canonical_cost

    # A different standardization of the same regimes is not a switch.
    shifted = align_states(
        _model([-1.25, 1.25], [0.25, 0.30]), np.array([2.5]), np.array([2.0]), previous, *unit
    )
    assert shifted.mapping == ((0, 0), (1, 1)) and shifted.cost < 1e-3

    grown = align_states(_model([0.0, 5.0, 20.0], [1.0, 1.2, 9.0]), *unit, previous, *unit)
    assert grown.state_count_changed and grown.mapping == ((0, 0), (1, 1))
    assert not grown.label_switch
    shrunk = align_states(previous, *unit, _model([5.0, 0.0, 20.0], [0.5, 0.9, 9.0]), *unit)
    assert shrunk.mapping == ((0, 1), (1, 0)) and shrunk.label_switch


def _label_switch_rows(flip: bool) -> list[dict[str, Any]]:
    """Two regimes far apart in volatility level whose volatility-of-volatility ranks flip.

    The first 200 sessions give the calm regime the smaller feature-0 variance; in the next 400
    the stressed regime is the tighter one, so the pooled variance order (the canonical state
    order) reverses between the refits at sessions 200 and 600.
    """

    rng = np.random.default_rng(11)
    sessions = 640
    stressed = (np.arange(sessions) // 40) % 2 == 1
    late = np.arange(sessions) >= 200
    calm_sd = np.where(late & flip, 0.016, 0.010)
    stressed_sd = np.where(late & flip, 0.008, 0.012)
    volatility = np.where(stressed, 0.30, 0.10) + np.where(stressed, stressed_sd, calm_sd) * (
        rng.standard_normal(sessions)
    )
    returns = 0.01 * rng.standard_normal(sessions)
    return [
        {
            "instrument_id": 1,
            "feature_name": name,
            "bar_end_at": _stamp(day),
            "feature_as_of": _stamp(day),
            "value": float(value),
        }
        for day in range(sessions)
        for name, value in zip(REGIME_FEATURES, (volatility[day], returns[day]), strict=True)
    ]


@pytest.mark.parametrize("flip", [True, False])
def test_label_switch_between_refits_is_detected_and_logged(
    flip: bool, service_warnings: pytest.LogCaptureFixture
) -> None:
    config = replace(CONFIG, min_training_sessions=200, refit_interval_sessions=400)
    store = MemoryStore()
    report = materialize_instrument(
        _label_switch_rows(flip),
        symbol="SPY",
        instrument_id=1,
        as_of=_stamp(639),
        config=config,
        identities=IDENTITIES,
        store=store,
    )
    first, second = report.refits
    assert first.alignment is None
    assert second.alignment is not None
    records = sorted(store.records.values(), key=lambda item: item.trained_through)
    # Both fits keep canonical order, yet state 0 means the calm regime only in the first one.
    calm_first = records[0].model.means[0, 0] * records[0].standardization_std[0]
    calm_second = records[1].model.means[0, 0] * records[1].standardization_std[0]
    assert calm_first + records[0].standardization_mean[0] < 0.2
    switched = bool(calm_second + records[1].standardization_mean[0] > 0.2)
    assert switched is flip
    assert second.alignment.label_switch is flip
    assert second.alignment.mapping == (((0, 1), (1, 0)) if flip else ((0, 0), (1, 1)))
    assert report.label_switches == int(flip)
    warnings = [
        record
        for record in service_warnings.records
        if getattr(record, "event", "") == "regime.label_switch"
    ]
    assert len(warnings) == int(flip)
    if flip:
        context = warnings[0].context  # type: ignore[attr-defined]
        assert context["previous_model_key"] == records[0].model_key
        assert context["mapping"] == [(0, 1), (1, 0)]


def test_config_validation_and_family_hash() -> None:
    with pytest.raises(ValueError, match="state range"):
        replace(CONFIG, min_states=3, max_states=2)
    with pytest.raises(ValueError, match="twice max_states"):
        replace(CONFIG, min_training_sessions=3)
    with pytest.raises(ValueError, match="unique"):
        replace(CONFIG, emission_features=(REGIME_FEATURES[0], REGIME_FEATURES[0]))
    family = model_family(CONFIG, 7)
    assert family.instrument_id == 7 and family.model_name == "gaussian_hmm"
    assert model_family(replace(CONFIG, refit_interval_sessions=41), 7) != family
    assert model_family(replace(CONFIG, seed=1), 7) != family
    with pytest.raises(KeyError, match="unknown feature"):
        model_family(replace(CONFIG, emission_features=("not_a_feature",)), 7)
