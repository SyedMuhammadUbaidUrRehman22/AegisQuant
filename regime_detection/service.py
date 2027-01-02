"""Walk-forward regime materialization: periodic refits that publish past-only probabilities.

For each instrument the emission timeline is cut into a fixed refit schedule. At cutoff ``c`` the
model sees only feature rows knowable at ``c``: standardization, BIC state-count selection and
multi-restart EM all use training rows alone. Its filtered probabilities are then written only for
bars after ``c`` up to the next cutoff, computed by one forward pass from the model's first
training row with the parameters held fixed, so the probability at bar ``t`` uses data up to ``t``
and every stored row satisfies ``trained_through < bar_end_at`` as ``read_point_in_time``
requires. Smoothed probabilities are never written.

History is append-only. A cutoff that already has a model is never refit, a later ``as_of`` only
extends the open block and adds new cutoffs, and no model is created behind bars that are already
served. A refit that fails leaves no rows and the last good model keeps serving.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol

import numpy as np
from sqlalchemy import Engine

from feature_engineering.persistence import FeatureRepository
from feature_engineering.registry import FeatureRegistry
from regime_detection.alignment import MAX_ALIGNABLE_STATES, StateAlignment, align_states
from regime_detection.artifacts import (
    ConfigValue,
    FeatureIdentity,
    RegimeModelRecord,
    config_hash,
    emission_data_hash,
    feature_identities_from_registry,
)
from regime_detection.features import build_emission_matrix
from regime_detection.hmm.gaussian import (
    FloatArray,
    GaussianHMM,
    filtered_proba,
    fit_gaussian_hmm,
    smoothed_proba,
)
from regime_detection.persistence import ModelFamily, RegimeRepository, StoredRegimeModel
from regime_detection.tables import MAX_STATES

logger = logging.getLogger(__name__)

PROBABILITY_KIND = "filtered"
VARIANCE_FLOOR = 1e-8
# A state narrower than this, in training-standardized units, has collapsed onto a few points.
COLLAPSED_VARIANCE = 1e-6
_SUM_TOLERANCE = 1e-9

RefitStatus = Literal["fitted", "existing", "fallback", "frozen"]
# A Stage 2 feature row: a ``RowMapping`` from ``FeatureRepository.read_as_of`` or a plain dict.
FeatureRow = Mapping[Any, Any]


class RefitFailure(Exception):
    """A refit produced no usable model; the caller keeps serving the last good one."""


@dataclass(frozen=True)
class WalkForwardConfig:
    """Fit and schedule settings; everything except the instrument list is hashed into the
    model family, so changing any of it starts a separate, fully re-materialized history."""

    model_name: str
    model_version: int
    emission_features: tuple[str, ...]
    min_states: int
    max_states: int
    n_restarts: int
    seed: int
    max_iter: int
    tol: float
    min_state_sessions: float
    refit_interval_sessions: int
    min_training_sessions: int

    def __post_init__(self) -> None:
        if not self.model_name or len(self.model_name) > 64 or self.model_version < 1:
            raise ValueError("model name must be 1-64 characters and version positive")
        names = tuple(self.emission_features)
        if not names or len(set(names)) != len(names):
            raise ValueError("emission_features must be nonempty and unique")
        if not 1 <= self.min_states <= self.max_states <= min(MAX_STATES, MAX_ALIGNABLE_STATES):
            raise ValueError("state range must satisfy 1 <= min_states <= max_states <= 8")
        if self.n_restarts < 1 or self.seed < 0 or self.max_iter < 1:
            raise ValueError("n_restarts and max_iter must be positive and seed nonnegative")
        if not (math.isfinite(self.tol) and self.tol > 0):
            raise ValueError("tol must be finite and positive")
        if not (math.isfinite(self.min_state_sessions) and self.min_state_sessions >= 0):
            raise ValueError("min_state_sessions must be finite and nonnegative")
        if self.refit_interval_sessions < 1:
            raise ValueError("refit_interval_sessions must be positive")
        if self.min_training_sessions < max(2 * self.max_states, 2):
            raise ValueError("min_training_sessions must be at least twice max_states")

    def fit_config(self, identities: Sequence[FeatureIdentity]) -> dict[str, ConfigValue]:
        """The hashed configuration stored with every model of the family."""

        if tuple(item.name for item in identities) != tuple(self.emission_features):
            raise ValueError("feature identities must follow emission_features order")
        return {
            "algorithm": "gaussian_hmm_diagonal",
            "emission_features": ",".join(
                f"{item.name}:{item.version}:{item.definition_hash}" for item in identities
            ),
            "standardization": "training_zscore",
            "state_selection": "bic",
            "min_states": self.min_states,
            "max_states": self.max_states,
            "n_restarts": self.n_restarts,
            "seed": self.seed,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "variance_floor": VARIANCE_FLOOR,
            "collapsed_variance": COLLAPSED_VARIANCE,
            "min_state_sessions": self.min_state_sessions,
            "training_window": "expanding",
            "refit_interval_sessions": self.refit_interval_sessions,
            "min_training_sessions": self.min_training_sessions,
            "probabilities": PROBABILITY_KIND,
        }


def model_family(
    config: WalkForwardConfig, instrument_id: int, registry: FeatureRegistry | None = None
) -> ModelFamily:
    """The family ``read_point_in_time`` needs to serve this configuration's history."""

    identities = feature_identities_from_registry(config.emission_features, registry)
    return ModelFamily(
        config.model_name,
        config.model_version,
        config_hash(config.fit_config(identities)),
        instrument_id,
    )


def refit_schedule(
    n_sessions: int, *, min_training_sessions: int, refit_interval_sessions: int
) -> tuple[int, ...]:
    """Timeline row indices of refit cutoffs; cutoff ``k`` trains on rows ``0..i_k`` inclusive.

    ``i_k = min_training_sessions - 1 + k * refit_interval_sessions``. Positions depend only on
    how many sessions precede them, so a later ``as_of`` appends cutoffs and never moves one.
    Cutoff ``i_k`` serves rows ``i_k + 1 .. i_k + refit_interval_sessions``.
    """

    if min_training_sessions < 1 or refit_interval_sessions < 1:
        raise ValueError("min_training_sessions and refit_interval_sessions must be positive")
    return tuple(range(min_training_sessions - 1, max(n_sessions, 0), refit_interval_sessions))


def rows_known_at(rows: Sequence[FeatureRow], cutoff: datetime) -> list[FeatureRow]:
    """Feature rows a reader at ``cutoff`` could see: the ``FeatureRepository.read_as_of`` rule."""

    if cutoff.utcoffset() is None:
        raise ValueError("cutoff must be timezone-aware")
    return [row for row in rows if row["bar_end_at"] <= cutoff and row["feature_as_of"] <= cutoff]


@dataclass(frozen=True)
class FittedRegimeModel:
    """The BIC-selected valid fit at one cutoff, with its training-only standardization."""

    model: GaussianHMM
    standardization_mean: FloatArray
    standardization_std: FloatArray
    bic: dict[int, float]
    rejected: dict[int, str]


def model_defect(
    model: GaussianHMM, scaled: FloatArray, *, min_state_sessions: float
) -> str | None:
    """Why a fitted model is unusable, or None.

    Checks finiteness, collapsed variances, and the expected number of training sessions in each
    state. Occupancy uses smoothed posteriors over the training rows only; they are an in-sample
    diagnostic here and are never stored or served.
    """

    arrays = (model.startprob, model.transmat, model.means, model.variances)
    if not all(np.all(np.isfinite(array)) for array in arrays) or not math.isfinite(
        model.log_likelihood
    ):
        return "non_finite_parameters"
    if np.any(model.variances <= COLLAPSED_VARIANCE):
        return "collapsed_variance"
    occupancy = smoothed_proba(model, scaled).sum(axis=0)
    if not np.all(np.isfinite(occupancy)):
        return "non_finite_posterior"
    if float(occupancy.min()) < min_state_sessions:
        return "empty_state"
    return None


def fit_regime_model(training: FloatArray, config: WalkForwardConfig) -> FittedRegimeModel:
    """Standardize on training rows, fit each candidate state count, keep the lowest valid BIC.

    Raises ``RefitFailure`` when the data cannot be standardized or no candidate is valid.
    """

    values = np.asarray(training, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or not np.all(np.isfinite(values)):
        raise RefitFailure("training data must be a finite 2-D array with at least two rows")
    mean, std = values.mean(axis=0), values.std(axis=0)
    if not np.all(std > 0):
        raise RefitFailure("zero_variance_feature")
    scaled = (values - mean) / std
    candidates: dict[int, GaussianHMM] = {}
    rejected: dict[int, str] = {}
    # Overflow or NaN inside EM is detected explicitly below rather than surfaced as warnings.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        for n_states in range(config.min_states, config.max_states + 1):
            try:
                model = fit_gaussian_hmm(
                    scaled,
                    n_states,
                    n_restarts=config.n_restarts,
                    seed=config.seed,
                    max_iter=config.max_iter,
                    tol=config.tol,
                    variance_floor=VARIANCE_FLOOR,
                )
            except ValueError as error:
                rejected[n_states] = f"fit_error: {error}"
                continue
            defect = model_defect(model, scaled, min_state_sessions=config.min_state_sessions)
            if defect is None and not math.isfinite(model.bic):
                defect = "non_finite_bic"
            if defect is None:
                candidates[n_states] = model
            else:
                rejected[n_states] = defect
    if not candidates:
        detail = ", ".join(f"{key}={reason}" for key, reason in sorted(rejected.items()))
        raise RefitFailure(f"no valid state count ({detail})")
    chosen = min(candidates, key=lambda key: (candidates[key].bic, key))
    return FittedRegimeModel(
        model=candidates[chosen],
        standardization_mean=mean,
        standardization_std=std,
        bic={key: candidates[key].bic for key in sorted(candidates)},
        rejected=rejected,
    )


def _valid_probabilities(values: FloatArray) -> bool:
    if values.size == 0:
        return True
    return bool(
        np.all(np.isfinite(values))
        and np.all(values >= 0)
        and np.all(values <= 1)
        and np.all(np.abs(values.sum(axis=1) - 1.0) <= _SUM_TOLERANCE)
    )


class RegimeStore(Protocol):
    """The persistence operations materialization needs; ``RegimeRepository`` implements it."""

    def family_models(self, family: ModelFamily) -> Sequence[StoredRegimeModel]: ...

    def latest_bar(self, family: ModelFamily, kind: str = ...) -> datetime | None: ...

    def save_model_with_probabilities(
        self,
        record: RegimeModelRecord,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: FloatArray,
    ) -> tuple[bool, int]: ...

    def write_probabilities(
        self,
        model_key: str,
        kind: str,
        timestamps: Sequence[datetime],
        probabilities: FloatArray,
    ) -> int: ...


@dataclass(frozen=True)
class RefitOutcome:
    """What happened at one scheduled cutoff during this run.

    ``fitted``: new model stored. ``existing``: model already stored, reused. ``fallback``: the
    refit failed and the last good model (``served_by``, possibly None) serves the block.
    ``frozen``: no model at this cutoff but later bars are already served by an earlier model (a
    past fallback), so no model is created behind them.
    """

    cutoff: datetime
    status: RefitStatus
    served_by: str | None
    n_states: int | None
    block_bars: int
    rows_written: int
    bic: dict[int, float] = field(default_factory=dict)
    rejected: dict[int, str] = field(default_factory=dict)
    alignment: StateAlignment | None = None
    reason: str | None = None


@dataclass(frozen=True)
class InstrumentMaterialization:
    symbol: str
    instrument_id: int | None
    config_hash: str
    refits: tuple[RefitOutcome, ...] = ()
    error: str | None = None

    def count(self, status: RefitStatus) -> int:
        return sum(outcome.status == status for outcome in self.refits)

    @property
    def label_switches(self) -> int:
        return sum(
            outcome.alignment is not None and outcome.alignment.label_switch
            for outcome in self.refits
        )

    @property
    def rows_written(self) -> int:
        return sum(outcome.rows_written for outcome in self.refits)

    def summary(self) -> dict[str, object]:
        """Compact JSON-safe counts for the CLI."""

        own_models = [
            outcome for outcome in self.refits if outcome.status in ("fitted", "existing")
        ]
        state_counts = Counter(str(outcome.n_states) for outcome in own_models)
        return {
            "symbol": self.symbol,
            "instrument_id": self.instrument_id,
            "config_hash": self.config_hash,
            "refits": len(self.refits),
            "fitted": self.count("fitted"),
            "existing": self.count("existing"),
            "fallback": self.count("fallback"),
            "frozen": self.count("frozen"),
            "label_switches": self.label_switches,
            "rows_written": self.rows_written,
            "state_counts": dict(sorted(state_counts.items())),
            "last_cutoff": self.refits[-1].cutoff.isoformat() if self.refits else None,
            "error": self.error,
        }


@dataclass(frozen=True)
class RegimeMaterialization:
    as_of: datetime
    instruments: tuple[InstrumentMaterialization, ...]

    @property
    def passed(self) -> bool:
        return all(item.error is None for item in self.instruments)

    def summary(self) -> dict[str, object]:
        return {
            "as_of": self.as_of.isoformat(),
            "passed": self.passed,
            "instruments": [item.summary() for item in self.instruments],
        }


def _log(level: int, event: str, **context: object) -> None:
    rendered = " ".join(f"{key}={value}" for key, value in context.items())
    logger.log(level, "%s %s", event, rendered, extra={"event": event, "context": context})


@dataclass
class _Timeline:
    stamps: list[datetime]
    values: FloatArray
    position: dict[datetime, int]

    def probabilities(self, serving: StoredRegimeModel, first: int, last: int) -> FloatArray:
        """Filtered probabilities for rows ``first..last`` from one pass over the model's training
        start through ``last`` with fixed parameters; row ``t`` depends on rows up to ``t`` only."""

        start = self.position.get(serving.trained_from)
        if start is None:
            raise ValueError(
                f"model {serving.model_key} starts at {serving.trained_from.isoformat()}, "
                "which is not in the current emission timeline"
            )
        if first > last:
            return np.empty((0, serving.model.n_states))
        scaled = (self.values[start : last + 1] - serving.standardization_mean) / (
            serving.standardization_std
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            return filtered_proba(serving.model, scaled)[first - start :]


def materialize_instrument(
    rows: Sequence[FeatureRow],
    *,
    symbol: str,
    instrument_id: int,
    as_of: datetime,
    config: WalkForwardConfig,
    identities: tuple[FeatureIdentity, ...],
    store: RegimeStore,
) -> InstrumentMaterialization:
    """Walk one instrument's refit schedule up to ``as_of`` and persist what is missing.

    ``rows`` are Stage 2 feature rows (as from ``FeatureRepository.read_as_of``); rows not knowable
    at ``as_of`` are ignored. Data errors stop this instrument and are returned in ``error``
    alongside the outcomes completed before it; every completed cutoff was committed atomically.
    """

    fit_config = config.fit_config(identities)
    family = ModelFamily(
        config.model_name, config.model_version, config_hash(fit_config), instrument_id
    )
    outcomes: list[RefitOutcome] = []

    def failed(error: Exception) -> InstrumentMaterialization:
        _log(logging.ERROR, "regime.instrument_failed", symbol=symbol, error=error)
        return InstrumentMaterialization(
            symbol, instrument_id, family.config_hash, tuple(outcomes), str(error)
        )

    try:
        names = set(config.emission_features)
        own_rows = [
            row
            for row in rows_known_at(rows, as_of)
            if row["instrument_id"] == instrument_id and row["feature_name"] in names
        ]
        matrix = build_emission_matrix(own_rows, instrument_id, config.emission_features)
        stamps = [stamp.to_pydatetime() for stamp in matrix.timestamps]
        timeline = _Timeline(
            stamps, matrix.values, {stamp: index for index, stamp in enumerate(stamps)}
        )
        cutoffs = refit_schedule(
            len(stamps),
            min_training_sessions=config.min_training_sessions,
            refit_interval_sessions=config.refit_interval_sessions,
        )
        stored = {model.trained_through: model for model in store.family_models(family)}
        watermark = store.latest_bar(family, PROBABILITY_KIND)
    except (ValueError, KeyError) as error:
        return failed(error)

    current: StoredRegimeModel | None = None
    for index in cutoffs:
        cutoff = stamps[index]
        last = min(index + config.refit_interval_sessions, len(stamps) - 1)
        first = index + 1
        while first <= last and watermark is not None and stamps[first] <= watermark:
            first += 1
        block_bars = last - index
        try:
            existing = stored.get(cutoff)
            if existing is not None or (watermark is not None and cutoff < watermark):
                status: RefitStatus = "existing" if existing is not None else "frozen"
                current = existing or current
                written = _serve(store, timeline, current, first, last)
                outcome = RefitOutcome(
                    cutoff=cutoff,
                    status=status,
                    served_by=current.model_key if current else None,
                    n_states=current.model.n_states if current else None,
                    block_bars=block_bars,
                    rows_written=written,
                    reason=None if existing else "later bars already served by an earlier model",
                )
            else:
                try:
                    candidate, record, fitted = _fit_at(
                        own_rows, timeline, index, instrument_id, config, identities, fit_config
                    )
                    probabilities = timeline.probabilities(candidate, first, last)
                    if not _valid_probabilities(probabilities):
                        raise RefitFailure("invalid_probabilities")
                except RefitFailure as failure:
                    written = _serve(store, timeline, current, first, last)
                    outcome = RefitOutcome(
                        cutoff=cutoff,
                        status="fallback",
                        served_by=current.model_key if current else None,
                        n_states=current.model.n_states if current else None,
                        block_bars=block_bars,
                        rows_written=written,
                        reason=str(failure),
                    )
                    _log(
                        logging.WARNING,
                        "regime.refit_fallback",
                        symbol=symbol,
                        cutoff=cutoff.isoformat(),
                        reason=failure,
                        served_by=outcome.served_by,
                        rows_written=written,
                    )
                else:
                    alignment = (
                        None
                        if current is None
                        else align_states(
                            candidate.model,
                            candidate.standardization_mean,
                            candidate.standardization_std,
                            current.model,
                            current.standardization_mean,
                            current.standardization_std,
                        )
                    )
                    _, written = store.save_model_with_probabilities(
                        record, PROBABILITY_KIND, stamps[first : last + 1], probabilities
                    )
                    if alignment is not None and alignment.label_switch:
                        _log(
                            logging.WARNING,
                            "regime.label_switch",
                            symbol=symbol,
                            cutoff=cutoff.isoformat(),
                            model_key=candidate.model_key,
                            previous_model_key=current.model_key if current else None,
                            mapping=list(alignment.mapping),
                            cost=round(alignment.cost, 6),
                            canonical_cost=round(alignment.canonical_cost, 6),
                        )
                    current = candidate
                    outcome = RefitOutcome(
                        cutoff=cutoff,
                        status="fitted",
                        served_by=candidate.model_key,
                        n_states=candidate.model.n_states,
                        block_bars=block_bars,
                        rows_written=written,
                        bic=fitted.bic,
                        rejected=fitted.rejected,
                        alignment=alignment,
                    )
        except (ValueError, KeyError) as error:
            return failed(error)
        outcomes.append(outcome)
        if outcome.served_by is not None and first <= last:
            watermark = stamps[last]
        _log(
            logging.INFO,
            "regime.refit",
            symbol=symbol,
            cutoff=cutoff.isoformat(),
            status=outcome.status,
            served_by=outcome.served_by,
            n_states=outcome.n_states,
            rows_written=outcome.rows_written,
        )
    result = InstrumentMaterialization(symbol, instrument_id, family.config_hash, tuple(outcomes))
    _log(logging.INFO, "regime.instrument_materialized", **result.summary())
    return result


def _fit_at(
    own_rows: Sequence[FeatureRow],
    timeline: _Timeline,
    index: int,
    instrument_id: int,
    config: WalkForwardConfig,
    identities: tuple[FeatureIdentity, ...],
    fit_config: Mapping[str, ConfigValue],
) -> tuple[StoredRegimeModel, RegimeModelRecord, FittedRegimeModel]:
    cutoff = timeline.stamps[index]
    training = build_emission_matrix(
        rows_known_at(own_rows, cutoff), instrument_id, config.emission_features
    )
    if [stamp.to_pydatetime() for stamp in training.timestamps] != timeline.stamps[: index + 1]:
        raise ValueError(f"training rows known at {cutoff.isoformat()} disagree with the timeline")
    fitted = fit_regime_model(training.values, config)
    record = RegimeModelRecord(
        model_name=config.model_name,
        model_version=config.model_version,
        instrument_id=instrument_id,
        feature_identities=identities,
        config=fit_config,
        data_hash=emission_data_hash(training),
        trained_from=timeline.stamps[0],
        trained_through=cutoff,
        model=fitted.model,
        standardization_mean=fitted.standardization_mean,
        standardization_std=fitted.standardization_std,
    )
    candidate = StoredRegimeModel(
        model_key=record.model_key,
        trained_from=record.trained_from,
        trained_through=record.trained_through,
        data_hash=record.data_hash,
        model=fitted.model,
        standardization_mean=fitted.standardization_mean,
        standardization_std=fitted.standardization_std,
    )
    return candidate, record, fitted


def _serve(
    store: RegimeStore,
    timeline: _Timeline,
    serving: StoredRegimeModel | None,
    first: int,
    last: int,
) -> int:
    """Write the not-yet-stored rows ``first..last`` from an already stored model."""

    if serving is None or first > last:
        return 0
    probabilities = timeline.probabilities(serving, first, last)
    if not _valid_probabilities(probabilities):
        raise ValueError(f"model {serving.model_key} produced invalid probabilities")
    return store.write_probabilities(
        serving.model_key, PROBABILITY_KIND, timeline.stamps[first : last + 1], probabilities
    )


def materialize_regimes(
    engine: Engine,
    *,
    as_of: datetime,
    config: WalkForwardConfig,
    symbols: Sequence[str],
    registry: FeatureRegistry | None = None,
) -> RegimeMaterialization:
    """Materialize walk-forward regime history for each symbol as of ``as_of``.

    Feature rows are read once with ``FeatureRepository.read_as_of(as_of)``; each cutoff then
    narrows them to what was knowable at that cutoff. Re-running the same ``as_of`` writes
    nothing; a later one appends. Unknown symbols and per-instrument data errors are reported, not
    raised, so one instrument cannot block the others.
    """

    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    selected = registry or FeatureRegistry()
    identities = feature_identities_from_registry(config.emission_features, selected)
    family_hash = config_hash(config.fit_config(identities))
    repository = RegimeRepository(engine)
    requested = tuple(dict.fromkeys(symbols))
    resolved = repository.resolve_instruments(requested)
    rows = FeatureRepository(engine).read_as_of(
        as_of, registry=selected, instrument_ids=tuple(resolved.values())
    )
    results: list[InstrumentMaterialization] = []
    for symbol in requested:
        instrument_id = resolved.get(symbol)
        if instrument_id is None:
            _log(logging.ERROR, "regime.instrument_failed", symbol=symbol, error="unknown")
            results.append(
                InstrumentMaterialization(
                    symbol, None, family_hash, error="unknown or inactive instrument"
                )
            )
            continue
        results.append(
            materialize_instrument(
                rows,
                symbol=symbol,
                instrument_id=instrument_id,
                as_of=as_of,
                config=config,
                identities=identities,
                store=repository,
            )
        )
    return RegimeMaterialization(as_of, tuple(results))
