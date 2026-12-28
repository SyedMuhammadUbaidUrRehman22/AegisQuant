"""Point-in-time calibration of Stage 5 simulation parameters from Stage 2 and Stage 3 outputs.

Timing. Stage 3's filtered probability at session ``t`` conditions on the emissions of ``t``, which
include the return earned over ``t`` (previous close to close of ``t``). It therefore describes the
state that generated the return stamped ``t``, so probabilities and returns are paired on the same
``bar_end_at`` with no shift. The probability at the last observed session is exactly
``RegimeParameters.initial``, and the first simulated session is one transition later.

Covariances are unbiased (weighted) sample covariances shrunk with the Ledoit-Wolf plug-in
intensity ``sum Var(s_ij) / sum (s_ij - f_ij)^2``, clipped to [0, 1]:

- The regime-free target ``f`` keeps every sample variance and sets correlations to zero. The
  intensity is computed on correlations so it does not depend on asset scale. A scaled-identity
  target would be wrong here: it would pull short Treasuries and oil toward one common variance.
- The target for each state is the shrunk pooled covariance over the same sessions.

The intensity assumes serially independent observations. Volatility clustering makes the true
sampling error larger, so the applied shrinkage is on the low side.

Drift. ``zero`` (the default) sets the expected simple return to zero, ``log_mean = -diag(cov)/2``.
Historical means are too noisy to be a default: the standard error of an annualized mean is
``volatility / sqrt(years)``, about 8% a year for a 17.5% volatility asset over five years, as large
as any plausible premium. ``historical`` uses the sample mean log return. Both report the sample
mean and its standard error.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cached_property
from itertools import pairwise
from typing import Any, Literal, Protocol

import numpy as np

from data_pipeline.ingestion.calendars import SessionCalendar
from data_pipeline.schema.hashing import sha256_bytes
from monte_carlo.artifacts import ConfigValue
from monte_carlo.contracts import FloatArray, MarketParameters, RegimeParameters
from regime_detection.alignment import align_states, emission_moments
from regime_detection.persistence import ModelFamily, StoredRegimeModel

RETURN_FEATURE = "adjusted_log_return_1d"
DEFAULT_MIN_STATE_SESSIONS = 63.0
DEFAULT_MAX_LABEL_DRIFT = 1.0
_SUM_TOLERANCE = 1e-9

DriftPolicy = Literal["zero", "historical"]
UnavailableReason = Literal["no_history", "stale", "inconsistent_labels", "thin_state"]
# A stored row: a ``RowMapping`` from a repository or a plain dict.
Row = Mapping[Any, Any]


def _require_aware(as_of: datetime) -> None:
    if as_of != as_of or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")


@dataclass(frozen=True)
class ReturnPanel:
    """Fully observed daily log returns, shape ``(sessions, instruments)``.

    ``sessions`` holds each session's ``bar_end_at``; every value was knowable at ``as_of``.
    """

    instrument_ids: tuple[int, ...]
    sessions: tuple[datetime, ...]
    values: FloatArray
    as_of: datetime

    def __post_init__(self) -> None:
        _require_aware(self.as_of)
        if not self.instrument_ids or len(set(self.instrument_ids)) != len(self.instrument_ids):
            raise ValueError("instrument_ids must be nonempty and unique")
        if self.values.shape != (len(self.sessions), len(self.instrument_ids)):
            raise ValueError("values must be (sessions, instruments)")
        if len(self.sessions) < 2 or not np.all(np.isfinite(self.values)):
            raise ValueError("a panel needs at least two sessions and finite returns")
        if any(stamp.utcoffset() is None for stamp in self.sessions):
            raise ValueError("sessions must be timezone-aware")
        if any(later <= earlier for earlier, later in pairwise(self.sessions)):
            raise ValueError("sessions must be strictly increasing")
        if self.sessions[-1] > self.as_of:
            raise ValueError("sessions must not follow as_of")

    @cached_property
    def data_hash(self) -> str:
        """SHA-256 of the instruments, session times and float64 bytes. ``as_of`` is excluded, so
        the same data read later hashes the same."""

        header = {
            "feature": RETURN_FEATURE,
            "instrument_ids": list(self.instrument_ids),
            "sessions": [stamp.astimezone(UTC).isoformat() for stamp in self.sessions],
        }
        digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
        digest.update(np.ascontiguousarray(self.values, dtype="<f8").tobytes())
        return digest.hexdigest()


def build_return_panel(
    rows: Sequence[Row],
    instrument_ids: Sequence[int],
    *,
    as_of: datetime,
    lookback_sessions: int,
    calendar: SessionCalendar | None,
) -> ReturnPanel:
    """The last ``lookback_sessions`` sessions knowable at ``as_of``, in ``instrument_ids`` order.

    Nothing is filled. A session missing or null for any instrument raises. A session absent for
    every instrument is visible only against an exchange calendar, so ``calendar`` must be passed
    explicitly; with one, the panel must also reach the last session completed by ``as_of``.
    """

    _require_aware(as_of)
    ids = tuple(instrument_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("instrument_ids must be nonempty and unique")
    if lookback_sessions < 2:
        raise ValueError("lookback_sessions must be at least 2")
    column = {instrument_id: index for index, instrument_id in enumerate(ids)}
    observed: dict[tuple[datetime, int], float | None] = {}
    for row in rows:
        if (
            row["feature_name"] != RETURN_FEATURE
            or row["instrument_id"] not in column
            or row["bar_end_at"] > as_of
            or row["feature_as_of"] > as_of
        ):
            continue
        key = (row["bar_end_at"], row["instrument_id"])
        if key in observed:
            raise ValueError("duplicate return rows; select a single feature version first")
        observed[key] = row["value"]
    sessions = tuple(sorted({stamp for stamp, _ in observed}))[-lookback_sessions:]
    if len(sessions) < lookback_sessions:
        raise ValueError(f"only {len(sessions)} of {lookback_sessions} sessions are available")
    if calendar is not None:
        expected = {
            calendar.bounds(day)[1]
            for day in calendar.expected_completed_sessions(
                sessions[0].astimezone(UTC).date(),
                as_of.astimezone(UTC).date() + timedelta(days=1),
                as_of=as_of,
            )
        }
        mismatched = sorted(expected.symmetric_difference(sessions))
        if mismatched:
            raise ValueError(
                f"{len(mismatched)} sessions disagree with the {calendar.code} calendar, "
                f"first {mismatched[0].isoformat()}"
            )
    values = np.empty((len(sessions), len(ids)), dtype=np.float64)
    for position, stamp in enumerate(sessions):
        for instrument_id, index in column.items():
            value = observed.get((stamp, instrument_id))
            if value is None:
                raise ValueError(
                    f"instrument {instrument_id} has no return at {stamp.isoformat()}; "
                    "refusing to fill the gap"
                )
            values[position, index] = value
    return ReturnPanel(ids, sessions, values, as_of)


class FeatureReader(Protocol):
    """The Stage 2 read calibration needs; ``FeatureRepository`` implements it."""

    def read_as_of(self, as_of: datetime) -> Sequence[Row]: ...


def read_return_panel(
    repository: FeatureReader,
    instrument_ids: Sequence[int],
    *,
    as_of: datetime,
    lookback_sessions: int,
    calendar: SessionCalendar | None,
) -> ReturnPanel:
    """``build_return_panel`` on ``repository.read_as_of(as_of)``."""

    return build_return_panel(
        repository.read_as_of(as_of),
        instrument_ids,
        as_of=as_of,
        lookback_sessions=lookback_sessions,
        calendar=calendar,
    )


@dataclass(frozen=True)
class MarketCalibration:
    """Parameters plus what is needed to judge them. Means and errors are per session.

    ``sample_log_mean`` and its standard error are reported under every drift policy.
    ``sample_condition_number`` is that of the covariance before shrinkage (inf if singular).
    """

    parameters: MarketParameters
    drift: DriftPolicy
    shrinkage: float
    effective_sessions: float
    sample_log_mean: FloatArray
    mean_standard_error: FloatArray
    sample_condition_number: float

    @property
    def condition_number(self) -> float:
        return _condition_number(self.parameters.covariance)


def _condition_number(covariance: FloatArray) -> float:
    eigenvalues = np.linalg.eigvalsh(covariance)
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
    # Below this the smallest eigenvalue is rounding noise.
    if smallest <= largest * len(eigenvalues) * np.finfo(np.float64).eps:
        return float("inf")
    return largest / smallest


def _weighted_moments(
    values: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean, centered values and unbiased covariance for weights that sum to one."""

    mean = weights @ values
    centered = values - mean
    covariance = (centered * weights[:, None]).T @ centered / (1.0 - weights @ weights)
    return mean, centered, (covariance + covariance.T) / 2.0


def _entry_variance(scaled: FloatArray, weights: FloatArray) -> FloatArray:
    """Estimated sampling variance of each entry of ``sum_t w_t z_t z_t'``.

    ``sum_t w_t^2 (z_ti z_tj - s_ij)^2``; with equal weights this is Ledoit-Wolf's ``pi_ij / T``.
    """

    moment = (scaled * weights[:, None]).T @ scaled
    squared = weights**2
    squares = scaled**2
    return np.asarray(
        (squares * squared[:, None]).T @ squares
        - 2.0 * moment * ((scaled * squared[:, None]).T @ scaled)
        + moment**2 * squared.sum(),
        dtype=np.float64,
    )


def _intensity(variance: FloatArray, distance: FloatArray) -> float:
    """Ledoit-Wolf plug-in intensity; a sample equal to its target is all target."""

    denominator = float(np.sum(distance**2))
    if denominator <= 0.0:
        return 1.0
    return float(np.clip(np.sum(variance) / denominator, 0.0, 1.0))


def _log_mean(drift: DriftPolicy, sample_mean: FloatArray, covariance: FloatArray) -> FloatArray:
    if drift == "historical":
        return sample_mean
    if drift == "zero":
        return np.asarray(-np.diag(covariance) / 2.0, dtype=np.float64)
    raise ValueError(f"unsupported drift policy: {drift!r}")


def estimate_market_parameters(
    panel: ReturnPanel, *, drift: DriftPolicy = "zero"
) -> MarketCalibration:
    """Regime-free parameters: sample variances with correlations shrunk toward zero."""

    return _market(panel.instrument_ids, panel.values, drift)


def estimate_ewma_parameters(
    panel: ReturnPanel, decay: float, *, drift: DriftPolicy = "zero"
) -> MarketCalibration:
    """Regime-free parameters in which a session counts ``decay`` times as much as the next one.

    This is the estimator for one regime, with these weights in place of the regime's probabilities.
    It is therefore shrunk toward the equally weighted estimate.
    """

    if not 0 < decay < 1:
        raise ValueError("decay must be between 0 and 1")
    ages = np.arange(len(panel.sessions), dtype=np.float64)[::-1]
    return _state(panel.values, decay**ages, estimate_market_parameters(panel, drift=drift), drift)


def _market(
    instrument_ids: tuple[int, ...], values: FloatArray, drift: DriftPolicy
) -> MarketCalibration:
    count = values.shape[0]
    weights = np.full(count, 1.0 / count)
    mean, centered, sample = _weighted_moments(values, weights)
    # A constant column leaves rounding noise in the variance, so test the values themselves.
    if np.any(np.ptp(values, axis=0) == 0):
        raise ValueError("an instrument has constant returns; its correlations are undefined")
    scale = np.sqrt(weights @ centered**2)
    scaled = centered / scale
    off_diagonal = ~np.eye(len(instrument_ids), dtype=bool)
    if len(instrument_ids) == 1:
        shrinkage = 0.0
    else:
        correlation = (scaled * weights[:, None]).T @ scaled
        shrinkage = _intensity(
            _entry_variance(scaled, weights)[off_diagonal], correlation[off_diagonal]
        )
    covariance = np.where(off_diagonal, (1.0 - shrinkage) * sample, sample)
    return MarketCalibration(
        parameters=MarketParameters(instrument_ids, _log_mean(drift, mean, covariance), covariance),
        drift=drift,
        shrinkage=shrinkage,
        effective_sessions=float(count),
        sample_log_mean=mean,
        mean_standard_error=np.sqrt(np.diag(sample) / count),
        sample_condition_number=_condition_number(sample),
    )


@dataclass(frozen=True)
class RegimeUnavailable:
    """Why no regime parameters exist. Callers must record ``reason`` when they fall back to
    regime-free parameters.

    ``latest_probability`` is the last session with a regime probability and ``trained_through`` the
    end of its model's training data. Both are None when the window holds no probability.
    """

    reason: UnavailableReason
    detail: str
    latest_probability: datetime | None = None
    trained_through: datetime | None = None


@dataclass(frozen=True)
class RegimeCalibration:
    """Regime parameters in the serving model's state order, with one diagnostic per state.

    ``expected_sessions`` is the sum of a state's probabilities and ``states[k].effective_sessions``
    the Kish size ``(sum p)^2 / sum p^2``, which is never smaller. ``states[k].shrinkage`` is the
    weight on ``pooled``, the regime-free calibration of the same ``n_sessions``.
    ``label_drift`` is the largest distance between an earlier model's state and the serving state
    it is matched to, relative to that serving state's distance from its nearest neighbour.
    """

    parameters: RegimeParameters
    states: tuple[MarketCalibration, ...]
    pooled: MarketCalibration
    expected_sessions: FloatArray
    n_sessions: int
    serving_model_key: str
    trained_through: datetime
    model_keys: tuple[str, ...]
    remapped_model_keys: tuple[str, ...]
    label_drift: float


class RegimeReader(Protocol):
    """The Stage 3 reads calibration needs; ``RegimeRepository`` implements it."""

    def read_point_in_time(self, family: ModelFamily, as_of: datetime) -> Sequence[Row]: ...

    def family_models(self, family: ModelFamily) -> Sequence[StoredRegimeModel]: ...


def _match_labels(
    model: StoredRegimeModel, serving: StoredRegimeModel
) -> tuple[list[int], float] | None:
    """The serving state of each state of ``model`` and the relative drift, or None when the state
    counts differ."""

    alignment = align_states(
        model.model,
        model.standardization_mean,
        model.standardization_std,
        serving.model,
        serving.standardization_mean,
        serving.standardization_std,
    )
    if alignment.state_count_changed:
        return None
    mapping = [target for _, target in alignment.mapping]
    unit = np.tile(serving.standardization_std, 2)
    own = np.hstack(
        emission_moments(model.model, model.standardization_mean, model.standardization_std)
    )
    reference = np.hstack(
        emission_moments(serving.model, serving.standardization_mean, serving.standardization_std)
    )
    drift = 0.0
    for state, target in enumerate(mapping):
        others = np.delete(reference, target, axis=0)
        if len(others) == 0:
            continue
        moved = float(np.linalg.norm((own[state] - reference[target]) / unit))
        separation = float(np.linalg.norm((others - reference[target]) / unit, axis=1).min())
        drift = max(drift, moved / separation if separation > 0 else float("inf"))
    return mapping, drift


def estimate_regime_parameters(
    panel: ReturnPanel,
    probability_rows: Sequence[Row],
    models: Sequence[StoredRegimeModel],
    *,
    drift: DriftPolicy = "zero",
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS,
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT,
) -> RegimeCalibration | RegimeUnavailable:
    """Per-state moments weighted by filtered probabilities, or an explicit reason why not.

    ``probability_rows`` come from ``RegimeRepository.read_point_in_time``. The panel sessions from
    the first available probability onward are used; the history must be gapless and reach the
    panel's last session, otherwise it is ``stale``. The serving model is the one that produced the
    last session's probabilities. It supplies the transition matrix and the state labels.

    Each earlier model in the window is matched to the serving model by ``align_states`` and its
    columns are moved to the matched labels. The result is ``inconsistent_labels`` when the state
    count differs or a state lies further than ``max_label_drift`` times the serving states'
    separation from its match: a quarterly refit can keep its label order and still change what
    "calm" means. ``min_state_sessions`` applies to the summed probability of each state, which
    also bounds its Kish effective size from below.

    Missing or unusable history is returned; malformed input raises.
    """

    if not np.isfinite(min_state_sessions) or min_state_sessions < 2:
        raise ValueError("min_state_sessions must be finite and at least 2")
    if not max_label_drift > 0:
        raise ValueError("max_label_drift must be positive")
    first, last = panel.sessions[0], panel.sessions[-1]
    by_session: dict[datetime, dict[int, float]] = {}
    source: dict[datetime, str] = {}
    trained: dict[datetime, datetime] = {}
    for row in probability_rows:
        stamp = row["bar_end_at"]
        if stamp > panel.as_of or stamp < first:
            continue
        if row["trained_through"] >= stamp:
            raise ValueError("regime probabilities must come from models trained before the bar")
        states = by_session.setdefault(stamp, {})
        if row["state"] in states or source.setdefault(stamp, row["model_key"]) != row["model_key"]:
            raise ValueError(f"conflicting regime probabilities at {stamp.isoformat()}")
        states[row["state"]] = float(row["probability"])
        trained[stamp] = row["trained_through"]
    if not by_session:
        return RegimeUnavailable("no_history", "no point-in-time regime probabilities in window")
    covered = sorted(by_session)

    def unavailable(reason: UnavailableReason, detail: str) -> RegimeUnavailable:
        return RegimeUnavailable(reason, detail, covered[-1], trained[covered[-1]])

    if covered[-1] < last:
        return unavailable(
            "stale",
            f"latest regime probability is {covered[-1].isoformat()}, "
            f"latest return is {last.isoformat()}",
        )
    offset = len(panel.sessions) - len(covered)
    if offset < 0 or tuple(covered) != panel.sessions[offset:]:
        raise ValueError("regime sessions have a gap or disagree with the return sessions")

    by_key = {model.model_key: model for model in models}
    keys = tuple(dict.fromkeys(source[stamp] for stamp in covered))
    missing = [key for key in keys if key not in by_key]
    if missing:
        raise ValueError(f"regime models are not in the family: {missing}")
    serving = by_key[keys[-1]]
    n_states = serving.model.n_states
    mappings: dict[str, list[int]] = {}
    remapped: list[str] = []
    label_drift = 0.0
    for key in keys:
        model = by_key[key]
        match = _match_labels(model, serving)
        if match is None:
            return unavailable(
                "inconsistent_labels",
                f"model {key} has {model.model.n_states} states, "
                f"serving model {serving.model_key} has {n_states}",
            )
        mapping, model_drift = match
        if model_drift > max_label_drift:
            return unavailable(
                "inconsistent_labels",
                f"states of model {key} trained through {model.trained_through.isoformat()} "
                f"drifted {model_drift:.3g} separations from the serving model",
            )
        if mapping != list(range(n_states)):
            remapped.append(key)
        mappings[key] = mapping
        label_drift = max(label_drift, model_drift)

    probabilities = np.zeros((len(covered), n_states), dtype=np.float64)
    for position, stamp in enumerate(covered):
        states = by_session[stamp]
        if set(states) != set(range(n_states)):
            raise ValueError(f"incomplete regime probabilities at {stamp.isoformat()}")
        for state, probability in states.items():
            probabilities[position, mappings[source[stamp]][state]] = probability
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(np.abs(probabilities.sum(axis=1) - 1.0) > _SUM_TOLERANCE)
    ):
        raise ValueError("regime probabilities must be nonnegative and sum to one")
    expected = probabilities.sum(axis=0)
    if float(expected.min()) < min_state_sessions:
        thin = int(np.argmin(expected))
        return unavailable(
            "thin_state",
            f"state {thin} has {expected[thin]:.1f} expected sessions, "
            f"needs {min_state_sessions:g}",
        )

    values = panel.values[offset:]
    pooled = _market(panel.instrument_ids, values, drift)
    calibrated = tuple(
        _state(values, probabilities[:, state], pooled, drift) for state in range(n_states)
    )
    return RegimeCalibration(
        parameters=RegimeParameters(
            initial=probabilities[-1].copy(),
            transition=serving.model.transmat,
            regimes=tuple(item.parameters for item in calibrated),
        ),
        states=calibrated,
        pooled=pooled,
        expected_sessions=expected,
        n_sessions=len(covered),
        serving_model_key=serving.model_key,
        trained_through=serving.trained_through,
        model_keys=keys,
        remapped_model_keys=tuple(remapped),
        label_drift=label_drift,
    )


def _state(
    values: FloatArray, probability: FloatArray, pooled: MarketCalibration, drift: DriftPolicy
) -> MarketCalibration:
    weights = probability / probability.sum()
    mean, centered, sample = _weighted_moments(values, weights)
    target = pooled.parameters.covariance
    # Pooled volatilities put every asset on one scale without distorting state differences.
    scale = np.sqrt(np.diag(target))
    shrinkage = _intensity(
        _entry_variance(centered / scale, weights), (sample - target) / np.outer(scale, scale)
    )
    covariance = (1.0 - shrinkage) * sample + shrinkage * target
    squared = float(weights @ weights)
    return MarketCalibration(
        parameters=MarketParameters(
            pooled.parameters.instrument_ids, _log_mean(drift, mean, covariance), covariance
        ),
        drift=drift,
        shrinkage=shrinkage,
        effective_sessions=1.0 / squared,
        sample_log_mean=mean,
        mean_standard_error=np.sqrt(np.diag(sample) * squared),
        sample_condition_number=_condition_number(sample),
    )


def calibrate_regimes(
    repository: RegimeReader,
    family: ModelFamily,
    panel: ReturnPanel,
    *,
    drift: DriftPolicy = "zero",
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS,
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT,
) -> RegimeCalibration | RegimeUnavailable:
    """``estimate_regime_parameters`` on the history stored for ``family`` at ``panel.as_of``."""

    return estimate_regime_parameters(
        panel,
        repository.read_point_in_time(family, panel.as_of),
        repository.family_models(family),
        drift=drift,
        min_state_sessions=min_state_sessions,
        max_label_drift=max_label_drift,
    )


@dataclass(frozen=True)
class RegimeSource:
    """A stored Stage 3 history and the limits within which it may be used."""

    reader: RegimeReader
    family: ModelFamily
    symbol: str
    min_state_sessions: float = DEFAULT_MIN_STATE_SESSIONS
    max_label_drift: float = DEFAULT_MAX_LABEL_DRIFT


@dataclass(frozen=True)
class CalibratedMarket:
    """The risk estimate at ``panel.as_of``. Scenarios and portfolios share it, so that they cannot
    disagree about risk.

    ``market`` is regime-free. ``regimes`` is None when regimes were not requested. ``config`` holds
    the calibration settings as they are stored with a run.
    """

    panel: ReturnPanel
    market: MarketCalibration
    regimes: RegimeCalibration | RegimeUnavailable | None
    config: Mapping[str, ConfigValue]

    @property
    def parameters(self) -> MarketParameters | RegimeParameters:
        """Regime parameters if they are usable, otherwise the regime-free ones."""

        if isinstance(self.regimes, RegimeCalibration):
            return self.regimes.parameters
        return self.market.parameters

    @property
    def fallback_reason(self) -> str | None:
        """Why requested regimes were not used, or None."""

        if isinstance(self.regimes, RegimeUnavailable):
            return f"{self.regimes.reason}: {self.regimes.detail}"
        return None

    @property
    def input_hash(self) -> str:
        """Hash of the returns and of the regime model, or of the reason why none was used.

        Including the reason makes a run repeated once regimes exist a new run instead of a conflict
        with the stored one.
        """

        source = self.fallback_reason or "regime-free"
        if isinstance(self.regimes, RegimeCalibration):
            source = self.regimes.serving_model_key
        return hash_inputs(self.panel.data_hash, source)


def hash_inputs(data_hash: str, source: str) -> str:
    """The ``input_hash`` of returns with ``data_hash``; that property explains ``source``."""

    return sha256_bytes(f"{data_hash}\n{source}".encode())


def calibrate_market(
    features: FeatureReader,
    instrument_ids: Sequence[int],
    *,
    as_of: datetime,
    lookback_sessions: int,
    drift: DriftPolicy,
    calendar: SessionCalendar | None,
    regimes: RegimeSource | None,
) -> CalibratedMarket:
    """Estimate risk from what was knowable at ``as_of``, with regimes if ``regimes`` is given."""

    panel = read_return_panel(
        features,
        instrument_ids,
        as_of=as_of,
        lookback_sessions=lookback_sessions,
        calendar=calendar,
    )
    return calibrate_panel(panel, drift=drift, regimes=regimes)


def calibrate_panel(
    panel: ReturnPanel, *, drift: DriftPolicy, regimes: RegimeSource | None
) -> CalibratedMarket:
    """``calibrate_market`` on returns that were already read."""

    config: dict[str, ConfigValue] = {
        "lookback_sessions": len(panel.sessions),
        "drift_policy": drift,
        "regime_conditioning": regimes is not None,
    }
    estimate: RegimeCalibration | RegimeUnavailable | None = None
    if regimes is not None:
        config |= {
            "regime_instrument": regimes.symbol,
            "regime_config_hash": regimes.family.config_hash,
            "min_state_sessions": regimes.min_state_sessions,
            "max_label_drift": regimes.max_label_drift,
        }
        estimate = calibrate_regimes(
            regimes.reader,
            regimes.family,
            panel,
            drift=drift,
            min_state_sessions=regimes.min_state_sessions,
            max_label_drift=regimes.max_label_drift,
        )
    return CalibratedMarket(panel, estimate_market_parameters(panel, drift=drift), estimate, config)


def horizon_covariance(parameters: MarketParameters | RegimeParameters, n_steps: int) -> FloatArray:
    """Exact covariance of the summed log returns over the next ``n_steps`` sessions.

    With regimes this is the expected within-state covariance along the state distribution
    ``initial @ transition^t`` plus the covariance caused by switching between state means.
    """

    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if isinstance(parameters, MarketParameters):
        return n_steps * parameters.covariance
    means = np.stack([item.log_mean for item in parameters.regimes])
    covariances = np.stack([item.covariance for item in parameters.regimes])
    transition = parameters.transition
    state = parameters.initial
    # partial[k] = E[sum of earlier state means; current state is k]
    partial = np.zeros_like(means)
    total_mean = np.zeros(means.shape[1])
    second = np.zeros((means.shape[1], means.shape[1]))
    for _ in range(n_steps):
        partial = transition.T @ partial
        state = state @ transition
        weighted = state[:, None] * means
        cross = partial.T @ means
        second += np.tensordot(state, covariances, axes=1) + weighted.T @ means + cross + cross.T
        total_mean += weighted.sum(axis=0)
        partial = partial + weighted
    result = second - np.outer(total_mean, total_mean)
    return np.asarray((result + result.T) / 2.0, dtype=np.float64)
