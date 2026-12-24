"""Stage 3 regime evaluation report: BIC sweep, held-out likelihood, stability and stress checks.

``build_report`` is pure: an emission matrix goes in, structured results come out.
``load_emissions`` is the only database read. It goes through ``FeatureRepository.read_as_of``, so
the report sees only feature values knowable at ``as_of``. Nothing is written to the database.

Layout of one report, with ``initial_train`` rows as the training window:

- BIC sweep and restart stability on the standardized training window (in-sample).
- Expanding-window folds after it. Each fold standardizes and fits on earlier rows only and scores
  its test block; the per-fold models also supply BIC selection per fold, test-block occupancy and
  the walk-forward filtered probabilities used by the stress-window diagnostics.

Stress windows are qualitative diagnostics, never labelled ground truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from sqlalchemy import Engine, create_engine

from config import load_settings
from data_pipeline.ingestion.repository import MarketDataRepository
from feature_engineering.persistence import FeatureRepository
from feature_engineering.registry import DEFAULT_FEATURES, FeatureRegistry
from regime_detection.artifacts import (
    ConfigValue,
    FeatureIdentity,
    config_hash,
    emission_data_hash,
    feature_identities_from_registry,
)
from regime_detection.evaluation.stability import (
    DEFAULT_LL_TOLERANCE_PER_OBS,
    DEFAULT_ORDERING_GAP,
    DEFAULT_STABILITY_SEEDS,
    FoldFit,
    RestartStability,
    StateCountAgreement,
    bic_agreement_across_seeds,
    fit_fold_models,
    fit_seed_grid,
    fold_schedule,
    fold_state_count_agreement,
    select_by_bic,
    standardize_train,
    summarize_restarts,
)
from regime_detection.features import (
    DEFAULT_EMISSION_FEATURES,
    EmissionMatrix,
    build_emission_matrix,
)
from regime_detection.hmm.gaussian import FloatArray, GaussianHMM, filtered_proba
from regime_detection.tables import MAX_STATES

REPORT_NAME = "stage_3_regime_evaluation"
REPORT_FORMAT = 1
DEFAULT_OUTPUT_DIR = Path("data/reports/stage_3")
DEFAULT_STATE_COUNTS = (1, 2, 3, 4, 5)
QUALITATIVE_NOTE = (
    "Stress windows are qualitative diagnostics, not labelled ground truth. Probabilities are "
    "walk-forward filtered probabilities: each row uses a model fit only on earlier folds and "
    "conditions on past observations only. The reported state is the canonical last state, the "
    "one with the highest feature-0 variance."
)

Scalar = str | int | float | bool | None
Record = dict[str, Scalar]


@dataclass(frozen=True)
class StressWindow:
    """Inclusive date window, matched against the UTC calendar date of each ``bar_end_at``.

    For US-listed daily bars the UTC date of the close equals the New York session date.
    """

    name: str
    start: date
    end: date

    def __post_init__(self) -> None:
        if not self.name or ":" in self.name:
            raise ValueError("stress window name must be nonempty and contain no ':'")
        if self.start > self.end:
            raise ValueError("stress window start must not follow its end")

    def contains(self, day: date) -> bool:
        return self.start <= day <= self.end

    def as_json(self) -> dict[str, str]:
        return {"name": self.name, "start": self.start.isoformat(), "end": self.end.isoformat()}


DEFAULT_STRESS_WINDOWS = (
    StressWindow("covid_crash_2020", date(2020, 2, 19), date(2020, 4, 30)),
    StressWindow("rate_hikes_2022", date(2022, 1, 3), date(2022, 12, 30)),
)


def parse_stress_window(value: str) -> StressWindow:
    """Parse ``NAME:YYYY-MM-DD:YYYY-MM-DD``."""

    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError("stress window must look like NAME:YYYY-MM-DD:YYYY-MM-DD")
    name, start, end = parts
    return StressWindow(name, date.fromisoformat(start), date.fromisoformat(end))


@dataclass(frozen=True)
class ReportConfig:
    """Everything that determines a report besides the data. Defaults are documented choices.

    ``initial_train`` rows (about five trading years by default) form the training window for
    the BIC sweep and the restart-stability tables, and the first fold's training set. Each test
    block is ``test_size`` rows (about one trading year). ``n_restarts`` is used for every fit
    except the single-restart stability comparison.
    """

    feature_names: tuple[str, ...] = DEFAULT_EMISSION_FEATURES
    state_counts: tuple[int, ...] = DEFAULT_STATE_COUNTS
    initial_train: int = 1260
    test_size: int = 252
    step: int | None = None
    n_restarts: int = 5
    seed: int = 0
    stability_seeds: tuple[int, ...] = DEFAULT_STABILITY_SEEDS
    max_iter: int = 100
    tol: float = 1e-4
    ll_tolerance_per_obs: float = DEFAULT_LL_TOLERANCE_PER_OBS
    ordering_gap: float = DEFAULT_ORDERING_GAP
    stress_windows: tuple[StressWindow, ...] = field(default=DEFAULT_STRESS_WINDOWS)

    def __post_init__(self) -> None:
        names = self.feature_names
        if not names or len(set(names)) != len(names):
            raise ValueError("feature_names must be nonempty and unique")
        counts = self.state_counts
        if tuple(sorted(set(counts))) != counts or not counts:
            raise ValueError("state_counts must be strictly increasing")
        if counts[0] != 1 or counts[-1] < 2 or counts[-1] > MAX_STATES:
            raise ValueError(f"state_counts must start at 1 and include a count in 2..{MAX_STATES}")
        if self.initial_train < 2 * counts[-1] or self.test_size < 1:
            raise ValueError("initial_train must cover 2 rows per state; test_size must be >= 1")
        if self.step is not None and self.step < 1:
            raise ValueError("step must be >= 1 when given")
        if self.n_restarts < 1 or self.max_iter < 1 or not self.tol > 0:
            raise ValueError("n_restarts and max_iter must be >= 1 and tol must be positive")
        seeds = self.stability_seeds
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("stability_seeds must be nonempty and unique")
        if self.ll_tolerance_per_obs < 0 or not 0 <= self.ordering_gap < 1:
            raise ValueError("ll_tolerance_per_obs must be >= 0 and ordering_gap within [0, 1)")
        windows = [window.name for window in self.stress_windows]
        if len(set(windows)) != len(windows):
            raise ValueError("stress window names must be unique")

    @property
    def model_state_counts(self) -> tuple[int, ...]:
        """State counts other than the one-state baseline."""

        return tuple(k for k in self.state_counts if k >= 2)

    @property
    def restart_settings(self) -> tuple[int, ...]:
        """Restart counts compared in the stability tables: a single restart and the configured."""

        return tuple(sorted({1, self.n_restarts}))

    def as_json(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "state_counts": list(self.state_counts),
            "initial_train": self.initial_train,
            "test_size": self.test_size,
            "step": self.step or self.test_size,
            "n_restarts": self.n_restarts,
            "seed": self.seed,
            "stability_seeds": list(self.stability_seeds),
            "max_iter": self.max_iter,
            "tol": self.tol,
            "ll_tolerance_per_obs": self.ll_tolerance_per_obs,
            "ordering_gap": self.ordering_gap,
            "stress_windows": [window.as_json() for window in self.stress_windows],
        }

    @property
    def config_hash(self) -> str:
        flat: dict[str, ConfigValue] = {}
        for key, value in self.as_json().items():
            flat[key] = value if isinstance(value, str | int | float) else json.dumps(value)
        return config_hash(flat)


@dataclass(frozen=True)
class StressDiagnostic:
    """Mean probability of one state inside versus outside a window (qualitative only)."""

    window: StressWindow
    n_states: int
    state: int
    rows_inside: int
    rows_outside: int
    mean_inside: float | None
    mean_outside: float | None

    @property
    def difference(self) -> float | None:
        if self.mean_inside is None or self.mean_outside is None:
            return None
        return self.mean_inside - self.mean_outside


def _utc_dates(timestamps: Sequence[pd.Timestamp]) -> list[date]:
    if any(stamp.tzinfo is None for stamp in timestamps):
        raise ValueError("timestamps must be timezone-aware")
    return [stamp.tz_convert("UTC").date() for stamp in timestamps]


def stress_window_diagnostics(
    timestamps: Sequence[pd.Timestamp],
    probabilities: FloatArray,
    windows: Sequence[StressWindow],
) -> tuple[StressDiagnostic, ...]:
    """Mean probability of the highest feature-0-variance state inside versus outside windows.

    States are canonically ordered by ascending feature-0 variance, so that state is the last
    column. "Outside" is every other row supplied, including rows of other windows. A window with
    no rows, or with no rows outside it, reports ``None`` for the missing mean.
    """

    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != len(timestamps) or values.shape[1] < 1:
        raise ValueError("probabilities must have one row per timestamp")
    days = _utc_dates(timestamps)
    state = values.shape[1] - 1
    column = values[:, state]
    diagnostics: list[StressDiagnostic] = []
    for window in windows:
        inside = np.array([window.contains(day) for day in days], dtype=bool)
        n_inside = int(inside.sum())
        n_outside = len(days) - n_inside
        diagnostics.append(
            StressDiagnostic(
                window=window,
                n_states=values.shape[1],
                state=state,
                rows_inside=n_inside,
                rows_outside=n_outside,
                mean_inside=float(column[inside].mean()) if n_inside else None,
                mean_outside=float(column[~inside].mean()) if n_outside else None,
            )
        )
    return tuple(diagnostics)


@dataclass(frozen=True)
class WalkForwardProbabilities:
    """Filtered probabilities stitched from fold test blocks; parameters are out-of-sample.

    When folds overlap (``step < test_size``) each row comes from the latest fold whose training
    ended before it, the same rule ``RegimeRepository.read_point_in_time`` applies.
    """

    row_indices: tuple[int, ...]
    timestamps: tuple[pd.Timestamp, ...]
    probabilities: dict[int, FloatArray]


def stitch_walk_forward(
    fits: Sequence[FoldFit], timestamps: Sequence[pd.Timestamp]
) -> WalkForwardProbabilities:
    """Concatenate each fold's test-block filtered probabilities in time order."""

    if not fits:
        raise ValueError("at least one fold fit is required")
    counts = tuple(fits[0].test_filtered)
    rows: list[int] = []
    pieces: dict[int, list[FloatArray]] = {k: [] for k in counts}
    for index, fit in enumerate(fits):
        later = fits[index + 1].train_end if index + 1 < len(fits) else fit.test_end
        stop = min(fit.test_end, later)
        rows.extend(range(fit.train_end, stop))
        for k in counts:
            pieces[k].append(fit.test_filtered[k][: stop - fit.train_end])
    return WalkForwardProbabilities(
        row_indices=tuple(rows),
        timestamps=tuple(timestamps[row] for row in rows),
        probabilities={k: np.concatenate(pieces[k]) for k in counts},
    )


@dataclass(frozen=True)
class EvaluationReport:
    """Structured results of one report; see ``report_tables`` for the flattened view."""

    instrument_id: int
    symbol: str | None
    as_of: datetime
    config: ReportConfig
    feature_identities: tuple[FeatureIdentity, ...]
    data_hash: str
    timestamps: tuple[pd.Timestamp, ...]
    warmup_rows_dropped: int
    training_mean: FloatArray
    training_std: FloatArray
    training_models: dict[int, GaussianHMM]
    training_occupancy: dict[int, FloatArray]
    seed_bic: dict[int, dict[int, float]]
    seed_agreement: StateCountAgreement
    stability: tuple[RestartStability, ...]
    folds: tuple[FoldFit, ...]
    fold_bic_agreement: StateCountAgreement
    fold_heldout_agreement: StateCountAgreement
    walk_forward: WalkForwardProbabilities
    stress: tuple[StressDiagnostic, ...]

    @property
    def n_observations(self) -> int:
        return len(self.timestamps)

    @property
    def training_bic(self) -> dict[int, float]:
        return {k: model.bic for k, model in self.training_models.items()}

    @property
    def bic_selected(self) -> int:
        return select_by_bic(self.training_bic)

    def mean_gain(self, n_states: int) -> float:
        """Mean over folds of held-out log-likelihood per observation minus the one-state value."""

        return float(np.mean([fold.gain_over_baseline(n_states) for fold in self.folds]))

    def improved_fraction(self, n_states: int) -> float:
        return float(np.mean([fold.gain_over_baseline(n_states) > 0 for fold in self.folds]))


def build_report(
    matrix: EmissionMatrix,
    *,
    as_of: datetime,
    feature_identities: Sequence[FeatureIdentity],
    config: ReportConfig | None = None,
    symbol: str | None = None,
    workers: int = 1,
) -> EvaluationReport:
    """Run every Stage 3 evaluation on one instrument's emissions. Deterministic for its inputs.

    Implements the blueprint Stage 3 validation: BIC state-count selection, held-out
    rolling-origin log-likelihood against a one-state baseline, stability across documented
    initializations, occupancy, and qualitative stress-window diagnostics.
    """

    settings = config or ReportConfig()
    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    if matrix.feature_names != settings.feature_names:
        raise ValueError("emission features do not match the report configuration")
    identities = tuple(feature_identities)
    if tuple(identity.name for identity in identities) != matrix.feature_names:
        raise ValueError("feature identities must follow the emission column order")
    if not matrix.timestamps or matrix.timestamps[-1] > pd.Timestamp(as_of):
        raise ValueError("emissions must be nonempty and end at or before as_of")
    data = np.asarray(matrix.values, dtype=np.float64)
    schedule = fold_schedule(
        data.shape[0],
        initial_train=settings.initial_train,
        test_size=settings.test_size,
        step=settings.step,
    )

    train = data[: settings.initial_train]
    mean, std = standardize_train(train)
    scaled_train = (train - mean) / std
    grid_seeds = tuple(dict.fromkeys((settings.seed, *settings.stability_seeds)))
    fit_options: dict[str, Any] = {"max_iter": settings.max_iter, "tol": settings.tol}
    grids = {
        settings.n_restarts: fit_seed_grid(
            scaled_train,
            settings.state_counts,
            grid_seeds,
            n_restarts=settings.n_restarts,
            workers=workers,
            **fit_options,
        )
    }
    if settings.n_restarts != 1:
        grids[1] = fit_seed_grid(
            scaled_train,
            settings.model_state_counts,
            settings.stability_seeds,
            n_restarts=1,
            workers=workers,
            **fit_options,
        )
    main_grid = grids[settings.n_restarts]
    training_models = {k: main_grid[(settings.seed, k)] for k in settings.state_counts}
    seed_bic, seed_agreement = bic_agreement_across_seeds(
        main_grid, settings.stability_seeds, settings.state_counts
    )
    stability = tuple(
        summarize_restarts(
            scaled_train,
            [grids[restarts][(seed, k)] for seed in settings.stability_seeds],
            settings.stability_seeds,
            n_restarts=restarts,
            ll_tolerance_per_obs=settings.ll_tolerance_per_obs,
            ordering_gap=settings.ordering_gap,
        )
        for k in settings.model_state_counts
        for restarts in settings.restart_settings
    )

    folds = fit_fold_models(
        data,
        schedule,
        settings.state_counts,
        n_restarts=settings.n_restarts,
        seed=settings.seed,
        workers=workers,
        **fit_options,
    )
    walk_forward = stitch_walk_forward(folds, matrix.timestamps)
    stress = tuple(
        diagnostic
        for k in settings.model_state_counts
        for diagnostic in stress_window_diagnostics(
            walk_forward.timestamps, walk_forward.probabilities[k], settings.stress_windows
        )
    )
    return EvaluationReport(
        instrument_id=matrix.instrument_id,
        symbol=symbol,
        as_of=as_of,
        config=settings,
        feature_identities=identities,
        data_hash=emission_data_hash(matrix),
        timestamps=matrix.timestamps,
        warmup_rows_dropped=matrix.warmup_rows_dropped,
        training_mean=mean,
        training_std=std,
        training_models=training_models,
        training_occupancy={
            k: filtered_proba(model, scaled_train).mean(axis=0)
            for k, model in training_models.items()
        },
        seed_bic=seed_bic,
        seed_agreement=seed_agreement,
        stability=stability,
        folds=folds,
        fold_bic_agreement=fold_state_count_agreement(folds, "bic"),
        fold_heldout_agreement=fold_state_count_agreement(folds, "heldout"),
        walk_forward=walk_forward,
        stress=stress,
    )


def emission_registry(feature_names: Sequence[str]) -> FeatureRegistry:
    """Registry restricted to the emission features and their dependencies.

    Reading only these identities keeps the point-in-time read small. Identities are checked
    against the full default registry so a subset can never resolve to different hashes.
    """

    full = FeatureRegistry()
    needed: set[str] = set()
    pending = list(feature_names)
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(full.get(name).dependencies)
    subset = FeatureRegistry(tuple(item for item in DEFAULT_FEATURES if item.name in needed))
    for name in needed:
        if subset.get(name).definition_hash != full.get(name).definition_hash:
            raise RuntimeError(f"feature subset changed the identity of {name}")
    return subset


def load_emissions(
    engine: Engine, symbol: str, as_of: datetime, feature_names: Sequence[str]
) -> tuple[EmissionMatrix, tuple[FeatureIdentity, ...]]:
    """Read one instrument's emissions as knowable at ``as_of`` (read-only)."""

    if as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    instrument = MarketDataRepository(engine).get_instrument(symbol)
    registry = emission_registry(feature_names)
    rows = FeatureRepository(engine).read_as_of(as_of, registry=registry)
    matrix = build_emission_matrix(
        cast(Sequence[Mapping[str, Any]], rows), instrument.instrument_id, feature_names
    )
    return matrix, feature_identities_from_registry(feature_names, registry)


def run_report(
    engine: Engine,
    symbol: str,
    as_of: datetime,
    *,
    config: ReportConfig | None = None,
    workers: int = 1,
) -> EvaluationReport:
    """Load point-in-time emissions for ``symbol`` and build its report."""

    settings = config or ReportConfig()
    matrix, identities = load_emissions(engine, symbol, as_of, settings.feature_names)
    return build_report(
        matrix,
        as_of=as_of,
        feature_identities=identities,
        config=settings,
        symbol=symbol,
        workers=workers,
    )


def _day(stamp: pd.Timestamp) -> str:
    return str(stamp.tz_convert("UTC").date().isoformat())


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _counts_text(agreement: StateCountAgreement) -> str:
    return ", ".join(f"{k}: {count}" for k, count in agreement.counts.items())


def report_tables(report: EvaluationReport) -> dict[str, list[Record]]:
    """Flatten a report into named tables of JSON-safe records (also used by the notebook)."""

    config = report.config
    names = config.feature_names
    selected = report.bic_selected
    bic = report.training_bic
    best_bic = min(bic.values())
    bic_sweep: list[Record] = [
        {
            "n_states": k,
            "log_likelihood": model.log_likelihood,
            "n_parameters": model.n_parameters,
            "bic": model.bic,
            "delta_bic": model.bic - best_bic,
            "converged": model.converged,
            "n_iter": model.n_iter,
            # A near-zero value exposes a degenerate state that absorbed a handful of rows.
            "min_state_occupancy": float(report.training_occupancy[k].min()),
            "selected": k == selected,
        }
        for k, model in report.training_models.items()
    ]
    seed_selection: list[Record] = []
    agreement_pairs = zip(report.seed_agreement.labels, report.seed_agreement.selected, strict=True)
    for seed, choice in agreement_pairs:
        row: Record = {"seed": seed, "selected_n_states": choice}
        row.update({f"bic_{k}": value for k, value in report.seed_bic[seed].items()})
        seed_selection.append(row)
    agreements: list[Record] = [
        {
            "criterion": criterion,
            "labels": len(agreement.labels),
            "modal_n_states": agreement.modal,
            "agreement": agreement.agreement,
            "counts": _counts_text(agreement),
        }
        for criterion, agreement in (
            ("training-window BIC across seeds", report.seed_agreement),
            ("fold training BIC across folds", report.fold_bic_agreement),
            ("held-out log-likelihood across folds", report.fold_heldout_agreement),
        )
    ]
    heldout_summary: list[Record] = []
    for k in config.model_state_counts:
        gains = np.array([fold.gain_over_baseline(k) for fold in report.folds])
        heldout_summary.append(
            {
                "n_states": k,
                "folds": int(gains.size),
                "mean_gain_per_obs": report.mean_gain(k),
                "median_gain_per_obs": float(np.median(gains)),
                "min_gain_per_obs": float(gains.min()),
                "max_gain_per_obs": float(gains.max()),
                "improved_folds": int((gains > 0).sum()),
                "improved_fraction": report.improved_fraction(k),
            }
        )
    heldout_folds: list[Record] = []
    for number, fold in enumerate(report.folds, start=1):
        fold_row: Record = {
            "fold": number,
            "train_rows": fold.train_end,
            "train_through": _day(report.timestamps[fold.train_end - 1]),
            "test_from": _day(report.timestamps[fold.train_end]),
            "test_to": _day(report.timestamps[fold.test_end - 1]),
            "ll_per_obs_1": fold.predictive_ll_per_obs[1],
        }
        for k in config.model_state_counts:
            fold_row[f"gain_{k}"] = fold.gain_over_baseline(k)
        fold_row["bic_selected"] = fold.selected_n_states
        fold_row["heldout_best"] = fold.best_heldout_n_states
        heldout_folds.append(fold_row)
    occupancy: list[Record] = []
    fold_occupancy: list[Record] = []
    for k in config.model_state_counts:
        per_fold = np.stack([fold.test_occupancy[k] for fold in report.folds])
        for state in range(k):
            occupancy.append(
                {
                    "n_states": k,
                    "state": state,
                    "mean_test_occupancy": float(per_fold[:, state].mean()),
                    "min_fold_occupancy": float(per_fold[:, state].min()),
                    "max_fold_occupancy": float(per_fold[:, state].max()),
                    "training_occupancy": float(report.training_occupancy[k][state]),
                }
            )
        for number, values in enumerate(per_fold, start=1):
            fold_occupancy.append(
                {"n_states": k, "fold": number}
                | {f"state_{state}": float(values[state]) for state in range(k)}
            )
    stability: list[Record] = [
        {
            "n_states": item.n_states,
            "restarts": item.n_restarts,
            "seeds": len(item.seeds),
            "converged": sum(item.converged),
            "best_log_likelihood": item.best_log_likelihood,
            "ll_spread": item.log_likelihood_spread,
            "fraction_at_best": item.fraction_at_best,
            "max_means_dev": item.max_means_deviation,
            "max_variances_dev": item.max_variances_deviation,
            "max_transmat_dev": item.max_transmat_deviation,
            "max_occupancy_std": item.max_occupancy_std,
            "min_viterbi_agreement": item.min_viterbi_agreement,
            "mean_viterbi_agreement": item.mean_viterbi_agreement,
            "min_variance_gap": item.min_variance_gap,
            "ordering_ambiguous": item.ordering_ambiguous,
        }
        for item in report.stability
    ]
    seed_lls: list[Record] = [
        {
            "n_states": item.n_states,
            "restarts": item.n_restarts,
            "seed": seed,
            "log_likelihood": ll,
            "gap_to_best": item.best_log_likelihood - ll,
            "at_best": item.best_log_likelihood - ll <= item.ll_tolerance,
            "converged": converged,
        }
        for item in report.stability
        for seed, ll, converged in zip(
            item.seeds, item.log_likelihoods, item.converged, strict=True
        )
    ]
    parameters: list[Record] = []
    for k in config.model_state_counts:
        model = report.training_models[k]
        for state in range(k):
            stay = float(model.transmat[state, state])
            param_row: Record = {
                "n_states": k,
                "state": state,
                "start_prob": float(model.startprob[state]),
                "self_transition": stay,
                "expected_duration": 1.0 / (1.0 - stay) if stay < 1.0 else None,
                "training_occupancy": float(report.training_occupancy[k][state]),
            }
            for column, name in enumerate(names):
                scale = float(report.training_std[column])
                param_row[f"mean_{name}"] = float(
                    model.means[state, column] * scale + report.training_mean[column]
                )
                param_row[f"sd_{name}"] = float(np.sqrt(model.variances[state, column]) * scale)
            parameters.append(param_row)
    stress: list[Record] = [
        {
            "window": item.window.name,
            "start": item.window.start.isoformat(),
            "end": item.window.end.isoformat(),
            "n_states": item.n_states,
            "state": item.state,
            "rows_inside": item.rows_inside,
            "rows_outside": item.rows_outside,
            "mean_prob_inside": item.mean_inside,
            "mean_prob_outside": item.mean_outside,
            "difference": item.difference,
        }
        for item in report.stress
    ]
    return {
        "bic_sweep": bic_sweep,
        "seed_bic_selection": seed_selection,
        "state_count_stability": agreements,
        "heldout_summary": heldout_summary,
        "heldout_folds": heldout_folds,
        "occupancy": occupancy,
        "fold_occupancy": fold_occupancy,
        "restart_stability": stability,
        "restart_log_likelihoods": seed_lls,
        "state_parameters": parameters,
        "stress_windows": stress,
    }


def report_summary(report: EvaluationReport) -> dict[str, Any]:
    """Headline facts, measured only; interpretation is left to the reader."""

    config = report.config
    training_end = config.initial_train
    return {
        "training_window": {
            "rows": training_end,
            "from": _day(report.timestamps[0]),
            "through": _day(report.timestamps[training_end - 1]),
        },
        "evaluation_window": {
            "folds": len(report.folds),
            "test_rows_per_fold": config.test_size,
            "from": _day(report.timestamps[report.folds[0].train_end]),
            "through": _day(report.timestamps[report.folds[-1].test_end - 1]),
        },
        "bic_selected_n_states": report.bic_selected,
        "heldout_mean_gain_per_obs": {
            str(k): report.mean_gain(k) for k in config.model_state_counts
        },
        "heldout_improved_fraction": {
            str(k): report.improved_fraction(k) for k in config.model_state_counts
        },
        "state_counts_beating_baseline_on_mean": [
            k for k in config.model_state_counts if report.mean_gain(k) > 0
        ],
        "fraction_at_best": {
            f"{item.n_states}@{item.n_restarts}": item.fraction_at_best for item in report.stability
        },
        "ordering_ambiguous_state_counts": sorted(
            {item.n_states for item in report.stability if item.ordering_ambiguous}
        ),
    }


def report_to_json(report: EvaluationReport) -> dict[str, Any]:
    """Self-describing JSON payload: provenance, configuration, summary and every table."""

    return {
        "report": REPORT_NAME,
        "format": REPORT_FORMAT,
        "instrument": {"instrument_id": report.instrument_id, "symbol": report.symbol},
        "as_of": _iso(report.as_of),
        "data": {
            "data_hash": report.data_hash,
            "n_observations": report.n_observations,
            "first_bar_end_at": report.timestamps[0].tz_convert("UTC").isoformat(),
            "last_bar_end_at": report.timestamps[-1].tz_convert("UTC").isoformat(),
            "warmup_rows_dropped": report.warmup_rows_dropped,
            "feature_identities": [identity.as_json() for identity in report.feature_identities],
        },
        "config": report.config.as_json(),
        "config_hash": report.config.config_hash,
        "summary": report_summary(report),
        "qualitative_note": QUALITATIVE_NOTE,
        "tables": report_tables(report),
    }


def _cell(value: Scalar) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value == 0 or 1e-3 <= abs(value) < 1e4:
            return f"{value:.4f}"
        return f"{value:.1f}" if abs(value) >= 1e4 else f"{value:.2e}"
    return str(value)


def markdown_table(records: Sequence[Mapping[str, Scalar]]) -> str:
    """GitHub-flavoured markdown table; columns follow the first record's keys."""

    if not records:
        return "_No rows._\n"
    columns = list(records[0])
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines.extend("| " + " | ".join(_cell(row.get(c)) for c in columns) + " |" for row in records)
    return "\n".join(lines) + "\n"


_MARKDOWN_SECTIONS = (
    (
        "bic_sweep",
        "BIC sweep (training window)",
        "In-sample fits on the standardized training window with the configured restarts and "
        "primary seed. Lower BIC is preferred.",
    ),
    (
        "heldout_summary",
        "Held-out log-likelihood gain over one state",
        "Gain is held-out log-likelihood per observation minus the one-state value on the same "
        "fold; positive means the state count predicted the test block better.",
    ),
    ("heldout_folds", "Held-out results per fold", "Gains are per test observation."),
    (
        "state_count_stability",
        "Selected-state-count stability",
        "Fraction of seeds or folds that chose the most common state count.",
    ),
    ("seed_bic_selection", "BIC selection per seed (training window)", ""),
    (
        "occupancy",
        "Filtered state occupancy",
        "Mean filtered (past-only) probability per state over each fold's test block, and "
        "in-sample over the training window.",
    ),
    (
        "restart_stability",
        "Restart stability (training window)",
        "Each seed is one fit with the stated number of restarts. Deviations are maximum absolute "
        "differences from the best-likelihood seed in standardized units; occupancy and Viterbi "
        "agreement are in-sample. `ordering_ambiguous` means some fit had feature-0 variances "
        "closer than the configured relative gap, so canonical state order may not be comparable.",
    ),
    (
        "state_parameters",
        "State parameters (training window, primary seed)",
        "Means and standard deviations are in original feature units.",
    ),
    ("stress_windows", "Stress-window diagnostics (qualitative only)", QUALITATIVE_NOTE),
)


def render_markdown(report: EvaluationReport) -> str:
    """Human-readable report with provenance, a factual summary and the main tables."""

    payload = report_to_json(report)
    tables = payload["tables"]
    summary = payload["summary"]
    config = report.config
    label = report.symbol or f"instrument {report.instrument_id}"
    lines = [
        f"# Stage 3 regime evaluation: {label}",
        "",
        f"- As-of: `{payload['as_of']}`",
        f"- Instrument id: `{report.instrument_id}`",
        f"- Emission rows: {report.n_observations} "
        f"(`{payload['data']['first_bar_end_at']}` to `{payload['data']['last_bar_end_at']}`; "
        f"{report.warmup_rows_dropped} warmup rows dropped)",
        f"- Data hash: `{report.data_hash}`",
        f"- Config hash: `{payload['config_hash']}`",
        "- Features (column order): "
        + ", ".join(
            f"`{item.name}` v{item.version} `{item.definition_hash[:12]}`"
            for item in report.feature_identities
        ),
        "",
        "## Summary (measured)",
        "",
        f"- Training window: {summary['training_window']['rows']} rows, "
        f"{summary['training_window']['from']} to {summary['training_window']['through']}. "
        f"BIC selects **{report.bic_selected}** states.",
        f"- Held-out: {len(report.folds)} folds of {config.test_size} rows, "
        f"{summary['evaluation_window']['from']} to {summary['evaluation_window']['through']}.",
    ]
    for k in config.model_state_counts:
        improved = sum(fold.gain_over_baseline(k) > 0 for fold in report.folds)
        lines.append(
            f"  - {k} states: mean gain {report.mean_gain(k):+.4f} per observation; "
            f"better than one state in {improved}/{len(report.folds)} folds."
        )
    for item in report.stability:
        lines.append(
            f"- {item.n_states} states, {item.n_restarts} restart(s) per fit: "
            f"{round(item.fraction_at_best * len(item.seeds))}/{len(item.seeds)} seeds within "
            f"{item.ll_tolerance:.3g} of the best log-likelihood; ordering ambiguous: "
            f"{'yes' if item.ordering_ambiguous else 'no'}."
        )
    config_json = json.dumps(payload["config"], indent=2)
    lines.extend(["", "## Configuration", "", "```json", config_json, "```"])
    for key, title, note in _MARKDOWN_SECTIONS:
        lines.extend(["", f"## {title}", ""])
        if note:
            lines.extend([note, ""])
        lines.append(markdown_table(tables[key]).rstrip("\n"))
    return "\n".join(lines) + "\n"


def write_report(report: EvaluationReport, output_dir: Path) -> tuple[Path, Path]:
    """Write ``<symbol>_<as-of>.json`` and ``.md``; returns both paths."""

    label = (report.symbol or f"instrument_{report.instrument_id}").lower()
    stem = f"{label}_{report.as_of.astimezone(UTC):%Y%m%dT%H%M%SZ}"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    text = json.dumps(report_to_json(report), indent=2, allow_nan=False)
    json_path.write_text(text + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def _aware_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO-8601 timestamp") from error
    if parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError("timestamp must include a UTC offset")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _int_list(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error


def _name_list(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(","))
    if not all(names):
        raise argparse.ArgumentTypeError("expected comma-separated feature names")
    return names


def _stress_argument(value: str) -> StressWindow:
    try:
        return parse_stress_window(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    defaults = ReportConfig()
    parser = argparse.ArgumentParser(
        prog="python -m regime_detection.evaluation",
        description="AegisQuant Stage 3 regime evaluation report (reads the database only)",
    )
    parser.add_argument("--symbol", required=True, nargs="+", help="canonical symbol(s), e.g. SPY")
    parser.add_argument(
        "--as-of",
        required=True,
        type=_aware_datetime,
        help="point-in-time cutoff with UTC offset, for example 2026-12-04T21:00:00Z",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--workers", type=_positive_int, default=1, help="worker processes; results are identical"
    )
    parser.add_argument("--features", type=_name_list, default=defaults.feature_names)
    parser.add_argument("--state-counts", type=_int_list, default=defaults.state_counts)
    parser.add_argument("--initial-train", type=_positive_int, default=defaults.initial_train)
    parser.add_argument("--test-size", type=_positive_int, default=defaults.test_size)
    parser.add_argument("--step", type=_positive_int, default=None, help="default: test size")
    parser.add_argument("--n-restarts", type=_positive_int, default=defaults.n_restarts)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--stability-seeds", type=_int_list, default=defaults.stability_seeds)
    parser.add_argument("--max-iter", type=_positive_int, default=defaults.max_iter)
    parser.add_argument("--tol", type=float, default=defaults.tol)
    parser.add_argument(
        "--stress-window",
        type=_stress_argument,
        action="append",
        help="NAME:YYYY-MM-DD:YYYY-MM-DD (inclusive); repeat to replace the default windows",
    )
    return parser


def config_from_arguments(arguments: argparse.Namespace) -> ReportConfig:
    return ReportConfig(
        feature_names=tuple(arguments.features),
        state_counts=tuple(arguments.state_counts),
        initial_train=arguments.initial_train,
        test_size=arguments.test_size,
        step=arguments.step,
        n_restarts=arguments.n_restarts,
        seed=arguments.seed,
        stability_seeds=tuple(arguments.stability_seeds),
        max_iter=arguments.max_iter,
        tol=arguments.tol,
        stress_windows=tuple(arguments.stress_window or DEFAULT_STRESS_WINDOWS),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        config = config_from_arguments(arguments)
    except ValueError as error:
        parser.error(str(error))
    settings = load_settings()
    # The report never writes; make that a property of the session, not just of the code.
    engine = create_engine(
        settings.database.sqlalchemy_url(),
        pool_pre_ping=True,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )
    try:
        for symbol in arguments.symbol:
            report = run_report(
                engine, symbol, arguments.as_of, config=config, workers=arguments.workers
            )
            json_path, markdown_path = write_report(report, arguments.output_dir)
            print(
                json.dumps(
                    {
                        "symbol": symbol,
                        "json": str(json_path),
                        "markdown": str(markdown_path),
                        "bic_selected_n_states": report.bic_selected,
                        "data_hash": report.data_hash,
                    },
                    sort_keys=True,
                )
            )
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    sys.exit(main())
