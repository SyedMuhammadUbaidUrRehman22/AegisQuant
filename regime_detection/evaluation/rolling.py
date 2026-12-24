"""Rolling-origin held-out evaluation of HMM state counts against a one-state baseline.

The emission family is selectable (Gaussian by default; Student-t for the fat-tail comparison of
blueprint pitfall 18). ``compare_emission_families`` scores both families on identical folds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from regime_detection.hmm import student_t
from regime_detection.hmm.gaussian import FloatArray, filtered_proba, fit_gaussian_hmm, score

EmissionFamily = Literal["gaussian", "student_t"]
EMISSION_FAMILIES: tuple[EmissionFamily, ...] = get_args(EmissionFamily)


@dataclass(frozen=True)
class FoldResult:
    train_end: int
    test_end: int
    predictive_ll_per_obs: dict[int, float]
    test_occupancy: dict[int, FloatArray]

    def gain_over_baseline(self, n_states: int) -> float:
        return self.predictive_ll_per_obs[n_states] - self.predictive_ll_per_obs[1]


@dataclass(frozen=True)
class RollingEvaluation:
    folds: tuple[FoldResult, ...]
    emission_family: EmissionFamily = "gaussian"

    def mean_gain(self, n_states: int) -> float:
        return float(np.mean([fold.gain_over_baseline(n_states) for fold in self.folds]))

    def improved_fraction(self, n_states: int) -> float:
        return float(np.mean([fold.gain_over_baseline(n_states) > 0 for fold in self.folds]))


def _fold_scores(
    family: EmissionFamily,
    scaled_train: FloatArray,
    scaled_window: FloatArray,
    n_states: int,
    *,
    n_restarts: int,
    seed: int,
    max_iter: int,
    tol: float,
) -> tuple[float, FloatArray]:
    """Log-likelihood gain of the window over its training prefix, and filtered probabilities."""

    if family == "gaussian":
        model = fit_gaussian_hmm(
            scaled_train, n_states, n_restarts=n_restarts, seed=seed, max_iter=max_iter, tol=tol
        )
        gain = score(model, scaled_window) - score(model, scaled_train)
        return gain, filtered_proba(model, scaled_window)
    t_model = student_t.fit_student_t_hmm(
        scaled_train, n_states, n_restarts=n_restarts, seed=seed, max_iter=max_iter, tol=tol
    )
    gain = student_t.score(t_model, scaled_window) - student_t.score(t_model, scaled_train)
    return gain, student_t.filtered_proba(t_model, scaled_window)


def rolling_origin_evaluate(
    observations: FloatArray,
    state_counts: tuple[int, ...] = (2, 3),
    *,
    initial_train: int,
    test_size: int,
    step: int | None = None,
    n_restarts: int = 3,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
    emission_family: EmissionFamily = "gaussian",
) -> RollingEvaluation:
    """Expanding-window evaluation; each fold fits only on rows before its test block.

    Standardization statistics come from the training rows only. Predictive log-likelihood is
    ``log p(train + test) - log p(train)`` under the fixed training parameters, so the test block
    is scored conditional on its history rather than as a fresh sequence. A one-state baseline of
    the same emission family is always fit. Occupancy is the mean filtered (past-only) probability
    over the test block. Fold boundaries depend only on the series length and fold arguments.
    """

    if emission_family not in EMISSION_FAMILIES:
        raise ValueError(f"emission_family must be one of {EMISSION_FAMILIES}")
    data = np.asarray(observations, dtype=np.float64)
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError("observations must be a finite 2-D array")
    if initial_train < 2 or test_size < 1 or (step is not None and step < 1):
        raise ValueError("initial_train must be >= 2; test_size and step must be >= 1")
    advance = step or test_size
    counts = tuple(sorted(set(state_counts) | {1}))
    folds: list[FoldResult] = []
    train_end = initial_train
    while train_end + test_size <= data.shape[0]:
        train = data[:train_end]
        mean, std = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-12)
        scaled_train = (train - mean) / std
        scaled_window = (data[: train_end + test_size] - mean) / std
        lls: dict[int, float] = {}
        occupancy: dict[int, FloatArray] = {}
        for n_states in counts:
            gain, filtered = _fold_scores(
                emission_family,
                scaled_train,
                scaled_window,
                n_states,
                n_restarts=n_restarts,
                seed=seed,
                max_iter=max_iter,
                tol=tol,
            )
            lls[n_states] = gain / test_size
            occupancy[n_states] = filtered[train_end:].mean(axis=0)
        folds.append(FoldResult(train_end, train_end + test_size, lls, occupancy))
        train_end += advance
    if not folds:
        raise ValueError("series too short for one train/test fold")
    return RollingEvaluation(tuple(folds), emission_family)


@dataclass(frozen=True)
class FamilyComparisonRow:
    """Held-out predictive log-likelihood per observation of both families on one fold."""

    train_end: int
    test_end: int
    n_states: int
    gaussian_ll_per_obs: float
    student_t_ll_per_obs: float

    @property
    def difference(self) -> float:
        """Student-t minus Gaussian; positive means Student-t predicted the test block better."""

        return self.student_t_ll_per_obs - self.gaussian_ll_per_obs


@dataclass(frozen=True)
class EmissionFamilyComparison:
    """Gaussian and Student-t rolling evaluations on identical folds and state counts."""

    gaussian: RollingEvaluation
    student_t: RollingEvaluation

    def __post_init__(self) -> None:
        if (self.gaussian.emission_family, self.student_t.emission_family) != (
            "gaussian",
            "student_t",
        ):
            raise ValueError("expected one Gaussian and one Student-t evaluation, in that order")
        if len(self.gaussian.folds) != len(self.student_t.folds) or any(
            (g.train_end, g.test_end, sorted(g.predictive_ll_per_obs))
            != (t.train_end, t.test_end, sorted(t.predictive_ll_per_obs))
            for g, t in zip(self.gaussian.folds, self.student_t.folds, strict=True)
        ):
            raise ValueError("family evaluations must share folds and state counts")

    @property
    def state_counts(self) -> tuple[int, ...]:
        return tuple(sorted(self.gaussian.folds[0].predictive_ll_per_obs))

    def rows(self) -> tuple[FamilyComparisonRow, ...]:
        """Per-fold, per-state-count predictive log-likelihood of both families."""

        return tuple(
            FamilyComparisonRow(
                g.train_end,
                g.test_end,
                n_states,
                g.predictive_ll_per_obs[n_states],
                t.predictive_ll_per_obs[n_states],
            )
            for g, t in zip(self.gaussian.folds, self.student_t.folds, strict=True)
            for n_states in self.state_counts
        )

    def mean_difference(self, n_states: int) -> float:
        """Mean over folds of Student-t minus Gaussian predictive log-likelihood per observation."""

        return float(np.mean([row.difference for row in self.rows() if row.n_states == n_states]))

    def student_t_better_fraction(self, n_states: int) -> float:
        """Fraction of folds where Student-t has the higher predictive log-likelihood."""

        return float(
            np.mean([row.difference > 0 for row in self.rows() if row.n_states == n_states])
        )


def compare_emission_families(
    observations: FloatArray,
    state_counts: tuple[int, ...] = (2, 3),
    *,
    initial_train: int,
    test_size: int,
    step: int | None = None,
    n_restarts: int = 3,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> EmissionFamilyComparison:
    """Rolling-origin evaluation of both emission families on identical folds and settings.

    Both families fit the same train-only standardized rows with the same seed, so restart ``i``
    of each starts from the same locations and scales. ``rows()`` gives the per-fold table;
    ``mean_difference(k) > 0`` means Student-t predicted held-out data better at ``k`` states.
    """

    def evaluate(family: EmissionFamily) -> RollingEvaluation:
        return rolling_origin_evaluate(
            observations,
            state_counts,
            initial_train=initial_train,
            test_size=test_size,
            step=step,
            n_restarts=n_restarts,
            seed=seed,
            max_iter=max_iter,
            tol=tol,
            emission_family=family,
        )

    return EmissionFamilyComparison(evaluate("gaussian"), evaluate("student_t"))
