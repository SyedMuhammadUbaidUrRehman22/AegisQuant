"""Restart-stability and state-count-stability diagnostics for Gaussian HMM fits.

Pure functions over in-memory arrays; no database access. Fitted states are canonically ordered by
ascending variance of feature 0, so parameters from different seeds are compared state by state
without matching. That comparison is only meaningful when the feature-0 variances are well
separated; ``RestartStability.ordering_ambiguous`` flags fits where they are not.

Every fit is deterministic for its inputs and seed, so ``workers > 1`` (a process pool) returns
exactly the same results as a serial run.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np

from regime_detection.hmm.gaussian import (
    FloatArray,
    GaussianHMM,
    filtered_proba,
    fit_gaussian_hmm,
    score,
    viterbi,
)

# Documented initializations: seed ``s`` drives restart streams ``SeedSequence(s).spawn(n)``.
DEFAULT_STABILITY_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
# A seed "reaches the best optimum" when its total log-likelihood is within this many nats per
# observation of the best seed. EM stopped at tol=1e-4 can sit slightly below a shared optimum.
DEFAULT_LL_TOLERANCE_PER_OBS = 1e-4
# Adjacent feature-0 variances closer than this relative gap make the canonical order fragile.
DEFAULT_ORDERING_GAP = 0.05
_STD_FLOOR = 1e-12  # Matches rolling_origin_evaluate's train-only standardization floor.


def map_jobs[T, R](function: Callable[[T], R], jobs: Sequence[T], workers: int = 1) -> list[R]:
    """Apply ``function`` to each job in order, optionally across worker processes.

    ``function`` must be a module-level callable so it can be pickled. Results keep job order.
    """

    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1 or len(jobs) <= 1:
        return [function(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(function, jobs))


def _as_observations(observations: FloatArray) -> FloatArray:
    data = np.asarray(observations, dtype=np.float64)
    if data.ndim != 2 or not np.all(np.isfinite(data)):
        raise ValueError("observations must be a finite 2-D array")
    return data


def _unique(values: Sequence[int], name: str) -> tuple[int, ...]:
    items = tuple(int(value) for value in values)
    if not items or len(set(items)) != len(items):
        raise ValueError(f"{name} must be nonempty and unique")
    return items


_FitJob = tuple[FloatArray, int, int, int, int, float]


def _fit_job(job: _FitJob) -> GaussianHMM:
    data, n_states, n_restarts, seed, max_iter, tol = job
    return fit_gaussian_hmm(
        data, n_states, n_restarts=n_restarts, seed=seed, max_iter=max_iter, tol=tol
    )


def fit_seed_grid(
    observations: FloatArray,
    state_counts: Sequence[int],
    seeds: Sequence[int],
    *,
    n_restarts: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    workers: int = 1,
) -> dict[tuple[int, int], GaussianHMM]:
    """Fit every ``(seed, n_states)`` pair with ``n_restarts`` restarts per fit.

    Keys are ``(seed, n_states)`` in seed-major order. Larger state counts are dispatched first so
    a process pool is not left waiting on the slowest fits.
    """

    data = _as_observations(observations)
    keys = [
        (seed, n_states)
        for seed in _unique(seeds, "seeds")
        for n_states in _unique(state_counts, "state_counts")
    ]
    dispatch = sorted(keys, key=lambda key: -key[1])
    jobs: list[_FitJob] = [(data, k, n_restarts, seed, max_iter, tol) for seed, k in dispatch]
    fitted = dict(zip(dispatch, map_jobs(_fit_job, jobs, workers), strict=True))
    return {key: fitted[key] for key in keys}


@dataclass(frozen=True)
class RestartStability:
    """How much a fit depends on its initialization, for one state count and restart setting.

    Arrays indexed by seed follow ``seeds``. Parameter dispersion is the population standard
    deviation across seeds; deviations are measured from the best-likelihood seed. Occupancy and
    Viterbi agreement are in-sample (on the fitted observations); occupancy uses filtered,
    past-only probabilities.
    """

    n_states: int
    n_restarts: int
    seeds: tuple[int, ...]
    n_observations: int
    log_likelihoods: tuple[float, ...]
    converged: tuple[bool, ...]
    ll_tolerance: float
    means_std: FloatArray
    variances_std: FloatArray
    transmat_std: FloatArray
    max_means_deviation: float
    max_variances_deviation: float
    max_transmat_deviation: float
    occupancy: FloatArray
    viterbi_agreement: FloatArray
    min_variance_gap: float
    ordering_ambiguous: bool

    @property
    def best_log_likelihood(self) -> float:
        return max(self.log_likelihoods)

    @property
    def best_seed(self) -> int:
        return self.seeds[int(np.argmax(self.log_likelihoods))]

    @property
    def log_likelihood_spread(self) -> float:
        return max(self.log_likelihoods) - min(self.log_likelihoods)

    @property
    def fraction_at_best(self) -> float:
        best = self.best_log_likelihood
        return float(np.mean([best - ll <= self.ll_tolerance for ll in self.log_likelihoods]))

    @property
    def occupancy_std(self) -> FloatArray:
        return self.occupancy.std(axis=0)

    @property
    def max_occupancy_std(self) -> float:
        return float(self.occupancy_std.max())

    def _pairwise(self) -> FloatArray:
        upper = np.triu_indices(len(self.seeds), k=1)
        return self.viterbi_agreement[upper]

    @property
    def min_viterbi_agreement(self) -> float:
        pairs = self._pairwise()
        return float(pairs.min()) if pairs.size else 1.0

    @property
    def mean_viterbi_agreement(self) -> float:
        pairs = self._pairwise()
        return float(pairs.mean()) if pairs.size else 1.0


def _min_variance_gap(model: GaussianHMM) -> float:
    """Smallest relative gap between adjacent canonical feature-0 variances (1.0 for one state)."""

    variances = model.variances[:, 0]
    if variances.size < 2:
        return 1.0
    return float(np.min(np.diff(variances) / variances[1:]))


def summarize_restarts(
    observations: FloatArray,
    models: Sequence[GaussianHMM],
    seeds: Sequence[int],
    *,
    n_restarts: int,
    ll_tolerance_per_obs: float = DEFAULT_LL_TOLERANCE_PER_OBS,
    ordering_gap: float = DEFAULT_ORDERING_GAP,
) -> RestartStability:
    """Summarize already-fitted models that differ only in their seed."""

    data = _as_observations(observations)
    labels = _unique(seeds, "seeds")
    if len(models) != len(labels):
        raise ValueError("one model per seed is required")
    if ll_tolerance_per_obs < 0 or not 0 <= ordering_gap < 1:
        raise ValueError("ll_tolerance_per_obs must be >= 0 and ordering_gap within [0, 1)")
    shapes = {(model.n_states, model.n_features, model.n_observations) for model in models}
    if shapes != {(models[0].n_states, data.shape[1], data.shape[0])}:
        raise ValueError("models must share one state count and match the observations")
    lls = np.array([model.log_likelihood for model in models])
    best = int(np.argmax(lls))

    def dispersion(arrays: list[FloatArray]) -> tuple[FloatArray, float]:
        stacked = np.stack(arrays)
        return stacked.std(axis=0), float(np.max(np.abs(stacked - stacked[best])))

    means_std, means_dev = dispersion([model.means for model in models])
    variances_std, variances_dev = dispersion([model.variances for model in models])
    transmat_std, transmat_dev = dispersion([model.transmat for model in models])
    occupancy = np.stack([filtered_proba(model, data).mean(axis=0) for model in models])
    paths = np.stack([viterbi(model, data) for model in models])
    agreement = (paths[:, None, :] == paths[None, :, :]).mean(axis=2)
    min_gap = min(_min_variance_gap(model) for model in models)
    return RestartStability(
        n_states=models[0].n_states,
        n_restarts=n_restarts,
        seeds=labels,
        n_observations=data.shape[0],
        log_likelihoods=tuple(float(value) for value in lls),
        converged=tuple(model.converged for model in models),
        ll_tolerance=ll_tolerance_per_obs * data.shape[0],
        means_std=means_std,
        variances_std=variances_std,
        transmat_std=transmat_std,
        max_means_deviation=means_dev,
        max_variances_deviation=variances_dev,
        max_transmat_deviation=transmat_dev,
        occupancy=occupancy,
        viterbi_agreement=agreement,
        min_variance_gap=min_gap,
        ordering_ambiguous=min_gap < ordering_gap,
    )


def restart_stability(
    observations: FloatArray,
    n_states: int,
    *,
    seeds: Sequence[int] = DEFAULT_STABILITY_SEEDS,
    n_restarts: int = 1,
    max_iter: int = 100,
    tol: float = 1e-4,
    ll_tolerance_per_obs: float = DEFAULT_LL_TOLERANCE_PER_OBS,
    ordering_gap: float = DEFAULT_ORDERING_GAP,
    workers: int = 1,
) -> RestartStability:
    """Fit once per seed with ``n_restarts`` restarts and summarize the spread of the results.

    Use ``n_restarts=1`` to measure single-initialization behavior and the configured restart
    count to check that the multi-restart fit reliably reaches the same optimum.
    """

    grid = fit_seed_grid(
        observations,
        (n_states,),
        seeds,
        n_restarts=n_restarts,
        max_iter=max_iter,
        tol=tol,
        workers=workers,
    )
    return summarize_restarts(
        observations,
        list(grid.values()),
        seeds,
        n_restarts=n_restarts,
        ll_tolerance_per_obs=ll_tolerance_per_obs,
        ordering_gap=ordering_gap,
    )


def select_by_bic(scores: Mapping[int, float]) -> int:
    """Lowest-BIC state count; ties go to the smaller count, as in ``select_n_states_by_bic``."""

    if not scores:
        raise ValueError("at least one BIC score is required")
    return min(sorted(scores), key=lambda n_states: scores[n_states])


@dataclass(frozen=True)
class StateCountAgreement:
    """Selected state counts under several labels (seeds or fold cutoffs)."""

    labels: tuple[int, ...]
    selected: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.labels or len(self.labels) != len(self.selected):
            raise ValueError("labels and selections must be nonempty and aligned")

    @property
    def counts(self) -> dict[int, int]:
        tally = Counter(self.selected)
        return {n_states: tally[n_states] for n_states in sorted(tally)}

    @property
    def modal(self) -> int:
        """Most frequent selection; ties go to the smaller state count."""

        counts = self.counts
        return max(sorted(counts), key=lambda n_states: (counts[n_states], -n_states))

    @property
    def agreement(self) -> float:
        """Fraction of labels that selected the modal state count."""

        return self.counts[self.modal] / len(self.selected)


def bic_agreement_across_seeds(
    grid: Mapping[tuple[int, int], GaussianHMM], seeds: Sequence[int], state_counts: Sequence[int]
) -> tuple[dict[int, dict[int, float]], StateCountAgreement]:
    """Per-seed BIC tables from ``fit_seed_grid`` output and how often seeds pick the same count."""

    labels = _unique(seeds, "seeds")
    counts = _unique(state_counts, "state_counts")
    tables = {seed: {k: grid[(seed, k)].bic for k in counts} for seed in labels}
    selected = tuple(select_by_bic(tables[seed]) for seed in labels)
    return tables, StateCountAgreement(labels, selected)


def fold_schedule(
    n_observations: int, *, initial_train: int, test_size: int, step: int | None = None
) -> tuple[tuple[int, int], ...]:
    """``(train_end, test_end)`` row bounds, identical to ``rolling_origin_evaluate``'s folds."""

    if initial_train < 2 or test_size < 1 or (step is not None and step < 1):
        raise ValueError("initial_train must be >= 2; test_size and step must be >= 1")
    advance = step or test_size
    folds: list[tuple[int, int]] = []
    train_end = initial_train
    while train_end + test_size <= n_observations:
        folds.append((train_end, train_end + test_size))
        train_end += advance
    if not folds:
        raise ValueError("series too short for one train/test fold")
    return tuple(folds)


def standardize_train(train: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Train-only mean and floored population standard deviation, as in rolling evaluation."""

    data = _as_observations(train)
    return data.mean(axis=0), np.maximum(data.std(axis=0), _STD_FLOOR)


@dataclass(frozen=True)
class FoldFit:
    """Models for one expanding-window fold, fit on standardized training rows only.

    ``test_filtered[k]`` holds filtered (past-only) probabilities for rows ``train_end:test_end``
    under the ``k``-state model, so its parameters are out-of-sample for those rows.
    ``predictive_ll_per_obs[k]`` is ``(log p(train + test) - log p(train)) / test rows``, the
    quantity ``rolling_origin_evaluate`` reports for the same fold and settings.
    """

    train_end: int
    test_end: int
    mean: FloatArray
    std: FloatArray
    models: dict[int, GaussianHMM]
    test_filtered: dict[int, FloatArray]
    predictive_ll_per_obs: dict[int, float]

    @property
    def bic(self) -> dict[int, float]:
        return {n_states: model.bic for n_states, model in self.models.items()}

    @property
    def selected_n_states(self) -> int:
        """State count with the lowest in-sample BIC on this fold's training rows."""

        return select_by_bic(self.bic)

    @property
    def best_heldout_n_states(self) -> int:
        """State count with the highest held-out log-likelihood; ties go to the smaller count."""

        scores = self.predictive_ll_per_obs
        return max(sorted(scores), key=lambda n_states: (scores[n_states], -n_states))

    @property
    def test_occupancy(self) -> dict[int, FloatArray]:
        return {k: probabilities.mean(axis=0) for k, probabilities in self.test_filtered.items()}

    def gain_over_baseline(self, n_states: int) -> float:
        return self.predictive_ll_per_obs[n_states] - self.predictive_ll_per_obs[1]


_FoldJob = tuple[FloatArray, int, int, int, int, int, float]


def _fold_job(job: _FoldJob) -> tuple[GaussianHMM, FloatArray, float]:
    scaled_window, train_end, n_states, n_restarts, seed, max_iter, tol = job
    scaled_train = scaled_window[:train_end]
    model = fit_gaussian_hmm(
        scaled_train, n_states, n_restarts=n_restarts, seed=seed, max_iter=max_iter, tol=tol
    )
    gain = score(model, scaled_window) - score(model, scaled_train)
    test_rows = scaled_window.shape[0] - train_end
    return model, filtered_proba(model, scaled_window)[train_end:], gain / test_rows


def fit_fold_models(
    observations: FloatArray,
    schedule: Sequence[tuple[int, int]],
    state_counts: Sequence[int],
    *,
    n_restarts: int,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-4,
    workers: int = 1,
) -> tuple[FoldFit, ...]:
    """Fit each state count on each fold's training rows with the rolling-evaluation settings.

    Standardization, fitting and scoring follow ``rolling_origin_evaluate`` exactly, so for the
    same schedule and settings the held-out log-likelihoods and occupancies are identical to its
    output; per-fold BIC selection then describes the very models that were scored.
    """

    data = _as_observations(observations)
    # Like rolling_origin_evaluate, always include the one-state baseline.
    counts = tuple(sorted(set(_unique(state_counts, "state_counts")) | {1}))
    if not schedule:
        raise ValueError("schedule must contain at least one fold")
    if any(not 2 <= train < test <= data.shape[0] for train, test in schedule):
        raise ValueError("each fold needs 2 <= train_end < test_end <= number of observations")
    scaled: list[FloatArray] = []
    scales: list[tuple[FloatArray, FloatArray]] = []
    for train_end, test_end in schedule:
        mean, std = standardize_train(data[:train_end])
        scales.append((mean, std))
        scaled.append((data[:test_end] - mean) / std)
    keys = [(index, k) for index in range(len(schedule)) for k in counts]
    dispatch = sorted(keys, key=lambda key: -(schedule[key[0]][1] * key[1]))
    jobs: list[_FoldJob] = [
        (scaled[index], schedule[index][0], k, n_restarts, seed, max_iter, tol)
        for index, k in dispatch
    ]
    results = dict(zip(dispatch, map_jobs(_fold_job, jobs, workers), strict=True))
    return tuple(
        FoldFit(
            train_end=train_end,
            test_end=test_end,
            mean=scales[index][0],
            std=scales[index][1],
            models={k: results[(index, k)][0] for k in counts},
            test_filtered={k: results[(index, k)][1] for k in counts},
            predictive_ll_per_obs={k: results[(index, k)][2] for k in counts},
        )
        for index, (train_end, test_end) in enumerate(schedule)
    )


def fold_state_count_agreement(
    fits: Sequence[FoldFit], criterion: Literal["bic", "heldout"] = "bic"
) -> StateCountAgreement:
    """State count chosen per fold (labelled by ``train_end``) and how often folds agree.

    ``"bic"`` uses in-sample BIC on each fold's training rows; ``"heldout"`` uses the highest
    held-out log-likelihood on the fold's test rows.
    """

    if not fits:
        raise ValueError("at least one fold fit is required")
    if criterion == "bic":
        selected = tuple(fit.selected_n_states for fit in fits)
    elif criterion == "heldout":
        selected = tuple(fit.best_heldout_n_states for fit in fits)
    else:
        raise ValueError(f"unknown selection criterion: {criterion!r}")
    return StateCountAgreement(tuple(fit.train_end for fit in fits), selected)
