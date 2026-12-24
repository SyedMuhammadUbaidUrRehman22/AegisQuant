import numpy as np
import pytest

from regime_detection.evaluation import rolling_origin_evaluate
from regime_detection.evaluation.stability import (
    FoldFit,
    StateCountAgreement,
    bic_agreement_across_seeds,
    fit_fold_models,
    fit_seed_grid,
    fold_schedule,
    fold_state_count_agreement,
    map_jobs,
    restart_stability,
    select_by_bic,
    summarize_restarts,
)
from regime_detection.hmm.gaussian import GaussianHMM


def _regime_series(steps: int = 240, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    states = (np.arange(steps) // 40) % 2
    sigma = np.where(states == 1, 0.04, 0.01)
    level = np.where(states == 1, 0.3, 0.1)
    # Feature 0 is volatility-like: higher level and higher dispersion in the stressed state.
    return np.column_stack(
        [level + 0.25 * sigma * rng.standard_normal(steps), sigma * rng.standard_normal(steps)]
    )


def _model(
    means: list[float], variances: list[float], log_likelihood: float, steps: int = 4
) -> GaussianHMM:
    k = len(means)
    return GaussianHMM(
        startprob=np.full(k, 1.0 / k),
        transmat=np.full((k, k), 1.0 / k),
        means=np.array(means)[:, None],
        variances=np.array(variances)[:, None],
        log_likelihood=log_likelihood,
        n_iter=1,
        converged=True,
        n_observations=steps,
    )


def test_fold_schedule_matches_rolling_origin_folds() -> None:
    data = _regime_series(250)[:, :1]
    for step in (None, 30, 70):
        schedule = fold_schedule(250, initial_train=100, test_size=50, step=step)
        rolling = rolling_origin_evaluate(
            data, (2,), initial_train=100, test_size=50, step=step, n_restarts=1, max_iter=2
        )
        assert schedule == tuple((fold.train_end, fold.test_end) for fold in rolling.folds)
    with pytest.raises(ValueError, match="too short"):
        fold_schedule(120, initial_train=100, test_size=50)
    with pytest.raises(ValueError, match="initial_train"):
        fold_schedule(120, initial_train=1, test_size=50)


def test_fold_models_reproduce_rolling_origin_scores_exactly() -> None:
    data = _regime_series()
    options = {"n_restarts": 2, "seed": 3, "max_iter": 25, "tol": 1e-4}
    rolling = rolling_origin_evaluate(data, (2, 3), initial_train=120, test_size=60, **options)
    schedule = fold_schedule(data.shape[0], initial_train=120, test_size=60)
    fits = fit_fold_models(data, schedule, (2, 3), **options)
    assert len(fits) == len(rolling.folds) == 2
    for fit, fold in zip(fits, rolling.folds, strict=True):
        assert fit.predictive_ll_per_obs == fold.predictive_ll_per_obs
        assert set(fit.models) == {1, 2, 3}
        for k in (1, 2, 3):
            assert np.array_equal(fit.test_occupancy[k], fold.test_occupancy[k])
            assert fit.test_filtered[k].shape == (60, k)
        assert fit.gain_over_baseline(2) == fold.gain_over_baseline(2)
        assert fit.selected_n_states == select_by_bic(fit.bic)


def test_fit_fold_models_validates_schedule() -> None:
    data = _regime_series(100)
    with pytest.raises(ValueError, match="at least one fold"):
        fit_fold_models(data, (), (2,), n_restarts=1)
    with pytest.raises(ValueError, match="train_end"):
        fit_fold_models(data, ((50, 120),), (2,), n_restarts=1)


def test_well_separated_regimes_are_stable_across_seeds() -> None:
    data = _regime_series()
    standardized = (data - data.mean(axis=0)) / data.std(axis=0)
    result = restart_stability(standardized, 2, seeds=(0, 1, 2), n_restarts=1, max_iter=40)
    assert result.seeds == (0, 1, 2)
    assert result.fraction_at_best == 1.0
    assert result.log_likelihood_spread < result.ll_tolerance
    assert result.min_viterbi_agreement == 1.0
    assert not result.ordering_ambiguous
    assert result.max_means_deviation < 1e-3
    assert result.occupancy.shape == (3, 2)
    assert np.allclose(result.occupancy.sum(axis=1), 1.0)


def test_summary_measures_disagreement_between_hand_built_fits() -> None:
    data = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    first = _model([-1.0, 1.0], [0.1, 0.2], log_likelihood=-10.0)
    swapped = _model([1.0, -1.0], [0.1, 0.2], log_likelihood=-10.0001)
    worse = _model([-1.0, 1.0], [0.1, 0.2], log_likelihood=-12.0)
    result = summarize_restarts(data, [first, swapped, worse], (7, 8, 9), n_restarts=1)
    assert result.best_seed == 7
    assert result.ll_tolerance == pytest.approx(4e-4)
    assert result.fraction_at_best == pytest.approx(2 / 3)
    assert result.log_likelihood_spread == pytest.approx(2.0)
    assert result.max_means_deviation == pytest.approx(2.0)
    assert result.max_variances_deviation == 0.0
    # Means are {-1, 1, -1} per state across seeds: population std is sqrt(8/9).
    assert np.allclose(result.means_std, np.sqrt(8 / 9))
    assert result.viterbi_agreement[0, 2] == 1.0
    assert result.viterbi_agreement[0, 1] == 0.0
    assert result.min_viterbi_agreement == 0.0
    assert result.mean_viterbi_agreement == pytest.approx(1 / 3)
    assert result.min_variance_gap == pytest.approx(0.5)


def test_near_equal_variances_flag_ambiguous_ordering() -> None:
    data = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    close = _model([-1.0, 1.0], [1.0, 1.02], log_likelihood=-5.0)
    result = summarize_restarts(data, [close], (0,), n_restarts=3, ordering_gap=0.05)
    assert result.ordering_ambiguous
    assert result.min_variance_gap == pytest.approx(0.02 / 1.02)
    assert result.min_viterbi_agreement == 1.0  # a single seed has no pairs
    assert not summarize_restarts(
        data, [close], (0,), n_restarts=3, ordering_gap=0.01
    ).ordering_ambiguous


def test_summary_rejects_mismatched_inputs() -> None:
    data = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    model = _model([-1.0, 1.0], [0.1, 0.2], log_likelihood=-1.0)
    with pytest.raises(ValueError, match="one model per seed"):
        summarize_restarts(data, [model], (0, 1), n_restarts=1)
    with pytest.raises(ValueError, match="match the observations"):
        summarize_restarts(data[:3], [model], (0,), n_restarts=1)
    with pytest.raises(ValueError, match="unique"):
        summarize_restarts(data, [model, model], (0, 0), n_restarts=1)
    three = _model([-1.0, 0.0, 1.0], [0.1, 0.2, 0.3], log_likelihood=-1.0)
    with pytest.raises(ValueError, match="one state count"):
        summarize_restarts(data, [model, three], (0, 1), n_restarts=1)


def test_state_count_agreement_and_bic_ties_prefer_fewer_states() -> None:
    agreement = StateCountAgreement((10, 20, 30, 40), (3, 2, 3, 2))
    assert agreement.counts == {2: 2, 3: 2}
    assert agreement.modal == 2
    assert agreement.agreement == 0.5
    assert StateCountAgreement((1, 2, 3), (4, 4, 2)).modal == 4
    assert select_by_bic({3: 10.0, 2: 10.0, 1: 11.0}) == 2
    with pytest.raises(ValueError, match="aligned"):
        StateCountAgreement((1, 2), (2,))
    with pytest.raises(ValueError, match="at least one"):
        select_by_bic({})


def test_bic_agreement_across_seeds_uses_each_seeds_fits() -> None:
    def fitted(k: int, log_likelihood: float) -> GaussianHMM:
        return _model(
            [float(i) for i in range(k)], [1.0 + i for i in range(k)], log_likelihood, 100
        )

    grid = {
        (0, 1): fitted(1, -200.0),
        (0, 2): fitted(2, -150.0),
        (1, 1): fitted(1, -200.0),
        (1, 2): fitted(2, -199.0),
    }
    tables, agreement = bic_agreement_across_seeds(grid, (0, 1), (1, 2))
    assert tables[0][2] == grid[(0, 2)].bic
    assert agreement.selected == (2, 1)
    assert agreement.agreement == 0.5


def test_fold_agreement_by_bic_and_held_out_likelihood() -> None:
    def fold(train_end: int, ll: dict[int, float], bic_ll: dict[int, float]) -> FoldFit:
        models = {
            k: _model([float(i) for i in range(k)], [1.0] * k, value, 50)
            for k, value in bic_ll.items()
        }
        return FoldFit(train_end, train_end + 10, np.zeros(1), np.ones(1), models, {}, ll)

    fits = [
        fold(50, {1: -1.0, 2: -0.5}, {1: -100.0, 2: -50.0}),
        fold(60, {1: -1.0, 2: -1.5}, {1: -100.0, 2: -99.0}),
    ]
    assert fold_state_count_agreement(fits, "bic").selected == (2, 1)
    assert fold_state_count_agreement(fits, "heldout").selected == (2, 1)
    assert fold_state_count_agreement(fits).labels == (50, 60)
    assert fits[0].gain_over_baseline(2) == 0.5
    with pytest.raises(ValueError, match="criterion"):
        fold_state_count_agreement(fits, "aic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        fold_state_count_agreement([])


def test_seed_grid_is_identical_serially_and_in_worker_processes() -> None:
    data = _regime_series(120)
    serial = fit_seed_grid(data, (1, 2), (0, 5), n_restarts=1, max_iter=10)
    parallel = fit_seed_grid(data, (1, 2), (0, 5), n_restarts=1, max_iter=10, workers=2)
    assert list(serial) == [(0, 1), (0, 2), (5, 1), (5, 2)]
    assert list(parallel) == list(serial)
    for key, model in serial.items():
        assert parallel[key].log_likelihood == model.log_likelihood
        assert np.array_equal(parallel[key].means, model.means)
    with pytest.raises(ValueError, match="workers"):
        map_jobs(abs, [1], workers=0)
