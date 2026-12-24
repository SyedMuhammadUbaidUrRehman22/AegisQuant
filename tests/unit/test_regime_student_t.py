import math

import numpy as np
import pytest

from regime_detection.hmm import fit_gaussian_hmm, fit_student_t_hmm, gaussian, student_t
from regime_detection.hmm.student_t import (
    DOF_MAX,
    StudentTHMM,
    _emission_logprob,
    _fit_once,
    _order,
    filtered_proba,
    score,
    select_n_states_by_bic,
    smoothed_proba,
    viterbi,
)

_TRANSMAT = np.array([[0.97, 0.03], [0.05, 0.95]])


def _t_regimes(
    steps: int, seed: int, dof: float, n_features: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Two-state HMM with multivariate-t emissions (dof=inf gives Gaussian emissions).

    Uses the scale-mixture form, x = mu + sigma * z / sqrt(w) with w ~ Gamma(dof/2, rate=dof/2)
    shared by every feature of a row, which is exactly the fitted model.
    """

    rng = np.random.default_rng(seed)
    sigma = np.array([[0.01, 1.0], [0.04, 1.5]])[:, :n_features]
    mu = np.array([[0.0005, 0.0], [-0.001, 0.3]])[:, :n_features]
    states = np.empty(steps, dtype=np.int64)
    states[0] = 0
    draws = rng.random(steps)
    for t in range(1, steps):
        states[t] = int(draws[t] > _TRANSMAT[states[t - 1], 0])
    z = rng.standard_normal((steps, n_features))
    w = rng.gamma(dof / 2.0, 2.0 / dof, size=(steps, 1)) if np.isfinite(dof) else 1.0
    return mu[states] + sigma[states] * z / np.sqrt(w), states


def _held_out_per_obs(train: np.ndarray, full: np.ndarray) -> tuple[float, float]:
    """Predictive log-likelihood per test observation, Student-t then Gaussian."""

    t_model = fit_student_t_hmm(train, 2, n_restarts=2, seed=1, max_iter=100, tol=1e-4)
    g_model = fit_gaussian_hmm(train, 2, n_restarts=2, seed=1, max_iter=100, tol=1e-4)
    n_test = full.shape[0] - train.shape[0]
    t_gain = (score(t_model, full) - score(t_model, train)) / n_test
    g_gain = (gaussian.score(g_model, full) - gaussian.score(g_model, train)) / n_test
    return t_gain, g_gain


def test_emission_density_matches_closed_forms() -> None:
    x = np.array([[-3.0], [0.0], [0.7], [12.0]])
    mean, scale = np.array([[0.5]]), np.array([[4.0]])
    z = (x[:, 0] - 0.5) / 2.0
    cauchy = -np.log(np.pi * 2.0 * (1.0 + z**2))
    assert np.allclose(_emission_logprob(x, mean, scale, np.array([1.0]))[:, 0], cauchy)
    t3 = np.log(2.0 / (np.pi * np.sqrt(3.0) * 2.0)) - 2.0 * np.log1p(z**2 / 3.0)
    assert np.allclose(_emission_logprob(x, mean, scale, np.array([3.0]))[:, 0], t3)
    # Bivariate: approaches the diagonal Gaussian as dof grows, and integrates to one.
    obs = np.array([[0.1, -0.4], [2.0, 1.0]])
    means, scales = np.array([[0.0, 0.5]]), np.array([[0.25, 2.0]])
    gauss = gaussian._emission_logprob(obs, means, scales)
    assert np.allclose(_emission_logprob(obs, means, scales, np.array([1e7])), gauss, atol=1e-6)
    grid = np.linspace(-40.0, 40.0, 801)
    xx, yy = np.meshgrid(grid, grid)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    density = np.exp(_emission_logprob(points, np.zeros((1, 2)), np.ones((1, 2)), np.array([5.0])))
    assert density.sum() * (grid[1] - grid[0]) ** 2 == pytest.approx(1.0, abs=2e-3)


def test_recovers_heavy_tailed_two_state_parameters_and_states() -> None:
    obs, truth = _t_regimes(1000, seed=3, dof=4.0)
    model = fit_student_t_hmm(obs, 2, n_restarts=2, seed=1, tol=1e-5)
    assert model.converged
    assert np.allclose(np.sqrt(model.scales[:, 0]), [0.01, 0.04], rtol=0.15)
    assert np.all((model.dofs > 2.5) & (model.dofs < 8.0))
    assert np.allclose(model.transmat, _TRANSMAT, atol=0.03)
    assert np.allclose(model.transmat.sum(axis=1), 1.0)
    assert np.isclose(model.startprob.sum(), 1.0)
    assert np.mean(viterbi(model, obs) == truth) > 0.9
    assert score(model, obs) == pytest.approx(model.log_likelihood, rel=1e-12)
    assert model.n_parameters == 1 + 2 + 4 + 2
    assert model.bic == pytest.approx(-2 * model.log_likelihood + 9 * np.log(1000))


def test_em_log_likelihood_never_decreases() -> None:
    obs, _ = _t_regimes(600, seed=4, dof=4.0, n_features=2)
    trace: list[float] = []
    model = _fit_once(obs, 2, np.random.default_rng(2), 40, -np.inf, 1e-8, (2.1, 200.0), trace)
    assert model is not None
    steps = np.diff(trace)
    assert len(trace) == 40
    assert steps.min() > -1e-9 * abs(trace[-1])
    assert trace[-1] - trace[0] > 10.0
    assert model.log_likelihood >= trace[-1] - 1e-9 * abs(trace[-1])


def test_dof_grows_on_gaussian_data_and_matches_gaussian_held_out() -> None:
    obs, _ = _t_regimes(1000, seed=3, dof=np.inf)
    model = fit_student_t_hmm(obs[:700], 2, n_restarts=2, seed=1, max_iter=100, tol=1e-4)
    gauss = fit_gaussian_hmm(obs[:700], 2, n_restarts=2, seed=1, max_iter=100, tol=1e-4)
    assert model.dofs.min() > 30.0
    assert model.dofs.max() == DOF_MAX
    # Two extra parameters buy no likelihood, so BIC keeps the Gaussian.
    assert model.bic > gauss.bic
    t_gain, g_gain = _held_out_per_obs(obs[:700], obs)
    assert abs(t_gain - g_gain) < 5e-3


def test_student_t_beats_gaussian_held_out_on_heavy_tailed_data() -> None:
    obs, _ = _t_regimes(1000, seed=3, dof=4.0)
    t_gain, g_gain = _held_out_per_obs(obs[:700], obs)
    assert t_gain - g_gain > 0.01


def test_one_state_recovers_iid_t_degrees_of_freedom() -> None:
    rng = np.random.default_rng(0)
    obs = (0.02 * rng.standard_t(5.0, size=4000))[:, None]
    model = fit_student_t_hmm(obs, 1, n_restarts=1, tol=1e-8)
    assert 4.0 < model.dofs[0] < 6.5
    assert np.sqrt(model.scales[0, 0]) == pytest.approx(0.02, rel=0.05)
    assert model.transmat.tolist() == [[1.0]]


def test_fit_is_deterministic_for_fixed_seed() -> None:
    obs, _ = _t_regimes(400, seed=5, dof=5.0, n_features=2)
    first = fit_student_t_hmm(obs, 2, n_restarts=2, seed=11, max_iter=30)
    second = fit_student_t_hmm(obs, 2, n_restarts=2, seed=11, max_iter=30)
    for name in ("startprob", "transmat", "means", "scales", "dofs"):
        assert np.array_equal(getattr(first, name), getattr(second, name))
    assert first.log_likelihood == second.log_likelihood
    assert (first.n_iter, first.converged) == (second.n_iter, second.converged)


def test_states_are_ordered_by_implied_variance_of_feature_zero() -> None:
    # State 0 has the smaller scale but the larger variance: 1 * 2.5 / 0.5 = 5 > 2 * 200 / 198.
    pi, a, means, scales, dofs = _order(
        np.array([0.3, 0.7]),
        np.array([[0.9, 0.1], [0.2, 0.8]]),
        np.array([[1.0], [2.0]]),
        np.array([[1.0], [2.0]]),
        np.array([2.5, 200.0]),
    )
    assert means[:, 0].tolist() == [2.0, 1.0]
    assert scales[:, 0].tolist() == [2.0, 1.0]
    assert dofs.tolist() == [200.0, 2.5]
    assert pi.tolist() == [0.7, 0.3]
    assert a.tolist() == [[0.8, 0.2], [0.1, 0.9]]
    obs, _ = _t_regimes(600, seed=6, dof=4.0, n_features=2)
    model = fit_student_t_hmm(obs, 3, n_restarts=1, seed=0, max_iter=30)
    assert np.all(np.diff(model.variances[:, 0]) >= 0)
    assert np.allclose(model.variances, model.scales * (model.dofs / (model.dofs - 2))[:, None])


@pytest.mark.parametrize(
    ("observations", "kwargs", "message"),
    [
        (np.zeros(10), {}, "2-D"),
        (np.array([[0.0], [np.nan], [1.0], [2.0]]), {}, "finite"),
        (np.ones((10, 1)), {"n_states": 0}, "at least 1"),
        (np.ones((10, 1)), {"n_restarts": 0}, "at least 1"),
        (np.ones((5, 1)), {"n_states": 3}, "too few"),
        (np.ones((10, 1)), {"scale_floor": 0.0}, "scale_floor"),
        (np.ones((10, 1)), {"dof_bounds": (2.0, 50.0)}, "dof_bounds"),
        (np.ones((10, 1)), {"dof_bounds": (30.0, 10.0)}, "dof_bounds"),
        (np.ones((10, 1)), {"dof_bounds": (3.0, np.inf)}, "dof_bounds"),
    ],
)
def test_fit_rejects_invalid_input(
    observations: np.ndarray, kwargs: dict[str, object], message: str
) -> None:
    arguments: dict[str, object] = {"n_states": 2, "n_restarts": 1, **kwargs}
    with pytest.raises(ValueError, match=message):
        fit_student_t_hmm(observations, **arguments)  # type: ignore[arg-type]


def test_model_rejects_parameters_without_finite_variance() -> None:
    with pytest.raises(ValueError, match="dofs"):
        StudentTHMM(
            np.array([1.0]),
            np.array([[1.0]]),
            np.zeros((1, 1)),
            np.ones((1, 1)),
            np.array([2.0]),
            0.0,
            1,
            True,
            10,
        )


def test_degenerate_inputs_stay_finite_and_normalized() -> None:
    rng = np.random.default_rng(1)
    constant_column = np.column_stack([rng.standard_t(4.0, size=300), np.full(300, 3.0)])
    repeated_rows = np.repeat(rng.standard_normal((5, 1)), 60, axis=0)
    for obs in (constant_column, repeated_rows):
        model = fit_student_t_hmm(obs, 3, n_restarts=2, seed=0, max_iter=25)
        assert np.isfinite(model.log_likelihood)
        assert np.all(model.scales >= 1e-8)
        assert np.all((model.dofs >= 2.1) & (model.dofs <= DOF_MAX))
        assert np.allclose(model.transmat.sum(axis=1), 1.0)
        assert np.allclose(filtered_proba(model, obs).sum(axis=1), 1.0)
    # Squared deviations overflow float64: every restart is discarded and the fit refuses.
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite log-likelihood"):
        fit_student_t_hmm(np.array([[1e200], [-1e200], [1e200], [-1e200]]), 1, n_restarts=2)


def test_filtered_probabilities_are_past_only() -> None:
    obs, _ = _t_regimes(500, seed=7, dof=4.0, n_features=2)
    model = fit_student_t_hmm(obs, 2, n_restarts=1, seed=2, max_iter=30)
    altered = obs.copy()
    altered[300:] = 50.0 * altered[300:] + 3.0
    full, changed = filtered_proba(model, obs), filtered_proba(model, altered)
    np.testing.assert_allclose(changed[:300], full[:300], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(filtered_proba(model, obs[:300]), full[:300], rtol=1e-12, atol=1e-15)
    assert np.abs(changed[300:] - full[300:]).max() > 0.01
    assert np.allclose(full.sum(axis=1), 1.0)
    # Smoothed posteriors look ahead, which is why they are research-only.
    assert np.abs(smoothed_proba(model, altered)[:300] - smoothed_proba(model, obs)[:300]).max() > 0


def test_bic_selects_two_states_on_heavy_tailed_regimes() -> None:
    obs, _ = _t_regimes(800, seed=8, dof=4.0)
    best, scores = select_n_states_by_bic(
        obs, range(1, 4), n_restarts=1, seed=3, max_iter=60, tol=1e-4
    )
    assert best.n_states == 2
    assert scores[2] < scores[1]
    assert math.isfinite(scores[3])
    assert isinstance(best, student_t.StudentTHMM)
