import numpy as np

from regime_detection.hmm import (
    filtered_proba,
    fit_gaussian_hmm,
    score,
    select_n_states_by_bic,
    smoothed_proba,
    viterbi,
)
from regime_detection.hmm.gaussian import _backward, _emission_logprob, _forward, _safe_log


def _two_state_series(steps: int = 1500, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    transmat = np.array([[0.97, 0.03], [0.05, 0.95]])
    sigma = np.array([0.01, 0.04])
    mu = np.array([0.0005, -0.001])
    states = np.empty(steps, dtype=np.int64)
    states[0] = 0
    for t in range(1, steps):
        states[t] = rng.choice(2, p=transmat[states[t - 1]])
    returns = mu[states] + sigma[states] * rng.standard_normal(steps)
    return returns[:, None], states


def test_forward_backward_matches_brute_force_likelihood() -> None:
    obs = np.array([[0.1], [-0.2], [0.05], [0.3]])
    means = np.array([[0.0], [0.2]])
    variances = np.array([[0.04], [0.09]])
    pi = np.array([0.6, 0.4])
    a = np.array([[0.7, 0.3], [0.2, 0.8]])
    log_b = _emission_logprob(obs, means, variances)
    _, forward_ll = _forward(log_b, _safe_log(pi), _safe_log(a))
    total = 0.0
    for path in np.ndindex(2, 2, 2, 2):
        p = pi[path[0]] * np.exp(log_b[0, path[0]])
        for t in range(1, 4):
            p *= a[path[t - 1], path[t]] * np.exp(log_b[t, path[t]])
        total += p
    assert np.isclose(forward_ll, np.log(total))
    alpha, ll = _forward(log_b, _safe_log(pi), _safe_log(a))
    beta = _backward(log_b, _safe_log(a))
    assert np.allclose(np.exp(alpha + beta - ll).sum(axis=1), 1.0)


def test_recovers_two_state_parameters_and_states() -> None:
    obs, truth = _two_state_series()
    model = fit_gaussian_hmm(obs, 2, n_restarts=5, seed=1)
    assert model.converged
    assert np.allclose(np.sqrt(model.variances[:, 0]), [0.01, 0.04], rtol=0.15)
    assert model.variances[0, 0] < model.variances[1, 0]
    accuracy = np.mean(viterbi(model, obs) == truth)
    assert accuracy > 0.9
    assert np.allclose(model.transmat.sum(axis=1), 1.0)
    assert np.isclose(model.startprob.sum(), 1.0)


def test_fit_is_deterministic_for_fixed_seed() -> None:
    obs, _ = _two_state_series(600)
    first = fit_gaussian_hmm(obs, 2, n_restarts=3, seed=11)
    second = fit_gaussian_hmm(obs, 2, n_restarts=3, seed=11)
    assert np.array_equal(first.means, second.means)
    assert first.log_likelihood == second.log_likelihood


def test_bic_selects_two_states_over_one_and_beats_one_state_held_out() -> None:
    obs, _ = _two_state_series(800)
    best, scores = select_n_states_by_bic(
        obs, range(1, 4), n_restarts=2, seed=3, tol=1e-3, max_iter=60
    )
    assert best.n_states == 2
    assert scores[2] < scores[1]
    train, test = obs[:560], obs[560:]
    one = fit_gaussian_hmm(train, 1, n_restarts=1)
    two = fit_gaussian_hmm(train, 2, n_restarts=2, seed=3, tol=1e-3, max_iter=60)
    assert score(two, test) > score(one, test)


def test_filtered_probabilities_ignore_future_observations() -> None:
    obs, _ = _two_state_series(500)
    model = fit_gaussian_hmm(obs, 2, n_restarts=3, seed=2)
    full = filtered_proba(model, obs)
    prefix = filtered_proba(model, obs[:300])
    assert np.allclose(full[:300], prefix)
    assert np.allclose(full.sum(axis=1), 1.0)
    # Smoothed posteriors do depend on the future, which is why they are research-only.
    gap = np.abs(smoothed_proba(model, obs)[:300] - smoothed_proba(model, obs[:300]))
    assert gap.max() > 0.0


def test_gaussian_fit_outputs_are_pinned() -> None:
    # Regression pin for refactors of the shared recursions. The values were produced by the
    # original implementation; the tolerance only absorbs cross-platform BLAS rounding.
    obs, _ = _two_state_series(400, seed=21)
    model = fit_gaussian_hmm(obs[:300], 2, n_restarts=2, seed=5, max_iter=60, tol=1e-8)

    def pinned(actual: object, expected: object) -> None:
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-9, atol=1e-12)

    assert (model.n_iter, model.converged) == (15, True)
    pinned(model.log_likelihood, 770.240924146487)
    pinned(model.means, [[0.000251428053337756], [0.007309104897241481]])
    pinned(model.variances, [[0.00010268772240291108], [0.001776165146059445]])
    pinned(
        model.transmat,
        [[0.9579807077149871, 0.04201929228501294], [0.073448844834712, 0.926551155165288]],
    )
    pinned(model.startprob, [0.9999999999234929, 7.650714863595637e-11])
    pinned(score(model, obs), 1078.1189058130324)
    pinned(
        filtered_proba(model, obs)[[0, 150, 399]],
        [
            [0.9999999999024032, 9.759679470263754e-11],
            [0.9526833429174504, 0.04731665708253031],
            [0.9790710429795274, 0.020928957020359112],
        ],
    )
    pinned(
        smoothed_proba(model, obs)[[0, 150, 399]],
        [
            [0.9999999999852207, 1.4291580186420981e-11],
            [0.9944375516207781, 0.00556244837888908],
            [0.9790710429795274, 0.020928957020359112],
        ],
    )
    path = viterbi(model, obs)
    assert int(path.sum()) == 98
    switches = [8, 24, 52, 56, 90, 115, 157, 167, 186, 189, 195, 223, 290, 302]
    assert np.flatnonzero(np.diff(path)).tolist() == switches
