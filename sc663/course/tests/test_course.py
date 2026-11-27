"""Run from sc663/course with single threading: ../../.venv/bin/python -m pytest tests -q"""
import os
import sys

import numpy as np
import pytest
from sklearn.covariance import graphical_lasso

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import estimators as es  # noqa: E402
import generators as g  # noqa: E402
import glasso_admm as ga  # noqa: E402
import metrics as mt  # noqa: E402
from common import edges_of  # noqa: E402


@pytest.mark.parametrize("network", g.NETWORKS)
@pytest.mark.parametrize("method", g.METHODS)
def test_generator_support_and_positive_definite(network, method):
    iu = edges_of(40)
    for seed in range(5):
        A, Q, rec = g.matched_precision(network, method, seed)
        assert np.linalg.eigvalsh(Q)[0] > 0
        assert np.array_equal(Q[iu] != 0, A[iu])
        assert np.allclose(np.diag(Q), 1.0)
        assert rec["lmin_after"] >= rec["lmin_before"] - 1e-12


@pytest.mark.parametrize("network", g.NETWORKS)
def test_lambda_min_matched_across_methods(network):
    for seed in range(5):
        a = g.matched_precision(network, "dominance", seed)[2]["lmin_after"]
        b = g.matched_precision(network, "partial_orth", seed)[2]["lmin_after"]
        assert a == pytest.approx(b, abs=1e-9)


def test_partial_orth_has_unit_diagonal_before_scaling():
    A = g.er_graph(0)
    assert np.allclose(np.diag(g.partial_orth(0, A)), 1.0)


def test_hub_graph_shape():
    A = g.hub_graph(0)
    deg = np.sort(A.sum(axis=1))
    assert A[edges_of(40)].sum() == 36
    assert list(deg[-4:]) == [9, 9, 9, 9] and set(deg[:-4]) == {1}


def test_refit_matches_lecture_three_closed_form():
    S = np.array([[2.0, 0.7, 0.9], [0.7, 1.5, 0.4], [0.9, 0.4, 1.2]])
    A = np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]], dtype=bool)
    Q, info = es.refit_graph(S, A, tol=1e-10)
    assert info["ok"]
    W = np.linalg.inv(Q)
    assert W[0, 1] == pytest.approx(S[0, 2] * S[1, 2] / S[2, 2], abs=1e-8)
    assert Q[0, 1] == 0.0
    for a, b in [(0, 0), (1, 1), (2, 2), (0, 2), (1, 2)]:
        assert W[a, b] == pytest.approx(S[a, b], abs=1e-8)


def test_refit_copies_s_on_diagonal_and_edges():
    A, Q0, _ = g.matched_precision("er", "dominance", 1)
    _, S = g.sample(Q0, 400, 1)
    Q, info = es.refit_graph(S, A, tol=1e-9, max_sweeps=5000)
    assert info["ok"]
    W = np.linalg.inv(Q)
    keep = A | np.eye(40, dtype=bool)
    assert np.abs((W - S)[keep]).max() < 1e-6
    assert np.count_nonzero(Q[~keep]) == 0


def test_refit_reports_failure_when_estimate_cannot_exist():
    A, Q0, _ = g.matched_precision("er", "dominance", 2)
    _, S = g.sample(Q0, 10, 2)
    full = ~np.eye(40, dtype=bool)
    Q, info = es.refit_graph(S, full)
    assert Q is None and not info["ok"]


def test_empty_graph_refit():
    S = np.diag([2.0, 4.0]) + 0.1
    Q, info = es.refit_graph(S, np.zeros((2, 2), dtype=bool))
    assert info["ok"] and Q[0, 1] == 0.0 and Q[0, 0] == pytest.approx(1 / S[0, 0])


def test_admm_agrees_with_sklearn_on_one_example():
    A, Q0, _ = g.matched_precision("er", "dominance", 0)
    _, S = g.sample(Q0, 400, 0)
    lam = 0.2 * es.lambda_max(S)
    Z = es.glasso_path(S, [lam])[0]["Q"]
    _, Qs = graphical_lasso(S, alpha=lam, tol=1e-10, enet_tol=1e-10, max_iter=2000)
    iu = edges_of(40)
    assert np.array_equal(Z[iu] != 0, np.abs(Qs[iu]) > 1e-8)
    assert np.abs(Z - Qs).max() < 0.02


def test_neighbourhood_selection_recovers_chain():
    p = 10
    Q = np.eye(p) + np.diag(np.full(p - 1, -0.4), 1) + np.diag(np.full(p - 1, -0.4), -1)
    X, _ = g.sample(Q, 2000, 3)
    Z = es.standardize(X)
    a = 0.1
    B, n_warn = es.ns_path(Z, [a])
    est = es.or_rule(B[0])
    true = Q != 0
    true[np.diag_indices(p)] = False
    assert n_warn == 0
    assert np.array_equal(est, true)


def test_reweighted_objective_never_rises():
    A, Q0, _ = g.matched_precision("hub", "dominance", 0)
    _, S = g.sample(Q0, 100, 0)
    lmax = es.lambda_max(S)
    start = es.glasso_path(S, [0.3 * lmax])[0]
    for frac, eps in [(0.01, 1e-2), (0.03, 1e-2), (0.03, 1e-3)]:
        _, tr = es.reweighted(S, frac * lmax, eps, start)
        F = np.array([tr["F0"]] + [x["F"] for x in tr["iters"]])
        assert (np.diff(F) <= 1e-9 * np.abs(F[:-1])).all()


def test_bias_metrics():
    Q0 = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 1.0]])
    Qhat = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 1.0]])
    m = mt.bias_metrics(Qhat, Q0)
    assert m["bias"] == pytest.approx(((0.3 - 0.5) + (0.0 - 0.2)) / 2)
    assert m["bias_detected"] == pytest.approx(0.3 - 0.5)


def test_folds_partition():
    sp = es.folds(23, 0)
    te = np.concatenate([t for _, t in sp])
    assert np.array_equal(np.sort(te), np.arange(23))
    for tr, t in sp:
        assert set(tr).isdisjoint(t)


def test_ga_copy_is_unchanged_interface():
    assert callable(ga.solve) and callable(ga.reweighted)


def test_hub_graph_at_p50_has_five_stars():
    A = g.hub_graph(0, p=50)
    deg = np.sort(A.sum(axis=1))
    assert A[edges_of(50)].sum() == 45
    assert list(deg[-5:]) == [9] * 5 and set(deg[:-5]) == {1}


def test_q_is_fixed_across_data_seeds():
    """Handout v2: Q stays fixed in a setting; only the data change with the seed."""
    import a_simulation as a
    _, Q1, _ = g.matched_precision("er", "dominance", a.Q_SEED, a.P)
    _, Q2, _ = g.matched_precision("er", "dominance", a.Q_SEED, a.P)
    assert np.array_equal(Q1, Q2)
    X1, _ = g.sample(Q1, 50, 0)
    X2, _ = g.sample(Q1, 50, 1)
    assert not np.allclose(X1, X2)


def test_c2_bisection_hits_target_edge_count():
    import c2_matched as c2
    A0, Q0, _ = g.matched_precision("er", "dominance", 0)
    _, S = g.sample(Q0, 100, 0)
    iu = edges_of(40)

    def fit(lam):
        e = es.glasso_path(S, [lam])[0]
        return int(es.adjacency(e["Q"])[iu].sum()), e

    lam, edges, _, _ = c2.bisect(fit, 50, 1e-3 * es.lambda_max(S), es.lambda_max(S))
    assert abs(edges - 50) <= 1
