"""Graphical lasso paths, known-graph refit, neighbourhood selection, tuning rules."""
import warnings

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

import glasso_admm as ga
from common import edges_of

ADMM = dict(tol=1e-6, max_iter=50000)
MAX_TOTAL_ADMM = 500000
FRACS = tuple(np.logspace(0.0, np.log10(0.02), 20))     # descending, as fractions of lmax


def lambda_max(S):
    return float(np.abs(S[edges_of(S.shape[0])]).max())


def glasso_path(S, lams):
    """ADMM along descending penalties, warm started. List of dicts with Q, U, info."""
    p = S.shape[0]
    gid, pen = ga._toeplitz_groups(p, 1)
    out, Z, U = [], None, None
    for lam in lams:
        Z, U, info = ga.solve(S, lam, p, 1, gid=gid, penalize=pen, Z0=Z, U0=U, **ADMM)
        out.append(dict(lam=lam, Q=Z, U=U, info=info))
    return out


def reweighted(S, lam, eps, start):
    """Log-sum MM from a glasso solution `start` (a glasso_path entry)."""
    p = S.shape[0]
    gid, pen = ga._toeplitz_groups(p, 1)
    return ga.reweighted(S, lam, eps, start["Q"], start["U"], gid, pen, max_total_admm=MAX_TOTAL_ADMM, **ADMM)


def adjacency(Q):
    A = Q != 0
    A[np.diag_indices(Q.shape[0])] = False
    return A | A.T


def refit_graph(S, A, tol=1e-6, max_sweeps=500):
    """Maximum likelihood with the zeros of A imposed (lecture 3, known-graph fit).

    Cycles through the nodes updating the estimated covariance W so that W copies S on
    the diagonal and the edges (Hastie, Tibshirani, Friedman, ESL Algorithm 17.1).
    Returns (Q, info), with Q = None when the fit fails or does not converge, which
    is expected for dense graphs when N <= p because the estimate need not exist.
    """
    p = S.shape[0]
    if not A.any():
        return np.diag(1.0 / np.diag(S)), dict(ok=True, sweeps=0, reason="empty")
    W = S.copy()
    scale = max(float(np.abs(S).max()), 1e-300)
    converged, sweeps = False, 0
    try:
        for sweeps in range(1, max_sweeps + 1):
            change = 0.0
            for j in range(p):
                others = np.delete(np.arange(p), j)
                nb = np.flatnonzero(A[j])
                if nb.size == 0:
                    new = np.zeros(p - 1)
                else:
                    beta = cho_solve(cho_factor(W[np.ix_(nb, nb)]), S[nb, j])
                    new = W[np.ix_(others, nb)] @ beta
                change = max(change, float(np.abs(new - W[others, j]).max()))
                W[others, j] = new
                W[j, others] = new
            if change < tol * scale:
                converged = True
                break
        if not converged:
            return None, dict(ok=False, sweeps=sweeps, reason="max_sweeps")
        np.linalg.cholesky(W)
        Q = np.linalg.inv(W)
    except (LinAlgError, np.linalg.LinAlgError):
        return None, dict(ok=False, sweeps=sweeps, reason="not_positive_definite")
    off = ~(A | np.eye(p, dtype=bool))
    if off.any() and np.abs(Q[off]).max() > 1e-3 * np.abs(Q).max():
        return None, dict(ok=False, sweeps=sweeps, reason="zeros_not_met")
    Q[off] = 0.0
    Q = 0.5 * (Q + Q.T)
    try:
        np.linalg.cholesky(Q)
    except np.linalg.LinAlgError:
        return None, dict(ok=False, sweeps=sweeps, reason="not_positive_definite")
    return Q, dict(ok=True, sweeps=sweeps, reason="")


def bic_refit(S, A, N):
    """(BIC on the known-graph fit of A, or inf when that fit does not exist; info)."""
    Q, info = refit_graph(S, A)
    if Q is None:
        return float("inf"), info
    return float(N * ga.nll(S, Q) + np.log(N) * int(A[edges_of(A.shape[0])].sum())), info


def standardize(X, ref=None):
    ref = X if ref is None else ref
    return (X - ref.mean(axis=0)) / ref.std(axis=0)


def ns_path(Z, alphas):
    """Node-wise lasso along descending penalties on standardised Z.

    Returns (B, n_warn): B[k] is p x p with row j the coefficients for node j.
    """
    p = Z.shape[1]
    B = np.zeros((len(alphas), p, p))
    n_warn = 0
    for j in range(p):
        others = np.delete(np.arange(p), j)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            _, coefs, _ = lasso_path(Z[:, others], Z[:, j], alphas=np.asarray(alphas), max_iter=100000, tol=1e-6)
        n_warn += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        B[:, j, others] = coefs.T
    return B, n_warn


def ns_alpha_max(Z):
    return float(np.abs((Z.T @ Z / Z.shape[0])[edges_of(Z.shape[1])]).max())


def or_rule(B):
    A = B != 0
    return A | A.T


def ns_bic(Z, B):
    """Sum over nodes of N log(RSS / N) + log(N) k, with least squares on each selected set.

    inf when a node selects so many neighbours that the refit is saturated.
    """
    N, p = Z.shape
    total = 0.0
    for j in range(p):
        sel = np.flatnonzero(B[j])
        if sel.size >= N - 1:
            return float("inf")
        y = Z[:, j]
        if sel.size:
            coef = np.linalg.lstsq(Z[:, sel], y, rcond=None)[0]
            y = y - Z[:, sel] @ coef
        rss = float(y @ y)
        if rss <= 0.0:
            return float("inf")
        total += N * np.log(rss / N) + np.log(N) * sel.size
    return total


def folds(N, seed, k=5):
    rng = np.random.default_rng([seed, N, 5101])
    ids = rng.permutation(N) % k
    return [(np.flatnonzero(ids != f), np.flatnonzero(ids == f)) for f in range(k)]


def cov(X, ref=None):
    ref = X if ref is None else ref
    Xc = X - ref.mean(axis=0)
    return Xc.T @ Xc / X.shape[0]


def cv_glasso(X, lams, splits):
    """Held-out negative log-likelihood summed over folds, and each fold's fitted path."""
    scores = np.zeros(len(lams))
    paths = []
    for tr, te in splits:
        path = glasso_path(cov(X[tr]), lams)
        Ste = cov(X[te], X[tr])
        scores += np.array([len(te) * ga.nll(Ste, e["Q"]) for e in path])
        paths.append(path)
    return scores, paths


def cv_ns(X, fracs, alpha_ref, splits):
    """Held-out squared error summed over nodes and folds, with penalties on a shared scale."""
    alphas = np.asarray(fracs) * alpha_ref
    scores = np.zeros(len(alphas))
    n_warn = 0
    for tr, te in splits:
        Ztr = standardize(X[tr])
        B, w = ns_path(Ztr, alphas)
        n_warn += w
        Zte = standardize(X[te], X[tr])
        for k in range(len(alphas)):
            resid = Zte - Zte @ B[k].T
            scores[k] += float((resid ** 2).sum())
    return scores, n_warn


def f_increases(F0, iters):
    """(count of strict increases of F, count above 1e-9 relative, largest change)."""
    F = np.array([F0] + [r["F"] for r in iters])
    d = np.diff(F)
    return (int(np.sum(d > 0)), int(np.sum(d > 1e-9 * np.abs(F[:-1]))),
            float(d.max()) if d.size else 0.0)
