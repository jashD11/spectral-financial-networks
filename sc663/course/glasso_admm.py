"""Graphical lasso by ADMM, with per-entry weights and warm starts.

Copied from paper2_ticc/solver/toeplitz_admm.py (which is left unedited) and
extended in three ways, each marked EXTENSION below:
  1. `weights`: per-entry soft-threshold at lam * weights_ij / rho.
  2. `Z0`, `U0`: warm start.
  3. returns diagnostics with Theta (iterations, converged, whether the
     positive-definiteness guard fired).

Objective, for w = 1:
    minimize  -log det Theta + tr(S Theta) + lam sum_{i != j} weights_ij |Theta_ij|
The diagonal is never penalised. Both triangles count, as in the course's
||Q||_{1,off} and in sklearn's objective.

Reweighted graphical lasso (COURSE C2) is `reweighted` below.
"""

import numpy as np
from scipy.linalg import eigh


def _toeplitz_groups(n, w):
    """Unchanged from the original: position -> shared parameter, and which are penalised."""
    N = n * w
    gid = np.full((N, N), -1, dtype=int)
    groups = {}
    penalize = []

    def key(m, i, j):
        if m == 0:
            i, j = min(i, j), max(i, j)
        return (m, i, j)

    for a in range(w):
        for b in range(w):
            m = b - a
            for i in range(n):
                for j in range(n):
                    x, y = a * n + i, b * n + j
                    k = key(m, i, j) if m >= 0 else key(-m, j, i)
                    if k not in groups:
                        groups[k] = len(groups)
                        is_main_diag = (k[0] == 0 and k[1] == k[2])
                        penalize.append(not is_main_diag)
                    gid[x, y] = groups[k]
    return gid, np.array(penalize, dtype=bool)


def _project_soft(M, gid, penalize, thr):
    """Group-average then soft-threshold; `thr` is a scalar or per-group array (EXTENSION 1)."""
    flat = gid.ravel()
    n_groups = penalize.size
    sums = np.bincount(flat, weights=M.ravel(), minlength=n_groups)
    counts = np.bincount(flat, minlength=n_groups)
    means = sums / counts
    out = means.copy()
    p = penalize
    t = thr[p] if np.ndim(thr) else thr
    out[p] = np.sign(means[p]) * np.maximum(np.abs(means[p]) - t, 0.0)
    return out[gid]


def solve(S, lam, n, w=1, rho=1.0, max_iter=1000, tol=1e-4, gid=None, penalize=None,
          weights=None, Z0=None, U0=None):
    """ADMM. Returns (Z, U, info). tol keeps the original meaning: r, s < tol * N."""
    N = n * w
    if gid is None or penalize is None:
        gid, penalize = _toeplitz_groups(n, w)

    Z = np.eye(N) if Z0 is None else Z0
    U = np.zeros((N, N)) if U0 is None else U0
    if weights is None:
        thr = lam / rho
    else:                                                    # EXTENSION 1
        n_groups = penalize.size
        flat = gid.ravel()
        thr = (lam / rho) * (np.bincount(flat, weights=weights.ravel(), minlength=n_groups)
                             / np.bincount(flat, minlength=n_groups))

    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        M = rho * (Z - U) - S
        M = 0.5 * (M + M.T)
        d, Q = eigh(M)
        d_theta = (d + np.sqrt(d ** 2 + 4.0 * rho)) / (2.0 * rho)
        Theta = (Q * d_theta) @ Q.T

        Z_old = Z
        Z = _project_soft(Theta + U, gid, penalize, thr)
        U = U + Theta - Z

        r = np.linalg.norm(Theta - Z)
        s = rho * np.linalg.norm(Z - Z_old)
        eps = tol * N
        if r < eps and s < eps:
            converged = True
            break

    min_eig = np.linalg.eigvalsh(Z).min()
    guard = bool(min_eig < 1e-6)
    if guard:
        Z = Z + (1e-6 - min_eig) * np.eye(N)
    return Z, U, dict(iters=it, converged=converged, pd_guard=guard, r=float(r), s=float(s))


def nll(S, Q):
    """-log det Q + tr(S Q)."""
    return float(np.sum(S * Q) - np.linalg.slogdet(Q)[1])


def logsum_objective(S, Q, lam, eps):
    off = ~np.eye(Q.shape[0], dtype=bool)
    return nll(S, Q) + float(lam * np.sum(np.log(np.abs(Q[off]) + eps)))


def n_edges(Q):
    """Non-zero entries strictly above the diagonal (exact zeros come from the Z update)."""
    return int(np.count_nonzero(Q[np.triu_indices(Q.shape[0], 1)]))


def bic(S, Q, N):
    """BIC = N (tr(SQ) - log det Q) + log(N) * edges."""
    return N * nll(S, Q) + np.log(N) * n_edges(Q)


def reweighted(S, lam, eps, Q0, U0, gid, penalize, max_mm=50, rtol=1e-4, max_total_admm=None, **admm):
    """Log-sum MM: Q^(t+1) = weighted graphical lasso with w_ij = 1 / (|q^t_ij| + eps).

    `max_total_admm` stops MM once the ADMM iterations of this fit reach that total.
    A fit stopped this way has converged = False and budget_hit = True.
    """
    p = S.shape[0]
    Q, U = Q0, U0
    F0 = logsum_objective(S, Q, lam, eps)
    trace = []
    converged = False
    budget_hit = False
    total_admm = 0
    for t in range(1, max_mm + 1):
        weights = 1.0 / (np.abs(Q) + eps)
        new, U, info = solve(S, lam, p, 1, gid=gid, penalize=penalize, weights=weights,
                             Z0=Q, U0=U, **admm)
        rel = float(np.linalg.norm(new - Q) / max(np.linalg.norm(Q), 1e-300))
        trace.append(dict(t=t, F=logsum_objective(S, new, lam, eps), rel=rel, **info))
        Q = new
        total_admm += info["iters"]
        if rel < rtol:
            converged = True
            break
        if max_total_admm is not None and total_admm >= max_total_admm:
            budget_hit = True
            break
    return Q, dict(F0=F0, iters=trace, converged=converged, budget_hit=budget_hit)
