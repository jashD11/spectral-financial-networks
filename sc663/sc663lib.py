"""Shared code for the SC663 pilot (see reports/sc663_pilot.md).

The Laplacian solver is Paper 1's, unmodified. It is imported and called from
outside; the only intervention is wrapping `minimize` in its namespace, at run
time, so that the L-BFGS-B result of every solve can be recorded (the solver
itself discards it).

Per-edge penalties need no new solver. Since q_l = S_ii + S_jj - 2 S_ij, passing
S' with S'_ij = S_ij - c_l / 2 makes the solver's linear term q_l + c_l exactly.
"""

import os
import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import importlib.util  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    if os.environ.get(var) != "1":
        raise SystemExit(f"{var} must be 1 (see the commands in reports/sc663_pilot.md)")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.join(ROOT, ".venv")):
    raise SystemExit(f"run with {ROOT}/.venv/bin/python, not {sys.executable}")

MGL = os.path.join(ROOT, "modularity_graph_learning")
sys.path.insert(0, MGL)

import numpy as np  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

from common import load_sp  # noqa: E402  (modularity_graph_learning/common.py)
import solver.laplacian_solver as ls  # noqa: E402  (Paper 1)

RESULTS = os.path.join(HERE, "results")
MAX_ITER, TOL = 2000, 1e-6      # the Problem 1 settings of MGL/part2.py:154

# ---------------------------------------------------------------- L-BFGS-B flags
_LAST = {}
_orig_minimize = ls.minimize


def _recording_minimize(*args, **kwargs):
    res = _orig_minimize(*args, **kwargs)
    _LAST.update(success=bool(res.success), status=int(res.status),
                 nit=int(res.nit), nfev=int(res.nfev))
    return res


ls.minimize = _recording_minimize


# ---------------------------------------------------------------- Laplacian helpers
def edges_of(p):
    return np.triu_indices(p, 1)


def to_w(L):
    return -L[edges_of(L.shape[0])]


def to_L(w, p):
    W = np.zeros((p, p))
    iu = edges_of(p)
    W[iu] = w
    W = W + W.T
    return np.diag(W.sum(axis=1)) - W


def q_of(S):
    iu = edges_of(S.shape[0])
    return S[iu[0], iu[0]] + S[iu[1], iu[1]] - 2.0 * S[iu]


def n_components(w, p):
    W = np.zeros((p, p))
    W[edges_of(p)] = w
    return int(connected_components(W + W.T > 0, directed=False)[0])


def solve_problem1(S, beta=0.0, c=None, w0=None):
    """Problem 1 with linear term q_l + beta + c_l. Returns (w, L-BFGS-B record)."""
    M = S
    if c is not None:
        p = S.shape[0]
        iu = edges_of(p)
        M = S.copy()
        M[iu] -= c / 2.0
        M[iu[1], iu[0]] -= c / 2.0
    L = ls.learn_laplacian(M, beta=beta, max_iter=MAX_ITER, tol=TOL, w0=w0)
    return to_w(L), dict(_LAST)


def kkt(S, w, c):
    """Largest |gradient| over active edges and smallest gradient over zero edges."""
    p = S.shape[0]
    iu = edges_of(p)
    Lp = np.linalg.pinv(to_L(w, p), hermitian=True, rcond=1e-12)
    g = q_of(S) + c - (Lp[iu[0], iu[0]] + Lp[iu[1], iu[1]] - 2.0 * Lp[iu])
    act = w > 0
    return (float(np.abs(g[act]).max()) if act.any() else float("nan"),
            float(g[~act].min()) if (~act).any() else float("nan"))


def logsum_F(q, w, p, lam, eps):
    """F(w) = q'w - log gdet L(w) + lam sum_l log(w_l + eps). Same gdet as the solver."""
    return float(q @ w - ls.log_gdet(to_L(w, p)) + lam * np.sum(np.log(w + eps)))


def logsum_mm(S, lam, eps, w_init, max_mm=50, rtol=1e-4):
    """Log-sum MM from w_init: solve Problem 1 with q_l + lam / (w_l^t + eps).

    Returns (w, trace); trace has one dict per MM iteration with the L-BFGS-B
    record, F after the iteration and the relative change. F0 is trace's "F0".
    """
    p = S.shape[0]
    q = q_of(S)
    w = w_init
    F0 = logsum_F(q, w, p, lam, eps)
    trace = []
    converged = False
    c = None
    for t in range(1, max_mm + 1):
        c = lam / (w + eps)
        new, rec = solve_problem1(S, c=c, w0=w)
        rel = float(np.linalg.norm(new - w) / max(np.linalg.norm(w), 1e-300))
        trace.append(dict(t=t, F=logsum_F(q, new, p, lam, eps), rel=rel,
                          comps=n_components(new, p), **rec))
        w = new
        if rel < rtol:
            converged = True
            break
    return w, dict(F0=F0, iters=trace, converged=converged, kkt=kkt(S, w, c))


def F_increases(F0, iters):
    """(count of strict increases of F, count above 1e-9 relative, largest increase)."""
    F = np.array([F0] + [r["F"] for r in iters])
    d = np.diff(F)
    return (int(np.sum(d > 0)), int(np.sum(d > 1e-9 * np.abs(F[:-1]))),
            float(d.max()) if d.size else 0.0)


# ---------------------------------------------------------------- data
def load_real():
    """The 753-day, 97-stock panel: (X frame, correlation S, sector labels)."""
    return load_sp()


def planted_graph(seed, p=40, prob=0.1):
    """Connected Erdos-Renyi graph, weights U[0.5, 2], resampled until connected."""
    rng = np.random.default_rng([seed, 1001])
    iu = edges_of(p)
    while True:
        on = rng.random(len(iu[0])) < prob
        w = on * rng.uniform(0.5, 2.0, len(iu[0]))
        if n_components(w, p) == 1:
            return w


def sample_laplacian(w, N, seed, p=40):
    """N samples from N(0, L^+); S = X'X / N (sample covariance, mean known zero)."""
    rng = np.random.default_rng([seed, N, 2002])
    vals, vecs = np.linalg.eigh(to_L(w, p))
    root = (vecs[:, 1:] / np.sqrt(vals[1:])) @ vecs[:, 1:].T
    X = rng.standard_normal((N, p)) @ root
    return X, X.T @ X / N


def signed_er_precision(seed, p=40, prob=0.1):
    """Erdos-Renyi Q, off-diagonals +/- U[0.5, 2], diag = sum |off| + 1 (dominance)."""
    rng = np.random.default_rng([seed, 3003])
    iu = edges_of(p)
    on = rng.random(len(iu[0])) < prob
    a = on * rng.uniform(0.5, 2.0, len(iu[0])) * rng.choice([-1.0, 1.0], len(iu[0]))
    Q = np.zeros((p, p))
    Q[iu] = a
    Q = Q + Q.T
    Q[np.diag_indices(p)] = np.abs(Q).sum(axis=1) + 1.0
    return Q


def sample_precision(Q, N, seed):
    rng = np.random.default_rng([seed, N, 4004])
    C = np.linalg.cholesky(np.linalg.inv(Q))
    X = (C @ rng.standard_normal((Q.shape[0], N))).T
    return X, X.T @ X / N


# ---------------------------------------------------------------- utilities
def load_toeplitz_admm():
    """paper2_ticc/solver/toeplitz_admm.py by file path (its package name clashes)."""
    path = os.path.join(ROOT, "paper2_ticc", "solver", "toeplitz_admm.py")
    spec = importlib.util.spec_from_file_location("toeplitz_admm_original", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pmap(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))


def write_csv(name, rows):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)
