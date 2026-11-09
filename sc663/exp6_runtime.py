"""Item 6: runtime per fit of each new solver at p = 40 and p = 97. Run alone, one process."""
import time

import numpy as np
from sklearn.covariance import GraphicalLasso

import glasso_admm as ga
from sc663lib import edges_of, load_real, logsum_mm, planted_graph, sample_laplacian, sample_precision, signed_er_precision, solve_problem1, write_csv

REPEATS = 3
LAM, EPS, FRAC, RW_FRAC = 0.01, 1e-2, 0.2, 1e-2
MAX_TOTAL_ADMM = 500000     # as in exp5
ADMM = dict(tol=1e-6, max_iter=50000)
_, S97, _ = load_real()
X97 = None
_, S40L = sample_laplacian(planted_graph(0, 40), 100, 0, 40)
Q40 = signed_er_precision(0, 40)
_, S40G = sample_precision(Q40, 100, 0)
rows = []


def timed(name, p, data, fn):
    ts, extra = [], {}
    for _ in range(REPEATS):
        t = time.perf_counter()
        extra = fn()
        ts.append(time.perf_counter() - t)
    rows.append(dict(solver=name, p=p, data=data, repeats=REPEATS, median_s=float(np.median(ts)),
                     min_s=float(min(ts)), max_s=float(max(ts)), **{k: extra.get(k, "") for k in ("inner_solves", "all_success", "converged")}))
    print(rows[-1], flush=True)


def mm_fit(S):
    w0, _ = solve_problem1(S)
    def f():
        _, tr = logsum_mm(S, LAM, EPS, w0)
        return dict(inner_solves=len(tr["iters"]), all_success=all(i["success"] for i in tr["iters"]), converged=tr["converged"])
    return f


def p1_fit(S):
    def f():
        _, r = solve_problem1(S)
        return dict(inner_solves=1, all_success=r["success"], converged=r["success"])
    return f


def admm_fit(S, weighted):
    p = S.shape[0]
    iu = edges_of(p)
    lam = FRAC * float(np.abs(S[iu]).max())
    gid, pen = ga._toeplitz_groups(p, 1)
    W = 1.0 + np.abs(S) if weighted else None
    def f():
        _, _, i = ga.solve(S, lam, p, 1, gid=gid, penalize=pen, weights=W, **ADMM)
        return dict(inner_solves=i["iters"], all_success="", converged=i["converged"])
    return f


def rw_fit(S):
    p = S.shape[0]
    iu = edges_of(p)
    lmax = float(np.abs(S[iu]).max())
    gid, pen = ga._toeplitz_groups(p, 1)
    Z, U, _ = ga.solve(S, FRAC * lmax, p, 1, gid=gid, penalize=pen, **ADMM)
    def f():
        _, tr = ga.reweighted(S, RW_FRAC * lmax, EPS, Z, U, gid, pen, max_total_admm=MAX_TOTAL_ADMM, **ADMM)
        return dict(inner_solves=len(tr["iters"]), all_success="", converged=tr["converged"])
    return f


def skl_fit(S):
    p = S.shape[0]
    iu = edges_of(p)
    lam = FRAC * float(np.abs(S[iu]).max())
    from sklearn.covariance import graphical_lasso
    def f():
        graphical_lasso(S, alpha=lam)
        return dict(inner_solves="", all_success="", converged="")
    return f


for p, SL, SG, tag in ((40, S40L, S40G, "simulated, N = 100"), (97, S97, S97, "real S")):
    timed("Problem 1, beta = 0 (start of MM)", p, tag, p1_fit(SL))
    timed(f"Log-sum MM on Problem 1 (lam {LAM}, eps {EPS})", p, tag, mm_fit(SL))
    timed("ADMM graphical lasso, per-entry weights", p, tag, admm_fit(SG, True))
    timed("ADMM graphical lasso, no weights", p, tag, admm_fit(SG, False))
    timed(f"Reweighted glasso MM (lam {RW_FRAC} lmax, eps {EPS})", p, tag, rw_fit(SG))
    timed("sklearn graphical_lasso (reference, defaults)", p, tag, skl_fit(SG))
write_csv("exp6_runtime.csv", rows)
