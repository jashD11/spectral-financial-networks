"""Aside: l1 and log-sum on the Laplacian-constrained learner (Problem 1 of Ying,
Cardoso and Palomar, arXiv 2006.14925), using Paper 1's L-BFGS-B solver unchanged.

    min_w  sum_l w_l (q_l + beta) - log gdet L(w),  w >= 0,  q_l = S_ii + S_jj - 2 S_ij.

Log-sum MM replaces beta by lam / (w_l^t + eps) at iteration t, warm started, from the
beta = 0 fit, stopping at relative change 1e-4 or 50 iterations. Only lam <= 0.3 is
run: the pilot found fits at lam >= 1 numerically singular. Synthetic data: planted
connected Erdos-Renyi graphs (p = 40, edge probability 0.1, weights U[0.5, 2]),
N(0, L^+) samples, 20 seeds per N. Real data: the NIFTY 50 correlation matrix.
Every L-BFGS-B solve's success flag is recorded.

Run from sc663/course:  python laplacian_aside.py --workers 6
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

import estimators as es
import laplacian_solver as ls
from common import HERE, edges_of, pmap, write_csv
from data.nifty_tickers import SECTOR_OF

P = 40
NS = (20, 100, 400)
SEEDS = range(20)
BETAS = (0.0, 0.1, 1.0, 10.0)
LAMS = (0.01, 0.03, 0.1, 0.3)
EPS = 1e-3
MAX_ITER, TOL = 2000, 1e-6
MAX_MM, RTOL = 50, 1e-4

_LAST = {}
_orig_minimize = ls.minimize


def _recording_minimize(*args, **kwargs):
    res = _orig_minimize(*args, **kwargs)
    _LAST.update(success=bool(res.success), status=int(res.status), nit=int(res.nit))
    return res


ls.minimize = _recording_minimize


def to_L(w, p):
    W = np.zeros((p, p))
    W[edges_of(p)] = w
    W = W + W.T
    return np.diag(W.sum(axis=1)) - W


def q_of(S):
    i, j = edges_of(S.shape[0])
    return S[i, i] + S[j, j] - 2.0 * S[i, j]


def components(w, p):
    W = np.zeros((p, p))
    W[edges_of(p)] = w
    return int(connected_components(W + W.T > 0, directed=False)[0])


def solve(S, beta=0.0, c=None, w0=None):
    """Problem 1 with linear term q_l + beta + c_l; c enters through S'_ij = S_ij - c_l / 2."""
    M = S
    if c is not None:
        i, j = edges_of(S.shape[0])
        M = S.copy()
        M[i, j] -= c / 2.0
        M[j, i] -= c / 2.0
    L = ls.learn_laplacian(M, beta=beta, max_iter=MAX_ITER, tol=TOL, w0=w0)
    return -L[edges_of(S.shape[0])], dict(_LAST)


def F(q, w, p, lam):
    return float(q @ w - ls.log_gdet(to_L(w, p)) + lam * np.sum(np.log(w + EPS)))


def logsum_mm(S, lam, w):
    p, q = S.shape[0], q_of(S)
    Fs, fails, converged, disconnected = [F(q, w, p, lam)], 0, False, False
    for _ in range(MAX_MM):
        new, rec = solve(S, c=lam / (w + EPS), w0=w)
        fails += not rec["success"]
        rel = float(np.linalg.norm(new - w) / max(np.linalg.norm(w), 1e-300))
        w = new
        Fs.append(F(q, w, p, lam))
        disconnected |= components(w, p) > 1
        if rel < RTOL:
            converged = True
            break
    d = np.diff(Fs)
    return w, dict(mm_iters=len(Fs) - 1, mm_converged=converged, solves_failed=fails, disconnected=disconnected,
                   f_inc_rel=int(np.sum(d > 1e-9 * np.abs(np.array(Fs[:-1])))))


def planted(seed, p=P):
    rng = np.random.default_rng([seed, 1001])
    n = len(edges_of(p)[0])
    while True:
        w = (rng.random(n) < 0.1) * rng.uniform(0.5, 2.0, n)
        if components(w, p) == 1:
            return w


def sample(w, N, seed, p=P):
    rng = np.random.default_rng([seed, N, 2002])
    vals, vecs = np.linalg.eigh(to_L(w, p))
    root = (vecs[:, 1:] / np.sqrt(vals[1:])) @ vecs[:, 1:].T
    X = rng.standard_normal((N, p)) @ root
    return X.T @ X / N


def scores(w, truth):
    est = w > 0
    tp, fp, fn = int((est & truth).sum()), int((est & ~truth).sum()), int((~est & truth).sum())
    return dict(edges=int(est.sum()), f1=2 * tp / max(2 * tp + fp + fn, 1), tpr=tp / int(truth.sum()))


def fits(S, extra):
    rows, w0 = [], None
    for beta in BETAS:
        w, rec = solve(S, beta=beta)
        w0 = w if beta == 0.0 else w0
        rows.append(dict(method="l1", par=beta, w=w, mm_iters=0, mm_converged="", solves_failed=int(not rec["success"]),
                         disconnected=components(w, S.shape[0]) > 1, f_inc_rel=0, **extra))
    for lam in LAMS:
        w, info = logsum_mm(S, lam, w0)
        rows.append(dict(method="logsum", par=lam, w=w, **info, **extra))
    return rows


def synthetic_job(arg):
    seed, N = arg
    wt = planted(seed)
    truth = wt > 0
    out = []
    for r in fits(sample(wt, N, seed), dict(data="synthetic", N=N, seed=seed, true_edges=int(truth.sum()))):
        w = r.pop("w")
        r.update(scores(w, truth))
        out.append(r)
    return out


def real_job(_):
    R = pd.read_csv(os.path.join(HERE, "data", "nifty50_returns.csv"), index_col=0)
    S = es.cov(es.standardize(R.values))
    iu = edges_of(S.shape[0])
    sec = np.array([SECTOR_OF[c] for c in R.columns])
    same = sec[iu[0]] == sec[iu[1]]
    out = []
    for r in fits(S, dict(data="nifty", N=S.shape[0], seed="", true_edges="")):
        w = r.pop("w")
        on = w > 0
        r.update(edges=int(on.sum()), f1="", tpr="", within_sector=float(same[on].mean()) if on.any() else float("nan"),
                 components=components(w, S.shape[0]))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = [("real", None)] + [("syn", (s, N)) for N in NS for s in SEEDS]
    out = pmap(run, jobs, args.workers)
    write_csv("lap_fits.csv", [r for rows in out for r in rows])


def run(job):
    kind, arg = job
    return real_job(arg) if kind == "real" else synthetic_job(arg)


if __name__ == "__main__":
    main()
