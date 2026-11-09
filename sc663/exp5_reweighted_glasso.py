"""Item 5: plain vs log-sum-reweighted graphical lasso at a BIC-chosen lambda.

Each dataset is saved to results/exp5_parts/ as soon as it finishes. --resume keeps
those files and runs only the missing datasets.

Grid limit: reweighted fits use only lam / eps >= 0.2 lmax. lam / eps is the penalty
on an entry that is currently zero. A timing run on N = 20, seed 0 found fits at
lam / eps = 0.1 lmax did not finish in 100 s for both values of eps.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

import glasso_admm as ga
from sc663lib import F_increases, RESULTS, edges_of, pmap, sample_precision, signed_er_precision, write_csv

P = 40
NS = (20, 100, 400)
SEEDS = range(10)
EPSS = (1e-3, 1e-2)
PLAIN_FRACS = tuple(np.logspace(np.log10(0.02), 0.0, 15))
RW_FRACS = tuple(np.logspace(-5.0, 0.0, 16))
LAM_OVER_EPS_MIN = 0.2          # keep reweighted fits with frac / eps >= this
MAX_TOTAL_ADMM = 500000         # ADMM iterations per reweighted fit, summed over MM steps
ADMM = dict(tol=1e-6, max_iter=50000)
PARTS = os.path.join(RESULTS, "exp5_parts")


def rw_grid(eps):
    return tuple(f for f in RW_FRACS if f / eps >= LAM_OVER_EPS_MIN)


def part_path(seed, N):
    return os.path.join(PARTS, f"N{N}_seed{seed}.json")


def metrics(Q, Q0, iu):
    est, tru = Q[iu] != 0, Q0[iu] != 0
    tp, fp, fn = int((est & tru).sum()), int((est & ~tru).sum()), int((~est & tru).sum())
    bias = float(np.mean(np.abs(Q[iu][tru]) - np.abs(Q0[iu][tru])))
    return dict(edges=int(est.sum()), tp=tp, fp=fp, fn=fn, tpr=tp / max(int(tru.sum()), 1),
                fpr=fp / max(int((~tru).sum()), 1), f1=2 * tp / max(2 * tp + fp + fn, 1), bias=bias)


def job(arg):
    seed, N = arg
    started = time.perf_counter()
    Q0 = signed_er_precision(seed, P)
    _, S = sample_precision(Q0, N, seed)
    iu = edges_of(P)
    lmax = float(np.abs(S[iu]).max())
    gid, pen = ga._toeplitz_groups(P, 1)
    grid, solves = [], []
    best = None
    for i, f in enumerate(PLAIN_FRACS):
        Z, U, info = ga.solve(S, f * lmax, P, 1, gid=gid, penalize=pen, **ADMM)
        b = ga.bic(S, Z, N)
        grid.append(dict(method="plain", seed=seed, N=N, eps="", frac=f, bic=b, **metrics(Z, Q0, iu),
                         mm_iters=0, mm_converged="", admm_all_converged=info["converged"], pd_guard=info["pd_guard"],
                         n_inc=0, n_inc_rel=0, max_inc=0.0, budget_hit=False, at_boundary=i in (0, len(PLAIN_FRACS) - 1), at_low_edge=i == 0))
        solves.append(dict(method="plain", seed=seed, N=N, eps="", frac=f, t=0, F="", rel="", **info))
        if best is None or b < best[0]:
            best = (b, Z, U, i)
    _, Zb, Ub, _ = best
    for eps in EPSS:
        fracs = rw_grid(eps)
        for i, f in enumerate(fracs):
            Q, tr = ga.reweighted(S, f * lmax, eps, Zb, Ub, gid, pen, max_total_admm=MAX_TOTAL_ADMM, **ADMM)
            inc = F_increases(tr["F0"], tr["iters"])
            grid.append(dict(method="reweighted", seed=seed, N=N, eps=eps, frac=f, bic=ga.bic(S, Q, N), **metrics(Q, Q0, iu),
                             mm_iters=len(tr["iters"]), mm_converged=tr["converged"],
                             admm_all_converged=all(x["converged"] for x in tr["iters"]),
                             pd_guard=any(x["pd_guard"] for x in tr["iters"]),
                             n_inc=inc[0], n_inc_rel=inc[1], max_inc=inc[2], budget_hit=tr["budget_hit"],
                             at_boundary=i in (0, len(fracs) - 1), at_low_edge=i == 0))
            for x in tr["iters"]:
                solves.append(dict(method="reweighted", seed=seed, N=N, eps=eps, frac=f, **x))
    dd = np.sqrt(np.diag(Q0))
    sc = np.abs(Q0 / np.outer(dd, dd))[iu]
    info = dict(seed=seed, N=N, true_edges=int((Q0[iu] != 0).sum()), lmin=float(np.linalg.eigvalsh(Q0)[0]),
                scaled_q_min=float(sc[sc > 0].min()), scaled_q_median=float(np.median(sc[sc > 0])), scaled_q_max=float(sc.max()))
    tmp = part_path(seed, N) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(grid=grid, solves=solves, info=info), fh)
    os.replace(tmp, part_path(seed, N))
    print(f"finished N={N} seed={seed} in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if not a.resume:
        shutil.rmtree(PARTS, ignore_errors=True)
    os.makedirs(PARTS, exist_ok=True)
    jobs = [(s, N) for N in NS for s in SEEDS]
    pmap(job, [j for j in jobs if not os.path.exists(part_path(*j))], a.workers)
    out = [json.load(open(part_path(*j))) for j in jobs]
    write_csv("exp5_grid.csv", [r for o in out for r in o["grid"]])
    write_csv("exp5_solves.csv", [r for o in out for r in o["solves"]])
    write_csv("exp5_truth.csv", [o["info"] for o in out])
