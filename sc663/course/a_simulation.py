"""Parts A and C2 on simulated data: one job per (network, Q method, N, seed).

One Q per (network, Q method), drawn with Q_SEED; `seed` only sets the data.

Each dataset is written to results/a_parts/ as soon as it finishes; --resume runs only
the missing ones. A dataset that exceeds --limit seconds is abandoned and recorded.

Reweighted grid: lam / eps >= 0.1 lmax at N = 20 and >= 0.046 lmax at N >= 100, set by
grid_probe.py (log in results/grid_probe.log). At N = 20 the next value down takes up
to 90 s per fit, exhausts the iteration budget in 2 of 8 settings, and has no refit in
any of the 8, so the BIC rule could not select it.
"""
import argparse
import json
import os
import shutil
import signal
import time

import numpy as np

import estimators as es
import generators as g
import glasso_admm as ga
import metrics as mt
from common import RESULTS, edges_of, pmap, write_csv

P = 40
Q_SEED = 0          # handout v2: Q is fixed per setting; only the data change across runs
NS = (20, 100, 400)
SEEDS = range(20)
EPSS = (1e-3, 1e-2)
RW_FRACS = tuple(np.logspace(0.0, -5.0, 16))        # descending
LAM_OVER_EPS_MIN = {20: 0.09, 100: 0.04, 400: 0.04}  # below 0.1 and 0.0464, to absorb round-off
PARTS = os.path.join(RESULTS, "a_parts")


class TooLong(Exception):
    pass


def _alarm(*_):
    raise TooLong


def rw_grid(eps, N):
    return tuple(f for f in RW_FRACS if f / eps >= LAM_OVER_EPS_MIN[N])


def part_path(net, method, N, seed):
    return os.path.join(PARTS, f"{net}_{method}_N{N}_seed{seed}.json")


def base_row(key, estimator, rule, eps, frac, grid_index, grid_size):
    net, method, N, seed = key
    return dict(network=net, q_method=method, N=N, seed=seed, estimator=estimator, rule=rule, eps=eps,
                frac=frac, grid_index=grid_index, grid_size=grid_size)


def empty_flags():
    return dict(admm_converged="", pd_guard="", mm_iters="", mm_converged="", budget_hit="", n_inc="", n_inc_rel="",
                max_inc="", lasso_warnings="")


def q_row(row, Q, Q0, S, N, true, iu):
    A = es.adjacency(Q)
    bic_r, info = es.bic_refit(S, A, N)
    row.update(mt.support_metrics(A[iu], true))
    row.update(mt.bias_metrics(Q, Q0))
    row.update(bic_refit=bic_r, refit_ok=info["ok"], refit_reason=info["reason"], bic_pen=ga.bic(S, Q, N), cv="",
               selected_bic=False, selected_cv=False)
    return row


def mark(rows, field, scores):
    i = int(np.argmin(scores))
    rows[i][field] = True
    return i


def glasso_part(key, X, S, Q0, true, iu, tm):
    N = key[2]
    lams = np.array(es.FRACS) * es.lambda_max(S)
    t = time.perf_counter()
    path = es.glasso_path(S, lams)
    tm["glasso_full"] = time.perf_counter() - t
    t = time.perf_counter()
    splits = es.folds(N, key[3])
    cv_scores, cv_paths = es.cv_glasso(X, lams, splits)
    tm["glasso_cv"] = time.perf_counter() - t
    t = time.perf_counter()
    rows = []
    for i, (f, e) in enumerate(zip(es.FRACS, path)):
        r = q_row(base_row(key, "glasso", "", "", f, i, len(path)), e["Q"], Q0, S, N, true, iu)
        r.update(empty_flags())
        r.update(cv=float(cv_scores[i]), admm_converged=e["info"]["converged"], pd_guard=e["info"]["pd_guard"])
        rows.append(r)
    tm["glasso_refit"] = time.perf_counter() - t
    i_bic = mark(rows, "selected_bic", [r["bic_refit"] for r in rows])
    i_cv = mark(rows, "selected_cv", cv_scores)
    return rows, path, cv_paths, splits, i_bic, i_cv


def ns_part(key, X, true, iu, tm):
    N = key[2]
    t = time.perf_counter()
    Z = es.standardize(X)
    a_max = es.ns_alpha_max(Z)
    alphas = np.array(es.FRACS) * a_max
    B, n_warn = es.ns_path(Z, alphas)
    tm["ns_full"] = time.perf_counter() - t
    t = time.perf_counter()
    cv_scores, cv_warn = es.cv_ns(X, es.FRACS, a_max, es.folds(N, key[3]))
    tm["ns_cv"] = time.perf_counter() - t
    rows = []
    for k, f in enumerate(es.FRACS):
        A = es.or_rule(B[k])
        r = base_row(key, "ns", "", "", f, k, len(es.FRACS))
        r.update(mt.support_metrics(A[iu], true))
        r.update(bias="", bias_detected="", bic_refit=es.ns_bic(Z, B[k]), refit_ok="", refit_reason="", bic_pen="", cv=float(cv_scores[k]),
                 selected_bic=False, selected_cv=False)
        r.update(empty_flags())
        r.update(lasso_warnings=n_warn + cv_warn)
        rows.append(r)
    mark(rows, "selected_bic", [r["bic_refit"] for r in rows])
    mark(rows, "selected_cv", cv_scores)
    return rows


def rw_flags(tr):
    inc = es.f_increases(tr["F0"], tr["iters"])
    return dict(admm_converged=all(x["converged"] for x in tr["iters"]), pd_guard=any(x["pd_guard"] for x in tr["iters"]),
                mm_iters=len(tr["iters"]), mm_converged=tr["converged"], budget_hit=tr["budget_hit"],
                n_inc=inc[0], n_inc_rel=inc[1], max_inc=inc[2], lasso_warnings="")


def rw_part(key, X, S, Q0, true, iu, path, cv_paths, splits, i_bic, i_cv, tm):
    """BIC: every grid value fitted on all data. CV: every grid value on the folds, then one full fit."""
    N = key[2]
    lmax = es.lambda_max(S)
    rows = []
    t_full, t_cv = 0.0, 0.0
    for eps in EPSS:
        grid = rw_grid(eps, N)
        t = time.perf_counter()
        bic_rows = []
        for i, f in enumerate(grid):
            Q, tr = es.reweighted(S, f * lmax, eps, path[i_bic])
            r = q_row(base_row(key, "reweighted", "bic", eps, f, i, len(grid)), Q, Q0, S, N, true, iu)
            r.update(rw_flags(tr))
            bic_rows.append(r)
        mark(bic_rows, "selected_bic", [r["bic_refit"] for r in bic_rows])
        rows += bic_rows
        t_full += time.perf_counter() - t
        t = time.perf_counter()
        scores = np.zeros(len(grid))
        cv_flags = dict(budget=0, mm_cap=0, admm=0)
        for (tr_idx, te_idx), fold_path in zip(splits, cv_paths):
            Str, Ste = es.cov(X[tr_idx]), es.cov(X[te_idx], X[tr_idx])
            for i, f in enumerate(grid):
                Q, tr = es.reweighted(Str, f * lmax, eps, fold_path[i_cv])
                scores[i] += len(te_idx) * ga.nll(Ste, Q)
                cv_flags["budget"] += tr["budget_hit"]
                cv_flags["mm_cap"] += not tr["converged"]
                cv_flags["admm"] += not all(x["converged"] for x in tr["iters"])
        j = int(np.argmin(scores))
        Q, tr = es.reweighted(S, grid[j] * lmax, eps, path[i_cv])
        r = q_row(base_row(key, "reweighted", "cv", eps, grid[j], j, len(grid)), Q, Q0, S, N, true, iu)
        r.update(rw_flags(tr))
        r.update(cv=float(scores[j]), selected_cv=True)
        r.update(budget_hit=f"{tr['budget_hit']}; folds {cv_flags['budget']}")
        r.update(mm_converged=f"{tr['converged']}; fold caps {cv_flags['mm_cap']}")
        r.update(admm_converged=f"{r['admm_converged']}; fold nonconv {cv_flags['admm']}")
        rows.append(r)
        t_cv += time.perf_counter() - t
    tm["rw_full"], tm["rw_cv"] = t_full, t_cv
    return rows


def job(arg):
    key, limit = arg
    net, method, N, seed = key
    t0 = time.perf_counter()
    tm = {}
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit)
    try:
        A, Q0, rec = g.matched_precision(net, method, Q_SEED, P)
        X, S = g.sample(Q0, N, seed)
        iu = edges_of(P)
        true = A[iu]
        rows, path, cv_paths, splits, i_bic, i_cv = glasso_part(key, X, S, Q0, true, iu, tm)
        rows += ns_part(key, X, true, iu, tm)
        rows += rw_part(key, X, S, Q0, true, iu, path, cv_paths, splits, i_bic, i_cv, tm)
    except TooLong:
        out = dict(key=key, abandoned=True, limit=limit, stages=tm)
        print(f"ABANDONED {key} after {limit}s; stages so far {tm}", flush=True)
        return out
    finally:
        signal.alarm(0)
    off = np.abs(Q0[iu][true])
    info = dict(network=net, q_method=method, N=N, seed=seed, true_edges=int(true.sum()), lmin_before=rec["lmin_before"],
                lmin_after=rec["lmin_after"], q_min=float(off.min()) if off.size else "", q_median=float(np.median(off)) if off.size else "",
                q_max=float(off.max()) if off.size else "", lmax=es.lambda_max(S))
    tm["total"] = time.perf_counter() - t0
    out = dict(key=key, abandoned=False, rows=rows, info=info, stages=tm)
    tmp = part_path(*key) + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, part_path(*key))
    print(f"finished {key} in {tm['total']:.1f}s", flush=True)
    return out


def all_keys():
    return [(n, m, N, s) for n in g.NETWORKS for m in g.METHODS for N in NS for s in SEEDS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=1800, help="seconds per dataset")
    a = ap.parse_args()
    if not a.resume:
        shutil.rmtree(PARTS, ignore_errors=True)
    os.makedirs(PARTS, exist_ok=True)
    todo = [(k, a.limit) for k in all_keys() if not os.path.exists(part_path(*k))]
    pmap(job, todo, a.workers)
    missing = [k for k in all_keys() if not os.path.exists(part_path(*k))]
    if missing:
        raise SystemExit(f"{len(missing)} datasets missing; rerun with --resume and a longer --limit")
    done = [json.load(open(part_path(*k))) for k in all_keys()]
    write_csv("a_grid.csv", [r for d in done for r in d["rows"]])
    write_csv("a_truth.csv", [d["info"] for d in done])
    write_csv("a_timing.csv", [dict(network=d["key"][0], q_method=d["key"][1], N=d["key"][2], seed=d["key"][3], **d["stages"]) for d in done])
